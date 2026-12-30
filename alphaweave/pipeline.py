"""The whole chain: who supplies whom -> how fast each supplier will grow -> which ones to buy -> how much of each -> a dated record.

    1. Read      the links, from the companies' annual reports (night.sh)
    2. Predict   next quarter's sales growth of every supplier, from its customers: a linear model (sales.py), and a graph neural network that has to beat it (gnn.py)
    3. Pick      the fifth of the suppliers whose forecast rises most because of their customers
    4. Size      the tail-risk portfolio: the sizes with the smallest average loss on the worst 5% of days, seen over the past two years
    5. Record    every month's list is saved with its date, before the outcome is known

Each step is tested on its own. Fixed before any result was seen: a fifth is bought, one day later, for a month; no company gets more than 5% of the money;
0.1% for every trade; a company needs two years of prices (with fewer days, the sizes of 50 companies would hang on a handful of bad ones). The main tests: Predict = average miss with and without the customers. Pick = return against all suppliers in equal parts.
Size = average loss on the worst 5% of days against the same companies in equal parts."""

import json, math
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

import sales
from follow import MARKET
from invest import COST, FEWEST, Market, TOP, spread, whole_days

CAP, TAIL, DAYS, STAY = (
    0.05,
    0.05,
    504,
    0.002,
)  # largest part of one company | the worst share of days | days of prices that the sizes look at | penalty for changing sizes, as in the tail-risk portfolio
ALL, ALL_SIZED, PICK, FULL, INDEX = (
    "All suppliers, equal parts",
    "All suppliers, tail-risk sizes",
    "Picked suppliers, equal parts",
    "Picked suppliers, tail-risk sizes (the whole chain)",
    "S&P 500",
)
NET, NET_FULL = "Picked by the network, equal parts", "Picked by the network, tail-risk sizes"


# ---------------------------------------------------------------- 4. how much of each
def tail_sizes(R, held, cap=CAP, tail=TAIL, stay=STAY):
    """The sizes with the smallest average loss on the worst days (conditional value at risk, Rockafellar and Uryasev), as a linear program. R: daily returns, one column for each company."""
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix, eye, hstack, vstack

    R = np.clip(R, np.quantile(R, 0.005, axis=0), np.quantile(R, 0.995, axis=0))
    S, N = R.shape
    cap = max(cap, 2 / N)
    c = np.r_[
        np.zeros(N), np.full(S, 1 / (tail * S)), 1, np.full(N, stay)
    ]  # sizes, losses beyond the limit, the limit, changes
    A = vstack(
        [
            hstack([csr_matrix(-R), -eye(S), csr_matrix(-np.ones((S, 1))), csr_matrix((S, N))]),
            hstack([eye(N), csr_matrix((N, S + 1)), -eye(N)]),
            hstack([-eye(N), csr_matrix((N, S + 1)), -eye(N)]),
        ]
    ).tocsr()
    r = linprog(
        c,
        A_ub=A,
        b_ub=np.r_[np.zeros(S), held, -held],
        A_eq=csr_matrix(np.r_[np.ones(N), np.zeros(S + 1 + N)][None]),
        b_eq=[1],
        bounds=[(0, cap)] * N + [(0, None)] * S + [(None, None)] + [(0, None)] * N,
        method="highs",
    )
    if r.status != 0:
        raise RuntimeError(f"The sizes could not be computed: {r.message}")
    w = np.clip(r.x[:N], 0, None)
    return w / w.sum()


# ---------------------------------------------------------------- the past
def hold(W, M, cost=COST):
    """(monthly returns after costs, the value of one dollar on every trading day, share of the money that moves each month) of given sizes, left alone within each month."""
    w, v, months, days, moved = np.zeros(M.n), 1.0, [], [], []
    for k, new in enumerate(W):
        a, b = M.buy[k], M.buy[k + 1]
        t = np.abs(new - w).sum()
        p = np.flatnonzero(new)
        start = v
        v *= 1 - cost * t
        path = (
            v * (1 + np.nan_to_num(M.P[a : b + 1][:, p] / M.P[a, p] - 1) @ new[p])
            if len(p)
            else np.full(b - a + 1, v)
        )
        days.append(path[:-1])
        v = path[-1]
        months.append(v / start - 1)
        moved.append(t)
        g = new * (1 + M.H[k])
        w = g / g.sum() if g.sum() else new
    return (
        np.array(months),
        pd.Series(np.append(np.concatenate(days), v), M.px.index[M.buy[0] : M.buy[len(W)] + 1]),
        float(np.mean(moved[1:]) / 2) if len(moved) > 1 else 0.0,
    )


def worst(x, share=TAIL):
    k = max(1, int(round(share * len(x))))
    return float(np.sort(x)[:k].mean())


def tail_gap(a, b, block=21, draws=3000, seed=0):
    """(difference in the average loss on the worst 5% of days, 95% range). Whole months of days are drawn anew, the same ones for both."""
    rng, n = np.random.default_rng(seed), len(a)
    k = math.ceil(n / block)
    i = (rng.integers(0, n, (draws, k, 1)) + np.arange(block)).reshape(draws, -1)[:, :n] % n
    d = [worst(a[j]) - worst(b[j]) for j in i]
    return worst(a) - worst(b), *map(float, np.quantile(d, [0.025, 0.975]))


def returns_before(px, day, cols, days=DAYS):
    """Daily returns over the two years up to a day."""
    P = px.iloc[day - days : day + 1, cols].ffill().values
    return np.nan_to_num(P[1:] / P[:-1] - 1)


def money(T, F, px, bill=None):
    """Four portfolios that differ in one step at a time, and the market. None when there are fewer than 24 months. bill: what cash earns, in percent a year."""
    M = Market(px)
    col = {c: i for i, c in enumerate(px.columns)}
    place = np.array([col.get(i, -1) for i in T.ids])
    seen = px.notna().rolling(DAYS + 1).sum().values
    net = sales.NET in F
    W = {k: [] for k in (ALL, ALL_SIZED, PICK, FULL, *((NET, NET_FULL) if net else ()), INDEX)}
    swaps = [[] for _ in F[sales.RANDOM]]
    begin = None
    count = []
    for k in range(len(M.H)):
        r = np.flatnonzero((T.month == k) & np.isfinite(F[sales.SPEND]) & (place[T.who] >= 0))
        c = place[T.who[r]]
        ok = M.live[M.buy[k], c] & (seen[M.ends[k], c] >= 0.95 * DAYS)
        r, c = r[ok], c[ok]
        if len(r) < FEWEST:
            if begin is not None:
                raise RuntimeError(f"Too few suppliers in {M.dates[k].date()}")
            continue
        begin = k if begin is None else begin
        push = (F[sales.SPEND] - F[sales.PLAIN])[r]
        many = max(5, round(TOP * len(r)))
        top = lambda x: c[np.argsort(-x, kind="stable")[:many]]
        best = top(push)
        count.append((len(c), many))

        def put(cols, sizes):
            w = np.zeros(M.n)
            w[cols] = sizes
            return w

        def sized(cols, before):
            if before:  # the sizes that are held now, after a month of price moves
                g = before[-1] * (1 + M.H[k - 1])
                g = g / g.sum()
            return put(
                cols,
                tail_sizes(
                    returns_before(px, M.ends[k], cols), g[cols] if before else np.zeros(len(cols))
                ),
            )

        W[ALL].append(put(c, 1 / len(c)))
        W[ALL_SIZED].append(sized(c, W[ALL_SIZED]))
        W[PICK].append(put(best, 1 / many))
        W[FULL].append(sized(best, W[FULL]))
        W[INDEX].append(put([col[MARKET]], 1.0))
        if net:
            other = top((F[sales.NET] - F[sales.PLAIN])[r])
            W[NET].append(put(other, 1 / many))
            W[NET_FULL].append(sized(other, W[NET_FULL]))
        for d, f in enumerate(F[sales.RANDOM]):
            swaps[d].append(put(top((f - F[sales.PLAIN])[r]), 1 / many))
    if begin is None or len(M.H) - begin < 24:
        return None
    M.ends, M.buy, M.H, M.dates = M.ends[begin:], M.buy[begin:], M.H[begin:], M.dates[begin:]
    R = {k: hold(w, M) for k, w in W.items()}
    D = {k: r[1].pct_change().values[1:] for k, r in R.items()}
    cash = (
        np.zeros(len(D[ALL]))
        if bill is None
        else np.nan_to_num(bill.reindex(R[ALL][1].index[1:], method="ffill").values) / 25200
    )
    row = lambda k: dict(
        yearly=float(R[k][1].iloc[-1] ** (12 / len(M.H)) - 1),
        sharpe=float(math.sqrt(252) * (D[k] - cash).mean() / (D[k] - cash).std(ddof=1)),
        bad=worst(D[k]),
        drop=float((R[k][1] / R[k][1].cummax() - 1).min()),
        turnover=R[k][2],
    )
    chance = np.array([hold(w, M)[0].mean() for w in swaps])
    return dict(
        start=str(M.dates[0].date()),
        end=str(M.dates[-1].date()),
        months=len(M.H),
        suppliers=float(np.mean([a for a, _ in count])),
        bought=float(np.mean([b for _, b in count])),
        rows={k: row(k) for k in W},
        curves={k: r[1] for k, r in R.items()},
        pick=spread(R[PICK][0] - R[ALL][0]),
        size=tail_gap(D[FULL], D[PICK]),
        size_all=tail_gap(D[ALL_SIZED], D[ALL]),
        size_cost=spread(R[FULL][0] - R[PICK][0]),
        chain=spread(R[FULL][0] - R[ALL][0]),
        chain_tail=tail_gap(D[FULL], D[ALL]),
        luck=int((chance >= R[PICK][0].mean()).sum()),
        draws=len(chance),
        net=spread(R[NET][0] - R[PICK][0]) if net else None,
    )


# ---------------------------------------------------------------- now, and from now on
def list_now(T, F, px, names, held=None, by=sales.SPEND):
    """This month's list, largest size first. held: the sizes of the month before. by: the forecast that picks."""
    col = {c: i for i, c in enumerate(px.columns)}
    j = T.month.max()
    r = np.flatnonzero((T.month == j) & np.isfinite(F[sales.SPEND]))
    seen = px.iloc[-DAYS - 1 :].notna().sum().values >= 0.95 * DAYS
    alive = px.iloc[-5:].notna().any().values
    r = np.array(
        [
            i
            for i in r
            if T.ids[T.who[i]] in col and seen[col[T.ids[T.who[i]]]] and alive[col[T.ids[T.who[i]]]]
        ],
        int,
    )
    if len(r) < FEWEST:
        return []
    push = (F[by] - F[sales.PLAIN])[r]
    b = r[np.argsort(-push, kind="stable")[: max(5, round(TOP * len(r)))]]
    w = tail_sizes(
        returns_before(px, len(px) - 1, [col[T.ids[T.who[i]]] for i in b]),
        np.array([(held or {}).get(T.ids[T.who[i]], 0.0) for i in b]),
    )
    tell = lambda i: names.symbol.get(i, (i, i))
    L = {}
    for s, c, big in T.links(T.m[j]):
        L.setdefault(s, []).append((not big, tell(c)[0]))
    out = [
        dict(
            id=T.ids[T.who[i]],
            name=tell(T.ids[T.who[i]])[0],
            symbol=tell(T.ids[T.who[i]])[1],
            last=float(T.last_growth[i]),
            forecast=float(T.last_growth[i] + F[by][i]),
            push=float((F[by] - F[sales.PLAIN])[i]),
            size=float(x),
            quarter=sales.quarter(T.end[i] + 91),
            customers=[n for _, n in sorted(L.get(T.ids[T.who[i]], []))[:4]],
        )
        for i, x in zip(b, w)
    ]
    return sorted(out, key=lambda n: -n["size"])


def past_record(day, path="record_v3.json", gap=25):
    """What was written down at least 25 days ago."""
    f = Path(path)
    return [
        r
        for r in (json.loads(f.read_text()) if f.exists() else [])
        if (pd.Timestamp(day) - pd.Timestamp(r["day"])).days >= gap
    ]


def keep_record(now, T, F, day, path="record_v3.json", by=sales.SPEND):
    """Writes this month's sizes and all sales forecasts down with their date, once a month. What was written down before the outcome cannot be tuned afterwards."""
    f = Path(path)
    R = json.loads(f.read_text()) if f.exists() else []
    if now and len(R) == len(past_record(day, path)):
        r = np.flatnonzero((T.month == T.month.max()) & np.isfinite(F[sales.SPEND]))
        R.append(
            dict(
                day=str(pd.Timestamp(day).date()),
                sizes={n["id"]: round(n["size"], 5) for n in now},
                forecasts={
                    T.ids[T.who[i]]: [
                        sales.quarter(T.end[i] + 91),
                        round(float(T.last_growth[i]), 4),
                        round(float(F[sales.PLAIN][i]), 4),
                        round(float(F[by][i]), 4),
                    ]
                    for i in r
                },
            )
        )
        f.write_text(json.dumps(R))
    return R


# ---------------------------------------------------------------- the report
def verdict(x, good, better, worse, open_):
    """x: (value, low, high). good: +1 when a higher value is better, -1 when a lower one is."""
    m, lo, hi = x
    return (
        better
        if (lo > 0 if good > 0 else hi < 0)
        else worse if (hi < 0 if good > 0 else lo > 0) else open_
    )


def tiny(x):
    """A change in the average miss that rounds to 0.00 points. It can be certain and still worth nothing."""
    return abs(100 * x[0]) < 0.005


def short(P, B, J=None):
    """One line for each step that is tested."""
    proven = lambda x, good: verdict(
        x, good, "**yes**", "**no, it makes it worse**", "no, it could be luck"
    )
    out = [
        "| Step | Its test | Without it | With it | Change (95% range) | Does it help? |",
        "|---|---|---|---|---|---|",
    ]
    if P:
        a, b, g = P["rows"][sales.PLAIN][0], P["rows"][sales.SPEND][0], P["gain"]
        out.append(
            f"| 2 Predict | average miss of the sales forecast (MAE, points of growth) | {100 * a:.2f} | {100 * b:.2f} | {100 * g[0]:+.2f} ({100 * g[1]:+.2f} to {100 * g[2]:+.2f}) | {proven(g, -1)} |"
        )
    if J:
        a, b, g = J["linear"], J["rows"][sales.NET][0], J["gain"]
        out.append(
            f"| 2 Predict, with the graph neural network | the same, against the linear model | {100 * a:.2f} | {100 * b:.2f} | {100 * g[0]:+.2f} ({100 * g[1]:+.2f} to {100 * g[2]:+.2f}) | {'no, practically the same' if tiny(g) else proven(g, -1)} |"
        )
    if B:
        r, x, z = B["rows"], B["pick"], B["size"]
        out.append(
            f"| 3 Pick | return a year, after costs | {r[ALL]['yearly']:.1%} | {r[PICK]['yearly']:.1%} | {x[0]:+.1%} ({x[1]:+.1%} to {x[2]:+.1%}) | {proven(x, 1)} |"
        )
        out.append(
            f"| 4 Size | average loss on the worst 5% of days (CVaR) | {-r[PICK]['bad']:.2%} | {-r[FULL]['bad']:.2%} | {-z[0]:+.2%} ({-z[2]:+.2%} to {-z[1]:+.2%}) | {proven(z, 1)} |"
        )
    return out if len(out) > 2 else ["There is not enough history yet."]


def words(P, C, B, now, n_links, counts, J=None):
    pt = lambda v: f"{100 * v:.1f}"
    pp = lambda x: f"{100 * x[0]:+.2f} points (95% range {100 * x[1]:+.2f} to {100 * x[2]:+.2f})"
    yr = lambda x: f"{x[0]:+.1%} a year (95% range {x[1]:+.1%} to {x[2]:+.1%})"
    out = [
        "# AlphaWeave, the whole chain",
        "",
        "Who supplies whom -> how fast each supplier will grow -> which ones to buy -> how much of each -> a dated record.",
        "",
        *short(P, B, J),
        "",
        *(
            [
                "The change in return is the average monthly difference times 12, so it is not exactly the gap between the two compounded returns.",
                "",
            ]
            if B
            else []
        ),
        "## Step 1, Read: who supplies whom",
        "",
        f"{counts['suppliers']:,} suppliers name {counts['customers']:,} listed customers in their own annual reports ({n_links:,} links over all years). Sales numbers were found for {counts['numbers']:,} of {counts['companies']:,} companies.",
        "",
        "## Step 2, Predict: do the customers help to forecast a supplier's sales?",
        "",
    ]
    if P:
        out += [
            f"{P['n']:,} forecasts for {P['suppliers']} suppliers, {P['start']} to {P['end']}. Each one was made at the last month end before the supplier reported, with a model that had only seen the past. Growth is this quarter against the same quarter a year earlier.",
            "",
            "| What the forecast knows | Average miss (MAE, points of growth) | 1 in 10 misses is above | Right about faster or slower |",
            "|---|---|---|---|",
        ]
        out += [
            f"| {k} | {100 * a:.2f} | {pt(b)} | {c:.0%} |"
            for k, (a, b, c) in [*P["rows"].items(), *(J["rows"].items() if J else ())]
        ]
        out += [
            "",
            f"- **Main test: the customers change the average miss by {pp(P['gain'])}.** "
            + verdict(
                P["gain"],
                -1,
                "They help: the whole range is below zero.",
                "They make it worse.",
                "Zero is inside that range, so this is not proven.",
            ),
            f"- Against random companies of the same industries: {pp(P['random'])}. "
            + verdict(
                P["random"],
                -1,
                "So it is the real links that help, not the industries.",
                "The random companies did better.",
                "Not proven.",
            ),
            f"- With what the customers sell alone: {pp(P['sell'])}.",
        ]
        for k, name in (
            ("big", "Suppliers with a big customer"),
            ("other", "Suppliers without one"),
        ):
            if P[k]:
                n, a, b, x = P[k]
                out.append(
                    f"- {name} ({n:,} forecasts): {pt(a)} without the customers, {pt(b)} with them. {pp(x)}."
                )
        if C:
            out.append(
                f"- When a big customer's sales and spending speed up by 10 points more than everybody else's, the supplier grows {C[0]:+.1f} points faster next quarter than it would have (95% range {C[1]:+.1f} to {C[2]:+.1f})."
            )
        if P["fifths"]:
            out += [
                "",
                "Suppliers in five equal groups, by how much their customers push the forecast:",
                "",
                "| | Push from the customers | How the supplier really did against the plain forecast (95% range) |",
                "|---|---|---|",
            ]
            out += [
                f"| {n} | {a:+.1f} points | {b:+.1f} points ({lo:+.1f} to {hi:+.1f}) |"
                for n, (a, b, lo, hi) in zip(
                    ("Pushed down most", "2", "3", "4", "Pushed up most"), P["fifths"]
                )
            ]
        if P["apart"]:
            tell = lambda x: f"{x[0]:.1f} points ({x[1]:+.1f} to {x[2]:+.1f})"
            out += [
                "",
                f"How far apart the two outer groups end up: {tell(P['apart'])} with the real customers, {P['apart_random']:.1f} points when random companies of the customers' industries do the sorting (average of {P['draws']} tries)"
                + (f", {tell(J['apart'])} when the network does." if J and J["apart"] else "."),
            ]
        if J:
            out += [
                "",
                "### The graph neural network",
                "",
                "It starts from the linear model with the customers and walks two steps along the links: to the customers and own suppliers, and to the companies behind them. Five seeds, each judged alone.",
                "",
                f"- **Main test: it changes the linear model's average miss by {pp(J['gain'])}.** "
                + (
                    "Practically the same, so the simpler linear model stays."
                    if tiny(J["gain"])
                    else verdict(J["gain"], -1, "It helps.", "It makes it worse.", "Not proven.")
                )
                + f" Single seeds: {100 * min(J['seeds']):.2f} to {100 * max(J['seeds']):.2f}.",
                f"- {J['real']:.0%} of its corrections held up on quarters that it had not learned from. After shrinking, the average correction is {100 * J['size']:.2f} points.",
                f"- Do the links help it? Against the same network without links: {pp(J['links'])}. Against random companies: {pp(J['true'])}.",
            ]
    else:
        out += ["There are not enough quarters yet."]
    out += ["", "## Steps 3 and 4, Pick and Size: does it make money, and does it lose less?", ""]
    if B:
        out += [
            f"{B['start']} to {B['end']}, {B['months']} months, about {B['suppliers']:.0f} suppliers to choose from, {B['bought']:.0f} bought. After costs of 0.1% for every trade. Each row changes one step.",
            "",
            "| | A year | Sharpe ratio | Average loss on the worst 5% of days (CVaR) | Worst drop | Moved each month |",
            "|---|---|---|---|---|---|",
        ]
        out += [
            f"| {k} | {v['yearly']:+.1%} | {v['sharpe']:.2f} | {-v['bad']:.2%} | {v['drop']:.0%} | {v['turnover']:.0%} |"
            for k, v in B["rows"].items()
        ]
        out += [
            "",
            f"- **Pick (step 3) against all suppliers: {yr(B['pick'])}.** "
            + verdict(
                B["pick"],
                1,
                "More than luck explains.",
                "Worse than no picking.",
                "Zero is inside that range, so this could be luck.",
            )
            + f" {B['luck'] or 'None'} of {B['draws']} tries with random customers did at least as well.",
            f"- **Size (step 4) against the same companies in equal parts: the average loss on the worst days changes by {-B['size'][0]:+.2%} (95% range {-B['size'][2]:+.2%} to {-B['size'][1]:+.2%}).** "
            + verdict(
                B["size"],
                1,
                "The bad days are smaller, more than luck explains.",
                "The bad days are larger.",
                "Not proven.",
            )
            + f" It changes the return by {yr(B['size_cost'])}.",
            f"- The same sizes for all suppliers: {-B['size_all'][0]:+.2%} ({-B['size_all'][2]:+.2%} to {-B['size_all'][1]:+.2%}) on the worst days.",
            f"- The whole chain against all suppliers in equal parts: {yr(B['chain'])}, and {-B['chain_tail'][0]:+.2%} ({-B['chain_tail'][2]:+.2%} to {-B['chain_tail'][1]:+.2%}) on the worst days.",
            *(
                [f"- Picked by the network against picked by the linear model: {yr(B['net'])}."]
                if B["net"]
                else []
            ),
            "",
            "The fair comparison is with all suppliers, not with the S&P 500: the list holds companies that are still around and linked to large companies today, so it leans towards winners.",
        ]
    else:
        out += ["There are not enough months yet."]
    have = [n for n in now if n["size"] >= 0.0005]
    out += [
        "",
        f"## Step 5, Record: this month's list",
        "",
        (
            f"{len(now)} suppliers were picked, and {len(have)} of them get a part of the money. Saved with its date and all forecasts in `record_v3.json`."
            if now
            else "There is no list this month."
        ),
        "",
        "| Supplier | Part of the money | Growth last quarter | Forecast | Because of its customers | Customers |",
        "|---|---|---|---|---|---|",
    ]
    out += [
        f"| {n['name']} ({n['symbol']}) | {n['size']:.1%} | {n['last']:+.0%} | {n['forecast']:+.0%} ({n['quarter']}) | {100 * n['push']:+.1f} points | {', '.join(n['customers'])} |"
        for n in have
    ]
    return "\n".join(out + ["", "This is a research result, not investment advice.", ""])


def picture(P, B, path="pipeline.png"):
    """One picture for each step that is tested. Predict: do suppliers do better where their customers push? Pick: what became of 10,000 dollars. Size: how bad are the bad days?"""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("No picture: matplotlib is not installed.")
        return
    n = bool(P and P["fifths"]) + 2 * bool(B)
    if not n:
        return
    blue, orange, grey = "#0B5BB0", "#C87800", "#8A8A8A"
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    f, ax = plt.subplots(1, n, figsize=(5 * n, 4.4), squeeze=False, layout="constrained")
    ax = list(ax[0])
    if P and P["fifths"]:
        a = ax.pop(0)
        v = np.array(P["fifths"])
        a.bar(range(5), v[:, 1], 0.62, color=blue)
        a.errorbar(
            range(5),
            v[:, 1],
            [v[:, 1] - v[:, 2], v[:, 3] - v[:, 1]],
            fmt="none",
            ecolor="#444",
            capsize=3,
            lw=1,
        )
        a.axhline(0, color="#444", lw=0.8)
        a.set_xticks(range(5), ["down\nmost", "2", "3", "4", "up\nmost"])
        a.set_xlabel("Suppliers in five groups, by how their customers\npush the forecast")
        a.set_ylabel("Real growth minus plain forecast (points)")
        a.set_title(f"Predict: {P['n']:,} forecasts, 95% ranges", loc="left", fontsize=10.5)
    if B:
        a = ax.pop(0)
        look = {ALL: (grey, "-"), PICK: (orange, "-"), FULL: (blue, "-"), INDEX: ("#444444", ":")}
        for k, (c, s) in look.items():
            a.plot(10000 * B["curves"][k], color=c, ls=s, lw=1.5, label=k)
        a.set_yscale("log")
        lo, hi = a.get_ylim()
        t = [
            x
            for x in (2500, 5000, 7500, 10000, 15000, 20000, 30000, 40000, 60000, 80000)
            if lo <= x <= hi
        ]
        a.set_yticks(t, [f"{x:,}" for x in t])
        a.minorticks_off()
        a.set_ylabel("Value of 10,000 dollars, after costs")
        a.set_title("Pick: is it worth choosing?", loc="left", fontsize=10.5)
        a.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.1))
        a = ax.pop(0)
        K = [ALL, ALL_SIZED, PICK, FULL, INDEX]
        v = [-100 * B["rows"][k]["bad"] for k in K]
        at = [0, 1, 2.5, 3.5, 5]
        a.barh(at, v, 0.72, color=[grey, "#8DB3DD", orange, blue, "#444444"])
        a.invert_yaxis()
        a.set_yticks(
            at,
            [
                "All suppliers,\nequal parts",
                "All suppliers,\ntail-risk sizes",
                "Picked,\nequal parts",
                "Picked,\ntail-risk sizes",
                "S&P 500",
            ],
        )
        for y, x in zip(at, v):
            a.text(x, y, f" {x:.2f}%", va="center")
        a.set_xlim(0, 1.18 * max(v))
        a.set_xlabel("Average loss on the worst 5% of days (%)")
        a.set_title("Size: how bad are the bad days?", loc="left", fontsize=10.5)
    f.savefig(path, dpi=160)
    plt.close(f)


def predict(edges, tags, px, industry, names, sec=None, data=None, draws=20):
    """Steps 1 and 2: the links that count, the reported numbers and the linear forecasts."""
    px = whole_days(px)
    known = set(names.cik)
    links = sales.own_links(edges, tags, known)
    ids = sorted({x for l in links for x in l[1:3]})
    if data is None:
        print(f"Reading the reported numbers of {len(ids):,} companies", flush=True)
        data = sales.fetch(sec, names, ids)
    M = Market(px)
    days = [px.index[i].toordinal() for i in M.ends] + [px.index[-1].toordinal() + 1]
    print("Making the forecasts", flush=True)
    T = sales.Table(data, links, ids, industry, days, draws)
    return px, T, sales.forecasts(T), links, ids, data


def run(edges, tags, px, industry, names, sec=None, data=None, draws=20, bill=None, network=True):
    """Everything, from the links to the report. data: {company: numbers}, to test without the SEC."""
    px, T, F, links, ids, data = predict(edges, tags, px, industry, names, sec, data, draws)
    enough = (T.last.astype(bool) & np.isfinite(F[sales.SPEND])).sum() >= 200
    P, C, J, today = (
        *((sales.judge(T, F), sales.follow(T)) if enough else (None, None)),
        None,
        px.index[-1],
    )
    if network and enough:
        try:
            import torch
        except ImportError:
            print("No graph neural network: torch is not installed.", flush=True)
        else:
            import gnn

            try:
                N, real = gnn.forecasts(T, F, industry)
            except torch.cuda.OutOfMemoryError:
                print("The graphics card is full, so the processor does it.", flush=True)
                N, real = gnn.forecasts(T, F, industry, dev=torch.device("cpu"))
            J = gnn.judge(T, F, N, real)
            F[sales.NET] = N[sales.NET].mean(0)
    print("Testing the money side", flush=True)
    B = money(T, F, px, bill)

    def lists(path, by):
        old = past_record(today, path)
        L = list_now(T, F, px, names, old[-1]["sizes"] if old else None, by)
        keep_record(L, T, F, today, path, by)
        return L

    now = lists("record_v3.json", sales.SPEND)
    if J:
        lists("record_gnn.json", sales.NET)
    counts = dict(
        suppliers=len({l[1] for l in links}),
        customers=len({l[2] for l in links}),
        companies=len(ids),
        numbers=sum(bool((data.get(i) or {}).get("sales")) for i in ids),
    )
    text = words(P, C, B, now, len({l[1:3] for l in links}), counts, J)
    Path("pipeline.md").write_text(text, encoding="utf-8")
    picture(P, B)
    print("\n" + text)
    return T, F, P, C, B, now, J
