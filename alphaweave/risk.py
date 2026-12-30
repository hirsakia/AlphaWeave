"""Does the map know who is in danger?

A return disappears once others know about it (see alpha.py). Danger does not. A bank that knows whose sales are about to collapse is better off, even when everybody else knows it as well.

Two main tests, fixed before any result was seen, each with a 97.5% range:
    1. SALES   A company's sales collapse when they fall to three quarters of the year before, or lower. Take all suppliers whose last report still looked better than that. Do those whose customers do badly collapse more often in the next quarter than their own numbers suggest, compared with those whose customers do well? Badly means: worse than random companies of the customers' industries, so that neither the industry nor the number of customers can pass for knowledge about them.
    2. STOCKS  A customer's stock crashes when it falls by 5% or more against the market in a day, and by three times its usual day or more. Do its suppliers fall more on that day than the past year's prices tell? What they tell is how much a stock had moved with the customer. The supplier's industry is taken off, so what is left is what only the map knows.
Beside them: only suppliers that the first map did not have, only those that have stopped reporting, and what the suppliers' stocks do in the days after.
The first test also has companies that are gone. The second one only has companies that are listed today, because the others have no prices here.
"""

import gzip, json, math, os, pickle, re
from pathlib import Path

import numpy as np
import pandas as pd

import sales, student
from assess import apart, fifths, say
from follow import MARKET, surprises
from sales import LIFE, PLAIN, RANDOM, SPEND, quarter
from student import CUSTOMER, FOLDER, SUPPLIER

FALL, ROWS, CASES = (
    -0.25,
    400,
    40,
)  # a collapse: growth of -25% or worse | outcomes, and collapses among them, that have to be known before the first forecast
DROP, TIMES, PAST, SEEN, PEERS, LIMIT = (
    0.05,
    3.0,
    250,
    200,
    5,
    0.5,
)  # a crash: against the market in a day | times the stock's usual day | days of the past on which two stocks are compared | of which both need a price | other stocks that an industry needs | the largest move that counts
LATER, LEVEL, DRAWS = (
    (1, 5, 20),
    0.975,
    4000,
)  # days after a crash | range of the two main tests | how often groups are drawn anew


# ---------------------------------------------------------------- how sure?
def sure(v, x, n, level=0.95):
    """(value, range) from the values of all draws, widened when there are only a few groups."""
    from scipy.stats import norm, t

    x = x[np.isfinite(x)]
    q = (1 + level) / 2
    w = math.sqrt(n / (n - 1)) * t.ppf(q, n - 1) / norm.ppf(q)
    lo, hi = np.quantile(x, [1 - q, q])
    return float(v), float(v + w * (lo - v)), float(v + w * (hi - v))


def widest(ranges):
    return max(ranges, key=lambda r: r[2] - r[1])


def between(more, side, groups, level=0.95):
    """How far apart the outer fifths end up, in points. Whole groups are drawn anew, and of several kinds of groups the wider range counts."""
    return widest([sure(*apart(more, [side], g), level) for g in groups])


def average(a, groups, b=None, level=0.95, seed=0):
    """The average of a, or the sum of a as a share of the sum of b, with its range."""
    b, out = np.ones(len(a)) if b is None else b, []
    for g in groups:
        c = np.unique(g, return_inverse=True)[1]
        n = c.max() + 1
        w = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), DRAWS)
        d = w @ np.bincount(c, b, n)
        with np.errstate(invalid="ignore", divide="ignore"):
            out.append(sure(a.sum() / b.sum(), (w @ np.bincount(c, a, n)) / d, n, level))
    return widest(out)


# ---------------------------------------------------------------- 1. whose sales collapse?
def learn(X, y, ridge=5.0, rounds=30):
    """Logistic regression. One weight for each column; the first column is the constant."""
    mean, sd = X.mean(0), X.std(0)
    mean[0], sd[0] = 0, 1
    sd[sd < 1e-9] = 1e9
    Z = (X - mean) / sd
    P = ridge * np.eye(X.shape[1])
    P[0, 0] = 1e-6
    b = np.zeros(X.shape[1])
    m = np.clip(y.mean(), 1e-3, 1 - 1e-3)
    b[0] = math.log(m / (1 - m))
    loss = lambda b: np.logaddexp(0, Z @ b).sum() - y @ (Z @ b) + b @ P @ b / 2
    now = loss(b)
    for _ in range(rounds):
        p = 1 / (1 + np.exp(-np.clip(Z @ b, -30, 30)))
        step = np.linalg.solve((Z * (p * (1 - p))[:, None]).T @ Z + P, Z.T @ (y - p) - P @ b)
        while (new := loss(b + step)) > now + 1e-9 and np.abs(step).max() > 1e-9:
            step /= 2  # a step that is too long would run away
        b, done = b + step, now - new < 1e-8 * now
        now = new
        if done:
            break
    c = b / sd
    c[0] = b[0] - (b[1:] / sd[1:]) @ mean[1:]
    return c


def walk(T, X, fell, use):
    """How likely a collapse is, as log-odds, for every row: each month from a model that has only seen outcomes filed by that day. NaN until enough is known."""
    out = np.full(len(X), np.nan)
    for j in np.unique(T.month):
        seen = use & (T.told <= T.m[j])
        if seen.sum() >= ROWS and fell[seen].sum() >= CASES:
            rows = T.month == j
            out[rows] = X[rows] @ learn(X[seen], fell[seen])
    return out


def own(T, data):
    """What else a supplier's own past says about a collapse: how wildly its growth moves, how large it is, and by how much it shrinks already."""
    S = T.sales
    size = {
        (n, int(q[0])): q[2]
        for n, i in enumerate(T.ids)
        for q in (data.get(i) or {}).get("sales", [])
    }
    out = np.zeros((len(T.y), 3))
    for j in np.unique(T.month):
        k = S.newest(T.m[j])
        for r in np.flatnonzero(T.month == j):
            s = T.who[r]
            g = S.g[s, max(0, k[s] - 8) : k[s] + 1]
            g = np.diff(g[np.isfinite(g)])
            out[r] = (
                g.std() if len(g) >= 3 else 0.1,
                math.log10(max(size.get((s, int(T.end[r])), 1e7), 1e5)),
                max(0.0, -T.last_growth[r]),
            )
    return out


def chances(T, data):
    """(which rows count, which of them collapsed, {version: log-odds})"""
    then = T.last_growth + T.y
    use = T.last.astype(bool) & np.isfinite(T.y) & (T.last_growth > FALL)
    fell = np.where(np.isfinite(then), then <= FALL, False).astype(float)
    more = own(T, data)
    f = lambda X: walk(T, np.hstack([X, more]), fell, use)
    return use, fell, {PLAIN: f(T.x[PLAIN]), SPEND: f(T.x[SPEND]), RANDOM: [f(x) for x in T.fake]}


def riskiest(z, q, share=0.1):
    """The tenth of every quarter with the highest chance."""
    out = np.zeros(len(z), bool)
    for g in np.unique(q):
        i = np.flatnonzero(q == g)
        out[i[np.argsort(-z[i], kind="stable")[: max(1, round(share * len(i)))]]] = True
    return out


def collapses(T, use, fell, L, who, level=0.95):
    """The numbers for one group of suppliers, or None when there are too few. The fifths are sorted by how much more likely the real customers make a collapse than random companies in their place."""
    ok = (
        use
        & np.isfinite(L[SPEND])
        & np.isfinite(L[PLAIN])
        & np.isin(T.who, np.flatnonzero([i in who for i in T.ids]))
    )
    if ok.sum() < 500 or fell[ok].sum() < 30:
        return None
    q, s, y = np.array([quarter(e + 91) for e in T.end[ok]]), T.who[ok], fell[ok]
    z = L[PLAIN][ok]
    p = 1 / (1 + np.exp(-z))
    side = fifths(L[SPEND][ok] - np.mean([f[ok] for f in L[RANDOM]], 0), q)
    more = y - p
    if min((side == 1).sum(), (side == -1).sum()) < 100 or len(np.unique(q)) < 4:
        return None
    for g in np.unique(q):
        more[q == g] -= more[q == g].mean()  # against the average supplier of the quarter
    a, b = riskiest(z, q), riskiest(L[SPEND][ok], q)
    fake = [riskiest(f[ok], q) for f in L[RANDOM]]
    return dict(
        n=int(ok.sum()),
        suppliers=len(np.unique(s)),
        cases=int(y.sum()),
        rate=float(y.mean()),
        start=min(q),
        end=max(q),
        real=between(more, side, (q, s), level),
        bad=(float(p[side == 1].mean()), float(y[side == 1].mean())),
        good=(float(p[side == -1].mean()), float(y[side == -1].mean())),
        plain=float(y[a].sum() / y.sum()),
        full=float(y[b].sum() / y.sum()),
        random=float(np.mean([y[f].sum() / y.sum() for f in fake])),
        caught=average((b.astype(float) - a) * y, (q, s), y),
    )


# ---------------------------------------------------------------- 2. who falls with a customer?
def crashes(px, links, industry, dollars=None):
    """One line for each day on which a customer's stock crashed or jumped, and each supplier that was linked to it by then. Moves are against the market.
    industry: what the other stocks of the supplier's industry did on that day, without those that were ever linked to this customer.
    explained: how much further than its industry the supplier should have moved, going by the past year (how much a stock moves with the customer, times the customer's move that day).
    """
    own_, z = surprises(px)
    own_ = own_.astype("float32")
    O = np.array([d.toordinal() for d in px.index])
    A, Z = own_.values.clip(-LIMIT, LIMIT), z.values
    col = {c: i for i, c in enumerate(px.columns)}
    code = np.unique([industry.get(c) or f"alone {c}" for c in px.columns], return_inverse=True)[1]
    L = np.array(
        [(f, col[s], col[c], b) for f, s, c, b in links if s in col and c in col], np.int64
    ).reshape(-1, 4)
    near, by = {}, {}
    for f, s, c, b in L:
        near.setdefault(c, set()).add(s)
        near.setdefault(s, set()).add(c)
        by.setdefault(c, []).append((f, s, b))
    by = {c: np.array(v) for c, v in by.items()}
    peers = {k: np.flatnonzero(code == k) for k in np.unique(code)}
    total = np.vstack([np.zeros((1, A.shape[1]), "float32"), np.nancumsum(A, 0)])
    days, rows = {}, []
    with np.errstate(invalid="ignore"):
        for c in by:
            for d in np.flatnonzero((np.abs(A[:, c]) >= DROP) & (np.abs(Z[:, c]) >= TIMES)):
                if d >= PAST:
                    days.setdefault(d, []).append(c)
    M = np.isfinite(A)
    rich = (
        None
        if dollars is None
        else dollars.reindex(index=px.index, columns=px.columns)
        .fillna(0)
        .rolling(63, min_periods=20)
        .median()
        .shift(1)
        .values
    )
    for d, cs in sorted(days.items()):
        here = [(c, by[c][(by[c][:, 0] < O[d]) & (O[d] <= by[c][:, 0] + LIFE)]) for c in cs]
        here = [(c, v) for c, v in here if len(v)]
        if not here:
            continue
        W, m = A[d - PAST : d], M[d - PAST : d]
        cnt = m.sum(0)
        B = np.where(m, W, 0.0)
        B = np.where(m, B - B.sum(0) / np.maximum(cnt, 1), 0.0)
        size = np.sqrt((B * B).sum(0))
        good = M[d] & (cnt >= SEEN) & (size > 0)
        for c, v in here:
            both = B.T @ B[:, c]
            alike, slope = both / np.maximum(size * size[c], 1e-12), both / max(size[c] ** 2, 1e-12)
            for s in np.unique(v[:, 1]):
                if not good[s] or s == c:
                    continue
                g = peers[code[s]]
                g = g[good[g]]
                g = np.array([x for x in g if x != c and x != s and x not in near[c]], int)
                if len(g) < PEERS:
                    continue
                after = [
                    (
                        float(
                            total[d + 1 + h, s]
                            - total[d + 1, s]
                            - (total[d + 1 + h, g] - total[d + 1, g]).mean()
                        )
                        if d + h < len(A)
                        else np.nan
                    )
                    for h in LATER
                ]
                rows.append(
                    (
                        d,
                        s,
                        c,
                        bool(v[v[:, 1] == s, 2].any()),
                        float(A[d, c]),
                        float(A[d, s]),
                        float(A[d, g].mean()),
                        float((slope[s] - slope[g].mean()) * A[d, c]),
                        float(alike[s]),
                        float(rich[d, s]) if rich is not None else np.nan,
                        *after,
                    )
                )
    return pd.DataFrame(
        rows,
        columns=[
            "day",
            "supplier",
            "customer",
            "big",
            "customer_moved",
            "moved",
            "industry",
            "explained",
            "alike",
            "dollars",
            *(f"after_{h}" for h in LATER),
        ],
    )


def together(E, level=0.95):
    """What the suppliers did on these days, what their industries did, and what is left after the past year's prices, in percent, with its range. None when there are too few."""
    if len(E) < 200 or E.supplier.nunique() < 20 or E.customer.nunique() < 10:
        return None
    way = np.sign(E.customer_moved.values)
    extra = (E.moved - E.industry - E.explained).values * way
    groups = (E.supplier.values, E.customer.values, E.day.values // 21)
    pc = lambda r: tuple(
        100 * v for v in r
    )  # way: a supplier that goes the same way as its customer counts as plus, on crash days and on days of a jump
    out = dict(
        n=len(E),
        suppliers=E.supplier.nunique(),
        customers=E.customer.nunique(),
        days=len(E.groupby(["day", "customer"])),
        customer=100 * float(np.abs(E.customer_moved).mean()),
        supplier=100 * float((E.moved * way).mean()),
        industry=100 * float((E.industry * way).mean()),
        explained=100 * float((E.explained * way).mean()),
        extra=pc(average(extra, groups, None, level)),
    )
    for h in LATER:
        x = E[f"after_{h}"].values * way
        ok = np.isfinite(x)
        out[h] = pc(average(np.clip(x[ok], -LIMIT, LIMIT), [g[ok] for g in groups]))
    return out


# ---------------------------------------------------------------- the map for the public page
def export(E, D, S, data, path="map_all.json.gz"):
    """The links from the newest report of every company, each with the sentence that says so and the address of the report."""
    names, newest, url = E["names"], {}, {r["accession"]: r.get("url", "") for r, _, _ in E["jobs"]}
    for r in D["reports"]:
        if r["filed"] > newest.get(r["filer"], ("",))[0]:
            newest[r["filer"]] = (r["filed"], r["accession"])
    keep = {a for f, a in newest.values() if (pd.Timestamp.today() - pd.Timestamp(f)).days <= LIFE}
    rows = np.flatnonzero([D["reports"][r]["accession"] in keep for r in D["report"]])
    best = {}
    for n in rows:
        r = D["reports"][D["report"][n]]
        for k, pair in (
            (CUSTOMER, (r["filer"], D["company"][n])),
            (SUPPLIER, (D["company"][n], r["filer"])),
        ):
            if S[n, k] >= 0 and pair[0] != pair[1] and S[n, k] > best.get(pair, (-1,))[0]:
                _, b, s = D["texts"][D["text"][n]]
                best[pair] = (float(S[n, k]), s, r["accession"], r["filed"], r["filer"])
    links = [
        dict(
            supplier=a,
            customer=b,
            sure=round(v[0], 3),
            sentence=v[1][:500],
            report=url.get(v[2], ""),
            filed=v[3],
            by=v[4],
        )
        for (a, b), v in sorted(best.items())
        if not sales.DEAL.search(v[1]) or sales.TRADE.search(v[1])
    ]
    there = sorted({x for l in links for x in (l["supplier"], l["customer"])})
    last = lambda i: ((data.get(i) or {}).get("sales") or [None])[-1]
    out = dict(
        companies={
            i: dict(
                name=names.symbol.get(i, (i,))[0],
                industry=E["industry"].get(i, ""),
                sales=(last(i) or [0, 0, 0])[2],
            )
            for i in there
        },
        links=links,
    )
    Path(path).write_bytes(gzip.compress(json.dumps(out).encode()))
    print(
        f"{len(links):,} links between {len(there):,} companies for the public page are in {path}",
        flush=True,
    )
    return out


# ---------------------------------------------------------------- the report
def report(R, K, more, n_px):
    pt = lambda x: f"{x[0]:+.1f} ({x[1]:+.1f} to {x[2]:+.1f})"
    pc = lambda x: f"{x[0]:+.2f}% ({x[1]:+.2f} to {x[2]:+.2f})"
    sh = lambda x: f"{100 * x:.1f}%"
    m, c = R["all"], K["crash"]
    out = [
        "# Does the map know who is in danger?",
        "",
        "| Question | Answer | Numbers |",
        "|---|---|---|",
    ]
    out.append(
        f"| **1. Do suppliers whose customers do badly see their own sales collapse more often than their own numbers suggest?** | {say(m['real'])} | {pt(m['real'])} points apart, a 97.5% range |"
        if m
        else "| **1. Sales** | too few collapses | |"
    )
    out.append(
        f"| **2. When a customer's stock crashes, do its suppliers fall more than the past year's prices would tell?** | {say(c['extra'])} | {pc(c['extra'])} more, a 97.5% range |"
        if c
        else "| **2. Stocks** | too few crashes | |"
    )
    if m:
        out += [
            "",
            "## 1. Whose sales collapse?",
            "",
            f"A collapse: sales fall to three quarters of the year before, or lower, although the last report still looked better than that. {m['n']:,} forecasts for {m['suppliers']:,} suppliers, {m['start']} to {m['end']}. {m['cases']:,} of them ended in a collapse ({sh(m['rate'])}).",
            "",
            "| | Their own numbers suggested | It happened |",
            "|---|---|---|",
            f"| The fifth whose customers do worst (against random companies of their industries) | {sh(m['bad'][0])} | **{sh(m['bad'][1])}** |",
            f"| The fifth whose customers do best | {sh(m['good'][0])} | {sh(m['good'][1])} |",
            "",
            "| Suppliers | Companies | Forecasts | Collapses | Outer fifths apart, points |",
            "|---|---|---|---|---|",
            *[
                (
                    f"| {k} | {r['suppliers']:,} | {r['n']:,} | {r['cases']:,} | {pt(r['real'])} |"
                    if r
                    else f"| {k} | too few | | | |"
                )
                for k, r in (
                    ("Everybody (main test)", R["all"]),
                    ("Not in the first map", R["new"]),
                    ("In the first map", R["old"]),
                    ("Have stopped reporting", R["gone"]),
                )
            ],
            "",
            f"What it is worth: somebody who lends to all suppliers but avoids the riskiest tenth avoids {sh(m['plain'])} of the collapses with the suppliers' own numbers and {sh(m['full'])} with the customers as well ({100 * m['caught'][0]:+.1f} points, {100 * m['caught'][1]:+.1f} to {100 * m['caught'][2]:+.1f}). With random customers: {sh(m['random'])}.",
            "",
            "A company that dies before its next report does not count as a collapse here, because nobody knows its sales.",
        ]
    if c:
        out += [
            "",
            "## 2. Who falls with a customer?",
            "",
            f"{c['days']:,} crashes of {c['customers']:,} customers and {c['suppliers']:,} suppliers, {n_px:,} stocks. On these days the customers fell {c['customer']:.1f}% against the market, their suppliers {c['supplier']:.2f}%, and the other stocks of the suppliers' industries {c['industry']:.2f}%.",
            "",
            "| Days and suppliers | Supplier-days | Suppliers fell | Their industries fell | Of the gap, the past year's prices explain | What only the map knows |",
            "|---|---|---|---|---|---|",
        ]
        out += [
            (
                f"| {k} | {r['n']:,} | {r['supplier']:.2f}% | {r['industry']:.2f}% | {r['explained']:.2f}% | {pc(r['extra'])} |"
                if r
                else f"| {k} | too few | | | | |"
            )
            for k, r in (
                ("Crashes (main test)", c),
                ("Crashes, customer named as large", K["big"]),
                ("Crashes, all other customers", K["other"]),
                ("Crashes, past prices showed little in common", K["hidden"]),
                ("Crashes, past prices showed more in common", K["seen"]),
                ("Jumps (here they rose)", K["jump"]),
            )
        ]
        out += [
            "",
            "And after that day? How much further the suppliers go in the customer's direction than their industries, crashes and jumps together:",
            "",
            "| Suppliers | 1 day | 5 days | 20 days |",
            "|---|---|---|---|",
            *[
                (
                    f"| {k} | {pc(r[1])} | {pc(r[5])} | {pc(r[20])} |"
                    if r
                    else f"| {k} | too few | | |"
                )
                for k, r in (
                    ("All", K["both"]),
                    ("The half that is traded less", K["small"]),
                    ("The half that is traded more", K["large"]),
                    ("That had hardly moved on the day itself", K["asleep"]),
                )
            ],
            "",
            "A clear lag here would be a way to earn money: buy or sell the supplier after the customer has moved.",
        ]
    return "\n".join(
        out
        + [
            "",
            *more,
            "The rules and the two main tests were fixed before any result was seen. All other rows are second looks with 95% ranges: with so many of them, one can look good by luck. Ranges are the widest of several: quarters, suppliers, customers or months drawn anew. This is a research result, not investment advice.",
            "",
        ]
    )


def run(T, data, groups, px, links, industry, dollars=None, more=(), out="risk.md"):
    """groups: {"all", "new", "old", "gone": companies}. px: prices, one column for each company and SPY."""
    print("Whose sales collapse?", flush=True)
    use, fell, L = chances(T, data)
    R = {k: collapses(T, use, fell, L, w, LEVEL if k == "all" else 0.95) for k, w in groups.items()}
    print("Who falls with a customer?", flush=True)
    E = crashes(px, links, industry, dollars)
    C, J = E[E.customer_moved < 0], E[E.customer_moved > 0]
    mid = C.alike.median()
    rich = E.dollars.median()
    way = np.sign(E.customer_moved) * (E.moved - E.industry - E.explained)
    K = dict(
        crash=together(C, LEVEL),
        big=together(C[C.big]),
        other=together(C[~C.big.astype(bool)]),
        hidden=together(C[C.alike <= mid]),
        seen=together(C[C.alike > mid]),
        jump=together(J),
        both=together(E),
        small=together(E[E.dollars <= rich]),
        large=together(E[E.dollars > rich]),
        asleep=together(E[way <= way.median()]),
    )
    text = report(R, K, list(more), px.shape[1] - 1)
    Path(out).write_text(text, encoding="utf-8")
    print("\n" + text)
    return R, K, E


def main(sec, contact, since):
    import alpha, everyone
    from invest import whole_days

    E = everyone.everybody(sec, since)
    D = everyone.sentences(sec, E)
    S, _ = everyone.scores(D)
    names, known = E["names"], set(E["names"].cik)
    links = sales.own_links(student.sells(D, S), None, known)
    ids = sorted(set(E["ids"]) | {x for l in links for x in l[1:3]})
    print(
        f"{len({l[1:3] for l in links}):,} links. Reading the reported numbers of {len(ids):,} companies",
        flush=True,
    )
    data = sales.fetch(sec, names, ids)
    export(E, D, S, data)
    print("Lining up what was known at every month end", flush=True)
    T = sales.Table(data, links, ids, E["industry"], everyone.months(), 10)
    first = {r["filer"] for r in pickle.loads((FOLDER / "examples.pkl").read_bytes())["reports"]}
    everybody = set(ids)
    groups = dict(all=everybody, new=everybody - first, old=first, gone=set(E["stopped"]))
    sym = {
        i: names.symbol[i][1]
        for i in ids
        if i in names.symbol and not re.fullmatch(r"CIK\d+", names.symbol[i][1])
    }
    P, X = alpha.market_data(sorted(set(sym.values())))
    sym = {i: s for i, s in sym.items() if s in P.columns and s != MARKET}
    join = lambda F: pd.concat(
        [F[[MARKET]], F[list(sym.values())].set_axis(list(sym), axis=1)], axis=1
    ).astype(float)
    px, dollars = whole_days(join(P)), join(X)
    print(f"Prices of {len(sym):,} companies", flush=True)
    return run(T, data, groups, px, links, E["industry"], dollars)
