"""The investor: when companies rise, buy the ones that supply them, before the market gets there.
The rule was fixed before any result was seen. Every month end, each supplier gets a score: how much its customers rose over the last month, against the S&P 500.
One day later the best fifth of the suppliers is bought in equal parts and held for a month. Only links that were already published count, and every trade costs money.
Second version: a customer only counts when the supplier names it in its own report. The first version also used what customers say about their suppliers, so
a tiny customer that rose could put AMD on the list, though it means nothing to AMD. This was changed for that reason, after the first results were seen.
"""

import json, math
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from follow import MARKET
from research import active
from weave import best, current

MONTH, TOP, COST, FEWEST = (
    21,
    0.2,
    0.001,
    30,
)  # trading days | the part that is bought | cost of trading one dollar | suppliers needed in a month


# ---------------------------------------------------------------- the rule
def whole_days(px):
    """Without days on which only a part of the stocks has a price yet, such as today."""
    full = px.notna().mean(axis=1)
    px = px.loc[: full[full > 0.8 * full.iloc[-60:].median()].index[-1]]
    return px[px[MARKET].notna()]


def own_customers(edges):
    """Only customers that the supplier names in its own report: those matter to it."""
    return [e for e in edges if e["filer"] == e["supplier"]]


def month_ends(px, lag=1):
    """The last trading day of every month that has a next day to trade on."""
    m = px.index.to_period("M")
    return [i for i in range(len(px) - lag) if m[i] != m[i + 1]]


def links_at(edges, px, days, hops=1):
    """For each day: (supplier numbers, customer numbers), from reports published before that day. hops=2: the customers of the customers instead."""
    col, out = {c: i for i, c in enumerate(px.columns)}, []
    act = active(edges, [px.index[i] for i in days])
    for i in days:
        down = act[px.index[i]][1]
        pairs = []
        for s, cs in down.items():
            far = cs if hops == 1 else {x for c in cs for x in down.get(c, ())} - cs - {s}
            pairs += [(col[s], col[c]) for c in sorted(far) if s in col and c in col and c != s]
        pairs.sort()
        out.append(np.array(pairs, int).reshape(-1, 2).T)
    return out


def rises(px, days, look):
    """How much each company rose up to each day, against the market. One row per day."""
    P = px.values
    r = np.array(
        [P[i] / P[max(0, i - look)] - 1 if i >= look else np.full(P.shape[1], np.nan) for i in days]
    )
    return r - r[:, [px.columns.get_loc(MARKET)]]


def score(link, rise, n):
    """Average rise of each supplier's customers. NaN where nothing is known."""
    s, c = link
    ok = np.isfinite(rise[c]) if len(c) else np.zeros(0, bool)
    k = np.bincount(s[ok], minlength=n)
    t = np.bincount(s[ok], weights=rise[c[ok]], minlength=n)
    return np.where(k > 0, t / np.maximum(k, 1), np.nan)


def choose(x, can_buy, top=TOP):
    """The numbers of the suppliers to buy, and of all that had a score."""
    all_ = np.flatnonzero(np.isfinite(x) & can_buy)
    if len(all_) < FEWEST:
        return np.zeros(0, int), np.zeros(0, int)
    return all_[np.argsort(-x[all_], kind="stable")[: max(5, round(top * len(all_)))]], all_


def trade(picks, H, cost=COST):
    """Monthly returns after costs: equal parts at the start of each month, then left alone. A month without picks earns nothing."""
    n = H.shape[1]
    w, out, moved = np.zeros(n), [], []
    for p, h in zip(picks, H):
        new = np.zeros(n)
        new[p] = 1 / max(1, len(p))
        t = np.abs(new - w).sum()
        out.append((1 - cost * t) * (1 + new @ h) - 1)
        moved.append(t)
        g = new * (1 + h)
        w = g / g.sum() if g.sum() else new
    return np.array(out), float(np.mean(moved[1:]) / 2) if len(moved) > 1 else 0.0


class Market:
    """Prices, trading days and what every stock earned from one trading day to the next."""

    def __init__(self, px, lag=1):
        self.px, self.ends = px, month_ends(px, lag)
        self.buy = [i + lag for i in self.ends]
        P = px.ffill().values
        self.P, self.live = P, px.notna().rolling(5, min_periods=1).max().values.astype(bool)
        self.H = np.nan_to_num(np.array([P[b] / P[a] - 1 for a, b in zip(self.buy, self.buy[1:])]))
        self.dates = px.index[self.buy]
        self.n = px.shape[1]

    def run(self, links, look=MONTH, top=TOP):
        """[picks of every month], [all suppliers of every month]"""
        R = rises(self.px, self.ends, look)
        both = [
            choose(score(links[k], R[k], self.n), self.live[self.buy[k]], top)
            for k in range(len(self.H))
        ]
        return [b[0] for b in both], [b[1] for b in both]

    def curve(self, picks, cost=COST):
        """The value of one dollar on every trading day."""
        v, out, w = 1.0, [], np.zeros(self.n)
        for k, p in enumerate(picks):
            a, b = self.buy[k], self.buy[k + 1]
            new = np.zeros(self.n)
            new[p] = 1 / max(1, len(p))
            v *= 1 - cost * np.abs(new - w).sum()
            path = v * (
                np.nan_to_num(self.P[a : b + 1][:, p] / self.P[a, p], nan=1.0).mean(1)
                if len(p)
                else np.ones(b - a + 1)
            )
            out.append(path[:-1])
            v = path[-1]
            g = new * (1 + self.H[k])
            w = g / g.sum() if g.sum() else new
        return pd.Series(
            np.append(np.concatenate(out), v), self.px.index[self.buy[0] : self.buy[len(picks)] + 1]
        )


# ---------------------------------------------------------------- how sure is it?
def spread(x, block=6, draws=5000, seed=0):
    """95% range of a yearly average, from blocks of months, because neighbouring months are not independent. Widened for the small number of blocks."""
    from scipy.stats import t

    rng, n = np.random.default_rng(seed), len(x)
    k = math.ceil(n / block)
    wide = math.sqrt(k / (k - 1)) * t.ppf(0.975, k - 1) / 1.96
    i = (rng.integers(0, n, (draws, k, 1)) + np.arange(block)).reshape(draws, -1)[:, :n] % n
    m = x.mean()
    return 12 * m, *(12 * (m + wide * (np.quantile(x[i].mean(1), [0.025, 0.975]) - m)))


def swapped(M, links, industry, look=MONTH, tries=100, seed=0):
    """The same rule, but every customer is swapped for a random company of the customer's own industry. Is it the links, or only the hot industries?"""
    rng = np.random.default_rng(seed)
    code = np.unique(
        [industry.get(c, "") if c != MARKET else "the market itself" for c in M.px.columns],
        return_inverse=True,
    )[1]
    order = np.argsort(code, kind="stable")
    first, size = (
        np.searchsorted(code[order], code),
        np.bincount(code)[code],
    )  # each company's industry is one stretch of order
    draw = lambda c: order[first[c] + (rng.random(len(c)) * size[c]).astype(int)]
    return np.array(
        [
            trade(M.run([np.array([s, draw(c)]) for s, c in links], look)[0], M.H)[0]
            for _ in range(tries)
        ]
    )


def summary(M, picks, r, rf):
    c = M.curve(picks)
    y = len(r) / 12
    x = r - rf
    return dict(
        yearly=(np.prod(1 + r)) ** (1 / y) - 1,
        sharpe=12 * x.mean() / (math.sqrt(12) * x.std(ddof=1)),
        drop=float((c / c.cummax() - 1).min()),
        curve=c,
    )


def backtest(edges, px, industry, rf=None, tries=100, every=None):
    """Everything about the past, or None when there are fewer than 24 months to look at. every: the links of the first version, for comparison."""
    M = Market(px)
    one = links_at(edges, px, M.ends[: len(M.H)])
    picks, all_ = M.run(one)
    use = [k for k, p in enumerate(picks) if len(p)]
    if not use or len(picks) - use[0] < 24:
        return None
    a = use[0]  # from the first month with enough suppliers on
    M.ends, M.buy, M.H, M.dates = M.ends[a:], M.buy[a:], M.H[a:], M.dates[a:]
    one, picks, all_ = one[a:], picks[a:], all_[a:]
    rf = (
        np.zeros(len(M.H))
        if rf is None
        else np.nan_to_num(rf.reindex(M.dates[: len(M.H)], method="ffill").values) / 1200
    )
    spy = [np.array([px.columns.get_loc(MARKET)])] * len(M.H)
    (r, turn), (e, _), (m, _) = trade(picks, M.H), trade(all_, M.H), trade(spy, M.H)
    out = dict(
        start=str(M.dates[0].date()),
        end=str(M.dates[-1].date()),
        months=len(r),
        suppliers=float(np.mean([len(x) for x in all_])),
        bought=float(np.mean([len(x) for x in picks])),
        turnover=turn,
        rows={
            "Suppliers of the companies that rose": summary(M, picks, r, rf),
            "All suppliers, no picking": summary(M, all_, e, rf),
            "S&P 500": summary(M, spy, m, rf),
        },
        edge=spread(r - e),
    )
    b, al = np.polyfit(m - rf, r - rf, 1)
    out.update(beta=float(b), alpha=float(12 * al))
    f = swapped(M, one, industry, tries=tries)
    out.update(
        swap=float(12 * (r - f.mean(0)).mean()),
        luck=float((1 + (f.mean(1) >= r.mean()).sum()) / (1 + len(f))),
        tries=len(f),
    )
    out["dear"] = spread(
        trade(picks, M.H, 0.005)[0] - trade(all_, M.H, 0.005)[0]
    )  # the same with five times the cost
    two = links_at(edges, px, M.ends[: len(M.H)], hops=2)
    out["other"] = {}
    first = (
        [("the first version, with every link", links_at(every, px, M.ends[: len(M.H)]), MONTH)]
        if every
        else []
    )
    for name, links, look in (
        *first,
        ("customers' last 3 months", one, 63),
        ("customers' last 6 months", one, 126),
        ("customers' last 12 months", one, 252),
        ("one step further: customers of the customers, last month", two, MONTH),
    ):
        p, q = M.run(links, look)
        ok = np.array([len(x) > 0 for x in p])
        if ok.sum() >= 24:
            out["other"][name] = spread((trade(p, M.H)[0] - trade(q, M.H)[0])[ok])
    return out


# ---------------------------------------------------------------- now, and from now on
def list_now(edges, px, names):
    """This month's list: [{id, name, symbol, score, what, url, customers: [(name, rise)]}], best first, and the ids of all suppliers with a score."""
    day = [len(px) - 1]
    link = links_at(edges, px, day)[0]
    rise = rises(px, day, MONTH)[0]
    x = score(link, rise, px.shape[1])
    buy, all_ = choose(x, px.iloc[-5:].notna().any().values)
    tell = lambda i: names.symbol.get(i, (i, ""))
    by = {(e["supplier"], e["customer"]): e for e in best(current(edges))}
    out = []
    for s in buy:
        i = px.columns[s]
        cs = sorted(
            (
                (float(rise[c]), px.columns[c])
                for a, c in zip(*link)
                if a == s and np.isfinite(rise[c])
            ),
            reverse=True,
        )
        e = next((by[i, c] for _, c in cs if (i, c) in by), {})
        out.append(
            dict(
                id=i,
                name=tell(i)[0],
                symbol=tell(i)[1],
                score=float(x[s]),
                what=e.get("what", ""),
                url=e.get("url", ""),
                customers=[(tell(c)[0], r) for r, c in cs[:4]],
            )
        )
    return out, [px.columns[s] for s in all_]


def keep_record(now, all_, day, path="record_v2.json", gap=25):
    """Writes this month's list down with its date, once a month. A list that was written down before the prices were known cannot be tuned afterwards."""
    f = Path(path)
    R = json.loads(f.read_text()) if f.exists() else []
    if now and (not R or (pd.Timestamp(day) - pd.Timestamp(R[-1]["day"])).days >= gap):
        R.append(dict(day=str(pd.Timestamp(day).date()), buy=[n["id"] for n in now], all=all_))
        f.write_text(json.dumps(R))
    return R


def live(R, px):
    """What the recorded lists earned since they were written down, bought one trading day later."""
    P, at = px.ffill(), [px.index.searchsorted(pd.Timestamp(r["day"]), side="right") for r in R]
    col = {c: i for i, c in enumerate(px.columns)}
    at = [i for i in at if i < len(px)]
    stop = at[1:] + [len(px) - 1]
    if not at or stop[-1] <= at[0]:
        return None
    H = np.nan_to_num(np.array([P.values[b] / P.values[a] - 1 for a, b in zip(at, stop)]))
    pick = lambda k: [np.array([col[i] for i in r[k] if i in col], int) for r in R[: len(at)]]
    total = lambda p: float(np.prod(1 + trade(p, H)[0]) - 1)
    return dict(
        since=str(px.index[at[0]].date()),
        lists=len(at),
        rise=total(pick("buy")),
        all=total(pick("all")),
        market=total([np.array([col[MARKET]])] * len(at)),
    )


# ---------------------------------------------------------------- the report and the page
def words(b, L, now, n_links):
    out = [
        "# Buying the suppliers of rising companies",
        "",
        "Every month: see which companies rose the most, buy the fifth of the suppliers whose customers did best, one day later, in equal parts. Each trade costs 0.1%. A customer counts when the supplier names it in its own annual report.",
        "",
    ]
    if b:
        g, lo, hi = b["edge"]
        sure = (
            "That is more than luck explains."
            if lo > 0
            else (
                "That is worse than no picking."
                if hi < 0
                else "Zero is inside that range, so this could be luck."
            )
        )
        out += [
            f"## {b['start']} to {b['end']}, {b['months']} months, about {b['suppliers']:.0f} suppliers to pick from, {b['bought']:.0f} bought",
            "",
            "| | A year, after costs | Sharpe ratio | Worst drop |",
            "|---|---|---|---|",
        ]
        out += [
            f"| {k} | {v['yearly']:+.1%} | {v['sharpe']:.2f} | {v['drop']:.0%} |"
            for k, v in b["rows"].items()
        ]
        out += [
            "",
            f"- **What the picking adds to simply owning all suppliers: {g:+.1%} a year (95% range {lo:+.1%} to {hi:+.1%}).** {sure}",
            (
                f"- With every customer swapped for a random company of its industry, the rule earns {b['swap']:+.1%} a year less. {b['luck']:.0%} of {b['tries']} swaps did at least as well as the real links."
                if b["swap"] >= 0
                else f"- With every customer swapped for a random company of its industry, the rule earns {-b['swap']:.1%} a year more. {b['luck']:.0%} of {b['tries']} swaps did at least as well as the real links."
            ),
            f"- Against the market: {b['alpha']:+.1%} a year beyond its share of the market's moves (beta {b['beta']:.2f}). About {b['turnover']:.0%} of the money moves to other suppliers each month.",
            f"- If every trade cost 0.5% instead of 0.1%, the picking would add {b['dear'][0]:+.1%} a year ({b['dear'][1]:+.1%} to {b['dear'][2]:+.1%}).",
            "",
            "Other versions of the rule, to see how much depends on the choice (what the picking adds a year):",
            "",
        ]
        out += [f"- {k}: {v[0]:+.1%} ({v[1]:+.1%} to {v[2]:+.1%})" for k, v in b["other"].items()]
        out += [
            "",
            "Beating the S&P 500 proves little here: the list holds companies that are still around and linked to large companies today, so it leans towards winners. The fair comparison is with all suppliers, which lean the same way.",
        ]
    else:
        out += [
            "There are not enough months yet for a test of the past. It needs the reports back to 2018 (`python alphaweave.py history`)."
        ]
    out += ["", "## Since it was written down", ""] + (
        [
            f"{L['lists']} list(s) since {L['since']}: {L['rise']:+.1%}. All suppliers: {L['all']:+.1%}. S&P 500: {L['market']:+.1%}. These lists were saved before the prices were known."
        ]
        if L
        else [
            "The first list has just been saved. Run this once a month, and an honest record grows here."
        ]
    )
    out += [
        "",
        f"## This month's list ({len(now)} suppliers, from {n_links:,} links)",
        "",
        "| Supplier | Its customers, last month against the S&P 500 | Supplies |",
        "|---|---|---|",
    ]
    out += [
        f"| {n['name']} ({n['symbol']}) | {', '.join(f'{c} {r:+.0%}' for c, r in n['customers'])} | {n['what']} |"
        for n in now[:30]
    ]
    return "\n".join(out + ["", "This is a research result, not investment advice.", ""])


def page(b, L, now, day):
    """investor.html: the growth of 10,000 dollars, this month's list, and the honest numbers."""
    lines = []
    if b:
        for k, v in b["rows"].items():
            c = v["curve"].iloc[::5]
            lines.append(dict(name=k, v=[round(10000 * x) for x in c]))
        days = [str(d.date()) for d in next(iter(b["rows"].values()))["curve"].iloc[::5].index]
    D = dict(
        day=str(day),
        lines=lines,
        days=days if b else [],
        rows=(
            [
                [k, f"{v['yearly']:+.1%}", f"{v['sharpe']:.2f}", f"{v['drop']:.0%}"]
                for k, v in b["rows"].items()
            ]
            if b
            else []
        ),
        edge=[round(100 * float(x), 1) for x in b["edge"]] if b else None,
        luck=b and round(100 * b["luck"]),
        months=b and b["months"],
        live=L,
        now=now,
    )
    s = (
        Path(__file__)
        .with_name("invest.html")
        .read_text(encoding="utf-8")
        .replace("__DATA__", json.dumps(D, ensure_ascii=False).replace("</", "<\\/"))
    )
    Path("investor.html").write_text(s, encoding="utf-8")


def invest(edges, px, industry, names, rf=None, tries=100):
    px, every = whole_days(px), edges
    edges = own_customers(edges)
    b = backtest(edges, px, industry, rf, tries, every)
    now, all_ = list_now(edges, px, names)
    day = px.index[-1]
    R = keep_record(now, all_, day)
    L = live(R, px)
    text = words(b, L, now, len(best(current(edges))))
    Path("investor.md").write_text(text, encoding="utf-8")
    page(b, L, now, day.date())
    print(text)
    print("The same as a page with a chart: investor.html")
    return b, now
