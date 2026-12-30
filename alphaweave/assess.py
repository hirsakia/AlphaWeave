"""What holds, and what does not? Every claim about the chain, checked once more.

Written after the first results were seen. So it can weaken a claim, but a new "yes" in here is a second look and not a proof.
All ranges are 95% ranges from drawing whole blocks anew: half years of days for returns, quarters for forecasts.
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd

import pipeline, sales
from invest import COST, FEWEST, Market, TOP, spread, whole_days
from pipeline import (
    ALL,
    CAP,
    DAYS,
    FULL,
    INDEX,
    MARKET,
    PICK,
    hold,
    returns_before,
    tail_sizes,
    worst,
)

BLOCK, DRAWS = 126, 2000


# ---------------------------------------------------------------- how sure?
def blocks(n, block=BLOCK, draws=DRAWS, seed=0):
    """Days drawn anew in blocks of half a year, and how much wider the range must be because there are only a few blocks."""
    from scipy.stats import t

    rng = np.random.default_rng(seed)
    k = math.ceil(n / block)
    start = rng.integers(0, n, (draws, k, 1))
    return ((s + np.arange(block)).ravel()[:n] % n for s in start), math.sqrt(k / (k - 1)) * t.ppf(
        0.975, k - 1
    ) / 1.96


def sure(stat, *series):
    """(value, low, high) of a number that is computed from daily series, all drawn with the same days."""
    i, wide = blocks(len(series[0]))
    m = stat(*series)
    x = np.array([stat(*(s[j] for s in series)) for j in i])
    lo, hi = np.quantile(x, [0.025, 0.975])
    return float(m), float(m + wide * (lo - m)), float(m + wide * (hi - m))


sharpe = lambda a, cash: math.sqrt(252) * (a - cash).mean() / (a - cash).std(ddof=1)
sharpe_gap = lambda a, b, cash: sharpe(a, cash) - sharpe(b, cash)


def cash_gap(a, b, cash):
    """How much more a earns in a year than a mix of b and cash that has the same bad days."""
    c = cash.mean()
    s = (worst(a) - c) / (worst(b) - c)
    return 252 * (a.mean() - (s * b.mean() + (1 - s) * c))


def beyond_market(a, m, cash):
    """What a earns in a year beyond its share of the market's moves."""
    x, y = m - cash, a - cash
    return 252 * (y.mean() - np.cov(x, y)[0, 1] / x.var(ddof=1) * x.mean())


# ---------------------------------------------------------------- portfolios with other choices
def calm_sizes(R, cap):
    """The simple way: less of the jumpy stocks (one over the volatility), with the same largest part."""
    w = 1 / np.maximum(R.std(0), 1e-6)
    w /= w.sum()
    cap = max(cap, 2 / len(w))
    for _ in range(100):
        over = w > cap + 1e-12
        if not over.any():
            break
        free = w < cap - 1e-12
        extra = (w[over] - cap).sum()
        w[over] = cap
        w[free] += extra * w[free] / w[free].sum()
    return w


class Months:
    """For every month: the suppliers to choose from. The same ones as in the pipeline."""

    def __init__(self, T, F, px, lag=1):
        self.T, self.F, self.px, self.M = T, F, px, Market(px, lag)
        col = {c: i for i, c in enumerate(px.columns)}
        place = np.array([col.get(i, -1) for i in T.ids])
        seen = px.notna().rolling(DAYS + 1).sum().values
        self.col, self.choice, begin = col, [], None
        for k in range(len(self.M.H)):
            r = np.flatnonzero((T.month == k) & np.isfinite(F[sales.SPEND]) & (place[T.who] >= 0))
            c = place[T.who[r]]
            ok = self.M.live[self.M.buy[k], c] & (seen[self.M.ends[k], c] >= 0.95 * DAYS)
            r, c = r[ok], c[ok]
            if len(r) >= FEWEST:
                begin = k if begin is None else begin
                self.choice.append((k, r, c))
        M = self.M
        self.first = begin
        M.ends, M.buy, M.H, M.dates = M.ends[begin:], M.buy[begin:], M.H[begin:], M.dates[begin:]

    def weights(self, pick=True, size=None, top=TOP, cap=CAP, days=DAYS, skip=()):
        """pick: only the fifth that the customers push up most. size: None (equal parts), "tail" or "calm"."""
        F, M, W = self.F, self.M, []
        for n, (k, r, c) in enumerate(self.choice):
            if len(skip):
                keep = ~np.isin(c, skip)
                r, c = r[keep], c[keep]
            if pick:
                push = (F[sales.SPEND] - F[sales.PLAIN])[r]
                c = c[np.argsort(-push, kind="stable")[: max(5, round(top * len(r)))]]
            w = np.zeros(M.n)
            if size is None:
                w[c] = 1 / len(c)
            else:
                R = returns_before(self.px, M.ends[n], c, days)
                if size == "tail":
                    g = W[-1] * (1 + M.H[n - 1]) if W else np.zeros(M.n)
                    g = g / g.sum() if W else g
                    w[c] = tail_sizes(R, g[c], cap)
                else:
                    w[c] = calm_sizes(R, cap)
            W.append(w)
        return W

    def run(self, cost=COST, **choice):
        """(monthly returns, daily returns, sizes)."""
        W = self.weights(**choice)
        m, curve, _ = hold(W, self.M, cost)
        return m, curve.pct_change().values[1:], np.array(W)


# ---------------------------------------------------------------- do suppliers follow their customers?
def by_quarter(more, push, q, middle=np.mean):
    """For every quarter: how far apart the fifth pushed up most and the fifth pushed down most end up, in points."""
    out = {}
    for g in np.unique(q):
        i = np.flatnonzero(q == g)
        if len(i) >= 25:
            i = i[np.argsort(push[i], kind="stable")]
            k = len(i) // 5
            out[g] = 100 * (middle(more[i[-k:]]) - middle(more[i[:k]]))
    return out


def average(x, draws=4000, seed=0):
    """(average, 95% range) over quarters."""
    from scipy.stats import t

    x = np.asarray(x, float)
    n = len(x)
    rng = np.random.default_rng(seed)
    m = x.mean()
    lo, hi = np.quantile(x[rng.integers(0, n, (draws, n))].mean(1), [0.025, 0.975])
    w = math.sqrt(n / (n - 1)) * t.ppf(0.975, n - 1) / 1.96
    return float(m), float(m + w * (lo - m)), float(m + w * (hi - m))


def follow(T, F):
    ok = T.last.astype(bool) & np.isfinite(F[sales.SPEND])
    y, plain = T.y[ok], F[sales.PLAIN][ok]
    q, s = np.array([sales.quarter(e + 91) for e in T.end[ok]]), T.who[ok]
    more, push = y - plain, (F[sales.SPEND] - F[sales.PLAIN])[ok]
    real = by_quarter(more, push, q)
    fake = [by_quarter(more, (f - F[sales.PLAIN])[ok], q) for f in F[sales.RANDOM]]
    Q = sorted(real)
    a = np.array([real[g] for g in Q])
    b = np.mean([[f[g] for g in Q] for f in fake], axis=0)
    mid = by_quarter(more, push, q, np.median)
    half = len(Q) // 2
    with_, without = np.abs(y - F[sales.SPEND][ok]), np.abs(more)
    own = np.full(
        len(y), np.nan
    )  # each supplier's usual change, from the outcomes that were known by then
    use = T.last.astype(bool)
    told, who, change, now = T.told[use], T.who[use], np.abs(T.y[use]), T.m[T.month[ok]]
    for i in range(len(y)):
        p = change[(who == s[i]) & (told <= now[i])]
        own[i] = max(np.median(p), 0.005) if len(p) >= 4 else np.nan
    g = np.isfinite(own)
    scaled = np.clip((with_ - without)[g] / own[g], -5, 5)
    return dict(
        real=average(a),
        random=average(b),
        gap=average(a - b),
        middle=average([mid[g_] for g_ in Q]),
        first=average(a[:half]),
        second=average(a[half:]),
        better=sales.sure((with_ < without).astype(float) - 0.5, (q, s)),
        scaled=sales.sure(scaled, (q[g], s[g])),
        usual=float(np.mean(np.clip(without[g] / own[g], 0, 20))),
        n=len(y),
        quarters=(Q[0], Q[half - 1], Q[half], Q[-1]),
    )


# ---------------------------------------------------------------- is it only a few suppliers?
def fifths(push, q):
    """+1 for the fifth of each quarter that is pushed up most, -1 for the fifth that is pushed down most, else 0."""
    side = np.zeros(len(push), int)
    for g in np.unique(q):
        i = np.flatnonzero(q == g)
        if len(i) >= 25:
            i = i[np.argsort(push[i], kind="stable")]
            k = len(i) // 5
            side[i[-k:]], side[i[:k]] = 1, -1
    return side


def apart(more, sides, group, draws=4000, seed=0):
    """How far apart the outer fifths end up, in points, when whole groups (quarters or suppliers) are drawn anew. sides: one sorting, or several whose average counts. Returns (value, one value for each draw, number of groups)."""
    c = np.unique(group, return_inverse=True)[1]
    n = c.max() + 1
    S = np.zeros((4, n))
    for side in sides:
        for j, v in ((0, 1), (2, -1)):
            m = side == v
            S[j] += np.bincount(c[m], more[m], n)
            S[j + 1] += np.bincount(c[m], minlength=n)
    f = lambda A: 100 * (A[..., 0] / A[..., 1] - A[..., 2] / A[..., 3])
    rng = np.random.default_rng(seed)
    w = rng.multinomial(n, np.full(n, 1 / n), draws)
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(f(S.sum(1))), f(w @ S.T), n


def wider(more, sides, groups, minus=None):
    """(how far apart the outer fifths end up, 95% range). Each kind of group is drawn anew, and the wider range counts. minus: other sortings of the same rows, to get the difference."""
    from scipy.stats import t

    best = None
    for g in groups:
        v, x, n = apart(more, sides, g)
        if minus is not None:
            v2, x2, _ = apart(more, minus, g)
            v, x = v - v2, x - x2  # the same draws for both
        x = x[np.isfinite(x)]
        w = math.sqrt(n / (n - 1)) * t.ppf(0.975, n - 1) / 1.96
        r = (v, *(v + w * (np.quantile(x, [0.025, 0.975]) - v)))
        if best is None or r[2] - r[1] > best[2] - best[1]:
            best = r
    return best


def carried(T, F, industry):
    """Rows of (who, suppliers, forecasts, real customers, real against random customers): each with the wider of two ranges, quarters drawn anew and suppliers drawn anew."""
    ok = T.last.astype(bool) & np.isfinite(F[sales.SPEND])
    plain = F[sales.PLAIN][ok]
    more = T.y[ok] - plain
    q, s = np.array([sales.quarter(e + 91) for e in T.end[ok]]), T.who[ok]
    side = fifths(F[sales.SPEND][ok] - plain, q)
    fake = [fifths(f[ok] - plain, q) for f in F[sales.RANDOM]]
    for g in np.unique(q):
        more[q == g] -= more[q == g].mean()  # against the average supplier of the quarter

    both = lambda m: (
        wider(more[m], [side[m]], (q[m], s[m])),
        wider(more[m], [side[m]], (q[m], s[m]), [f[m] for f in fake]),
    )
    code = np.array([industry.get(T.ids[i], "") for i in s])
    top = np.argsort(-np.bincount(s, more * side, len(T.ids)))[:10]
    big = T.has_big[ok].astype(bool)
    chips, health = np.isin(code, ["35", "36"]), np.isin(code, ["28", "80", "38"])
    rows = []
    for name, m in (
        ("All suppliers", np.ones(len(s), bool)),
        ("Without the ten that carry it most", ~np.isin(s, top)),
        ("Chips, computers and electronics", chips),
        ("Drugs, devices and health", health),
        ("All others", ~chips & ~health),
        ("Suppliers with a big customer", big),
        ("Suppliers without one", ~big),
    ):
        if (
            len(np.unique(s[m])) >= 30 and min((side[m] == 1).sum(), (side[m] == -1).sum()) >= 30
        ):  # a range from a few companies means little
            rows.append((name, len(np.unique(s[m])), int(m.sum()), *both(m)))
    return rows, [T.ids[i] for i in top]


# ---------------------------------------------------------------- how often to retrain?
def retrain(T, F):
    """The same forecasts from models that learn anew once, every year or every month, and from all the past or only the last years."""
    ok = T.last.astype(bool) & np.isfinite(F[sales.SPEND])
    y, q, s = T.y[ok], np.array([sales.quarter(e + 91) for e in T.end[ok]]), T.who[ok]
    base = np.abs(y - F[sales.SPEND][ok])
    rows = []
    first = int(T.month[np.isfinite(F[sales.SPEND])].min())
    start = pd.Timestamp.fromordinal(int(T.m[first]))
    for name, memory, every, window in (
        ("once, never again", f"what was known in {start:%B %Y}", 10**6, None),
        ("every year", "all the past", 12, None),
        ("**every month (ours)**", "all the past", 1, None),
        ("every month", "the last 3 years", 1, 1096),
        ("every month", "the last 18 months", 1, 548),
    ):
        plain, full = (
            sales.walk(T, T.x[v], every=every, window=window)[ok]
            for v in (sales.PLAIN, sales.SPEND)
        )
        miss = np.abs(y - full)
        a = sales.apart(y - plain, full - plain, q)
        late = q >= np.unique(q)[-8]
        x = sales.sure(miss - base, (q, s))
        rows.append(
            f"| {name} | {memory} | {100 * miss.mean():.2f} | "
            + (
                ""
                if "ours" in name
                else f"{100 * x[0]:+.2f} ({100 * x[1]:+.2f} to {100 * x[2]:+.2f})"
            )
            + f" | {100 * miss[late].mean():.2f} | {a[0]:.1f} ({a[1]:+.1f} to {a[2]:+.1f}) |"
        )
    text = "\n".join(
        [
            "# What is retraining worth?",
            "",
            f"{len(y):,} forecasts, the same ones for every row.",
            "",
            "| The sales model learns anew | from | Average miss (MAE, points of growth) | Against ours (95% range) | Average miss in the last two years | Outer fifths apart, points |",
            "|---|---|---|---|---|---|",
            *rows,
            "",
            "The rule (every month, all the past) was fixed before any result was seen. This table shows what it is worth. It does not choose a new one.",
            "",
        ]
    )
    Path("retrain.md").write_text(text, encoding="utf-8")
    print("\n" + text)
    return rows


# ---------------------------------------------------------------- the report
def years(x, have):
    """How many years of data it would take until a value of this size stands out from luck."""
    return have * ((x[2] - x[1]) / 2 / max(abs(x[0]), 1e-9)) ** 2


def say(x, good=1):
    _, lo, hi = x
    return (
        "**yes**"
        if (lo > 0 if good > 0 else hi < 0)
        else "**no**" if (hi < 0 if good > 0 else lo > 0) else "not shown"
    )


def run(T, F, px, bill=None, funds=None, industry=None, names=None):
    px = whole_days(px)
    W = Months(T, F, px)
    M = W.M
    kinds = {
        "all": dict(pick=False),
        "pick": {},
        "full": dict(size="tail"),
        "calm": dict(size="calm"),
    }
    R = {k: W.run(**c) for k, c in kinds.items()}
    D = {k: r[1] for k, r in R.items()}
    mon = {k: r[0] for k, r in R.items()}
    spy = np.zeros(M.n)
    spy[W.col[MARKET]] = 1
    m_, curve, _ = hold([spy] * len(M.H), M)
    D["spy"], mon["spy"] = curve.pct_change().values[1:], m_
    dates = curve.index[1:]
    cash = (
        np.zeros(len(dates))
        if bill is None
        else np.nan_to_num(bill.reindex(dates, method="ffill").values) / 25200
    )
    pc = lambda x: f"{x[0]:+.1%} a year ({x[1]:+.1%} to {x[2]:+.1%})"
    sh = lambda x: f"{x[0]:+.2f} ({x[1]:+.2f} to {x[2]:+.2f})"
    dy = lambda x: f"{-x[0]:+.2%} ({-x[2]:+.2%} to {-x[1]:+.2%})"
    pt = lambda x: f"{x[0]:+.1f} points ({x[1]:+.1f} to {x[2]:+.1f})"
    bad = lambda a, b: worst(a) - worst(b)
    E = follow(T, F)
    rows, add = [], lambda q, x, text, good=1: rows.append(f"| {q} | {say(x, good)} | {text} |")
    x = sure(bad, D["full"], D["pick"])
    add(
        "**Size.** Are the bad days smaller than with equal parts?",
        x,
        dy(x) + " on the worst 5% of days",
    )
    x = sure(cash_gap, D["full"], D["pick"], cash)
    share = (worst(D["full"]) - cash.mean()) / (worst(D["pick"]) - cash.mean())
    add(
        f"Does it beat equal parts with {1 - share:.0%} in cash, which has the same bad days?",
        x,
        pc(x),
    )
    x = sure(sharpe_gap, D["full"], D["pick"], cash)
    add("Is the Sharpe ratio better than with equal parts?", x, sh(x))
    x = sure(sharpe_gap, D["full"], D["calm"], cash)
    y = sure(bad, D["full"], D["calm"])
    add(
        "Is it better than the simple way, less of the jumpy stocks (one over the volatility)?",
        x,
        f"Sharpe ratio {sh(x)}, bad days {dy(y)}",
    )
    x = spread(mon["pick"] - mon["all"])
    need = [("the extra return of the picks", x)]
    add("**Pick.** More return than all suppliers in equal parts?", x, pc(x))
    x = sure(
        lambda a, b, m, c: beyond_market(a, m, c) - beyond_market(b, m, c),
        D["pick"],
        D["all"],
        D["spy"],
        cash,
    )
    add("Also beyond its share of the market's moves?", x, pc(x))
    gain = ((R["pick"][2] - R["all"][2]) * M.H).sum(0)
    best = np.argsort(-gain)[:5]
    a, b = W.run(skip=best)[0], W.run(skip=best, pick=False)[0]
    x = spread(a - b)
    add(
        "Without the five stocks that helped it most?",
        x,
        pc(x) + ". Left out: " + ", ".join(px.columns[i] for i in best),
    )
    x = sure(sharpe_gap, D["full"], D["all"], cash)
    need.append(("the better Sharpe ratio of the whole chain", x))
    add(
        "**The whole chain.** A better Sharpe ratio than all suppliers in equal parts?",
        x,
        f"{sharpe(D['full'], cash):.2f} against {sharpe(D['all'], cash):.2f}: {sh(x)}",
    )
    x = sure(sharpe_gap, D["full"], D["spy"], cash)
    add(
        "Than the S&P 500? (flattered, see the last line)",
        x,
        f"{sharpe(D['full'], cash):.2f} against {sharpe(D['spy'], cash):.2f}: {sh(x)}",
    )
    add(
        "**Predict.** Do suppliers follow their real customers?",
        E["real"],
        f"the outer fifths end up {pt(E['real'])} apart",
    )
    add(
        "More than random companies of the customers' industries?",
        E["gap"],
        f"random ones: {pt(E['random'])}. Difference: {pt(E['gap'])}",
    )
    add("Also for the typical supplier (median)?", E["middle"], pt(E["middle"]))
    better = tuple(50 + 100 * v for v in E["better"])
    add(
        "Do the customers make more than half of the forecasts better?",
        E["better"],
        f"{better[0]:.1f}% ({better[1]:.1f}% to {better[2]:.1f}%)",
    )
    add(
        "Is the average miss smaller, counted in each supplier's own usual change?",
        E["scaled"],
        f"{E['usual']:.2f} usual changes without them, {E['scaled'][0]:+.3f} with them ({E['scaled'][1]:+.3f} to {E['scaled'][2]:+.3f})",
        -1,
    )
    flat = []
    for f, what in (
        ("RSP", "a fund with the whole S&P 500 in equal parts (RSP)"),
        ("IWM", "a fund with 2,000 small companies (IWM)"),
    ):
        if funds is not None and f in funds:
            p = funds[f].reindex(px.index).ffill().values
            r = np.array([p[b] / p[a] - 1 for a, b in zip(M.buy, M.buy[1:])])
            if np.isfinite(r).all():
                flat.append(f"{pc(spread(mon['all'] - r))} more than {what}")
    if flat:
        rows.append(
            f"| **The list.** How much do the missing companies flatter us? | at most this much | all suppliers in equal parts, so without any choice, earned {' and '.join(flat)} |"
        )
    h = len(M.H) // 2
    cut = int(np.searchsorted(dates, M.dates[h], side="right"))
    parts = [(slice(0, cut), slice(0, h)), (slice(cut, None), slice(h, None))]
    two = [
        "| | "
        + " | ".join(
            f"{M.dates[a].date()} to {M.dates[b].date()}"
            for a, b in ((0, h), (h, len(M.dates) - 1))
        )
        + " |",
        "|---|---|---|",
    ]
    for name, fn in (
        (
            "Size: bad days against equal parts",
            lambda d, m: f"{-bad(D['full'][d], D['pick'][d]):+.2%}",
        ),
        (
            "Size: Sharpe ratio against equal parts",
            lambda d, m: f"{sharpe_gap(D['full'][d], D['pick'][d], cash[d]):+.2f}",
        ),
        (
            "Pick: return a year against all suppliers",
            lambda d, m: f"{12 * (mon['pick'][m] - mon['all'][m]).mean():+.1%}",
        ),
        (
            "Whole chain: Sharpe ratio against all suppliers",
            lambda d, m: f"{sharpe_gap(D['full'][d], D['all'][d], cash[d]):+.2f}",
        ),
    ):
        two.append(f"| {name} | " + " | ".join(fn(d, m) for d, m in parts) + " |")
    two.append(
        f"| Predict: the outer fifths apart (quarters {E['quarters'][0]} to {E['quarters'][1]}, {E['quarters'][2]} to {E['quarters'][3]}) | {E['first'][0]:+.1f} points | {E['second'][0]:+.1f} points |"
    )
    other = [
        "| | Pick: return a year against all suppliers | Size: bad days | Whole chain: Sharpe ratio against all suppliers |",
        "|---|---|---|---|",
    ]
    gaps = []
    late = Months(T, F, px, 5)
    for name, on, a, b, f in (
        ("as fixed", W, dict(pick=False), {}, dict(size="tail")),
        ("buy the best tenth", W, dict(pick=False), dict(top=0.1), dict(top=0.1, size="tail")),
        ("buy the best third", W, dict(pick=False), dict(top=1 / 3), dict(top=1 / 3, size="tail")),
        ("at most 10% in one company", W, dict(pick=False), {}, dict(cap=0.1, size="tail")),
        ("at most 3%", W, dict(pick=False), {}, dict(cap=0.03, size="tail")),
        ("sizes from one year of prices", W, dict(pick=False), {}, dict(days=252, size="tail")),
        ("from half a year", W, dict(pick=False), {}, dict(days=126, size="tail")),
        ("bought a week later", late, dict(pick=False), {}, dict(size="tail")),
        (
            "0.3% for every trade",
            W,
            dict(pick=False, cost=0.003),
            dict(cost=0.003),
            dict(size="tail", cost=0.003),
        ),
    ):
        a, b, f = on.run(**a), on.run(**b), on.run(**f)
        n = min(len(a[1]), len(cash))
        gaps.append(sharpe_gap(f[1][:n], a[1][:n], cash[:n]))
        other.append(
            f"| {name} | {12 * (b[0] - a[0]).mean():+.1%} | {-bad(f[1], b[1]):+.2%} | {gaps[-1]:+.2f} |"
        )
    who, table = [], None
    if industry is not None:
        table, top = carried(T, F, industry)
        tell = lambda i: names.symbol.get(i, (i, i))[0] if names else i
        who = [
            "## Do suppliers follow their customers, or is it only a few of them?",
            "",
            "How far apart the outer fifths end up. The range is the wider of two: quarters drawn anew, and suppliers drawn anew.",
            "",
            "| | Suppliers | Forecasts | Real customers | More than random companies |",
            "|---|---|---|---|---|",
            *[f"| {name} | {a} | {b:,} | {pt(x)} | {pt(y)} |" for name, a, b, x, y in table],
            "",
            "The ten: "
            + ", ".join(tell(i) for i in top)
            + ". Leaving them out is a hard test, because they are chosen for helping most.",
            "",
        ]
    text = "\n".join(
        [
            "# What holds?",
            "",
            f"{M.dates[0].date()} to {M.dates[-1].date()}, {len(M.H)} months, {E['n']:,} forecasts. \"Not shown\" means that luck is enough to explain it. 95% ranges in brackets.",
            "",
            "| Question | Answer | Numbers |",
            "|---|---|---|",
            *rows,
            "",
            "Time that it would take to show effects of this size: "
            + "; ".join(
                f"{what}, {'more than 200' if years(x, len(M.H) / 12) > 200 else f'about {years(x, len(M.H) / 12):.0f}'} years"
                for what, x in need
                if not (x[1] > 0 or x[2] < 0)
            )
            + ".",
            "",
            *who,
            "## The same in both halves?",
            "",
            *two,
            "",
            "## With other choices",
            "",
            *other,
            "",
            f"The whole chain has a better Sharpe ratio than all suppliers with {sum(g > 0 for g in gaps)} of {len(gaps)} choices.",
            "",
            'Written after the first results were seen: it can weaken a claim, but a new "yes" here is a second look, not a proof. This is a research result, not investment advice.',
            "",
        ]
    )
    Path("assess.md").write_text(text, encoding="utf-8")
    print("\n" + text)
    return dict(D=D, months=mon, cash=cash, E=E, gaps=gaps, M=M, who=table)
