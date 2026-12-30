"""Can anybody earn money with what AlphaWeave reads?

A signal earns money only when it knows something that the price does not know yet. What customers sell is news that everybody watches, and a supplier's stock does not follow it any more (proof.md).
What a company quietly changed in its annual report is just as public, but few people compare two reports of a hundred pages. Studies found that prices take months to notice (Cohen, Malloy and Nguyen 2020; Patatoukas 2012). The small model has read every report, so it can compare them all.

Every signal comes from two annual reports in a row and counts from the day after the filing, until the next report or for 400 days.
    NAMES    customers that are new in the report, minus customers that are not mentioned any more
    WEIGHT   how much more the sales depend on a few large customers than a year before, from the companies' own tags
    WORDS    how little the paragraphs about customers and suppliers changed
    ALL      the three together, by rank
Beside it stands an idea of my own, in hidden.py: companies that ride a wave which starts in other industries.

At every month end all companies are sorted against the others of their industry. One day later the best fifth is bought and the worst fifth is sold short, each in equal parts, for a month. Every dollar traded costs 0.2%.
Fixed before any result was seen. Two main tests, each with a 97.5% range: do ALL, and the wave in stocks that do not move with it yet, earn anything after costs, beyond the six known factors (market, size, value, profitability, investment, momentum)?
Only companies that are listed today have prices here. If the signal works, those that failed would mostly be among the ones sold short, so without them it looks weaker than it is. To be sure it takes prices of dead companies (CRSP).
"""

import gzip, json, math, os, pickle, re, time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import sales, student
from follow import MARKET
from invest import MONTH, Market, whole_days
from sales import LIFE, day
from student import CUSTOMER, FOLDER

NAMES, WEIGHT, WORDS_, ALL = (
    "Customers gained and lost",
    "Weight of the large customers",
    "Wording about customers and suppliers",
    "**All three together**",
)
WHOLE, STOCKS, PUSH = (
    "Known since 2020: wording of the whole report",
    "Known since 2008: the customers' stocks last month",
    "What we had: the customers' sales",
)
COST, LIQUID, FEWEST, CAP, TOP, SHORT = (
    0.002,
    1e6,
    100,
    3.0,
    0.2,
    200,
)  # cost of trading one dollar | dollars that change hands on a usual day | companies needed in a month | the largest rise in a month that counts | the part that is bought and sold | words that a report must have about customers and suppliers
ABOUT = re.compile(
    r"\b(customers?|suppliers?|vendors?|subcontract\w*|contract manufactur\w*|(?:sole|single)[- ]sourc\w*|supply (?:chain|agreement)s?|distributors?)\b",
    re.I,
)
STOP = set(
    "the and for that with our are was were from have has had not this these those which their its may can could would will any all such other than into been being also but they them there under over more most some each per between during upon through however including included include related certain".split()
)


# ---------------------------------------------------------------- two reports in a row
def in_a_row(jobs):
    """{company: [(report before, report)]}: annual reports whose years follow each other."""
    by, out = defaultdict(list), {}
    for r, i, _ in jobs:
        if r.get("period") and r.get("filed"):
            by[i].append(r)
    for i, R in by.items():
        R.sort(key=lambda r: (r["period"], r["filed"]))
        P = [
            (a, b)
            for a, b in zip(R, R[1:])
            if 300 <= day(b["period"]) - day(a["period"]) <= 430 and b["filed"] > a["filed"]
        ]
        if P:
            out[i] = P
    return out


_sec = None


def _bags(accession):
    """Word counts of the paragraphs about customers and suppliers, and of the whole report."""
    f = _sec.cache / "text" / f"{accession}.gz"
    if not f.exists():
        return None
    some, whole = Counter(), Counter()
    for p in gzip.decompress(f.read_bytes()).decode().split("\n"):
        w = [x for x in re.findall(r"[a-z]{3,}", p.lower()) if x not in STOP]
        whole.update(w)
        if " | " not in p and ABOUT.search(p):
            some.update(w)
    return some, whole


def alike(a, b):
    """How alike two word counts are: 1 is the same, 0 is nothing in common. A word that stands ten times counts little more than one that stands five times."""
    f = lambda c: {k: 1 + math.log(v) for k, v in c.items()}
    a, b = f(a), f(b)
    return sum(v * b[k] for k, v in a.items() if k in b) / math.sqrt(
        sum(v * v for v in a.values()) * sum(v * v for v in b.values())
    )


def _wording(job):
    i, P = job
    bag, out = {}, []
    for a, b in P:
        for r in (a, b):
            if r["accession"] not in bag:
                bag[r["accession"]] = _bags(r["accession"])
        x, y = bag[a["accession"]], bag[b["accession"]]
        if (
            x and y and min(sum(x[0].values()), sum(y[0].values())) >= SHORT
        ):  # a report that only points to another document says nothing
            out.append((i, b["accession"], alike(x[0], y[0]), alike(x[1], y[1])))
    return out


def wording(sec, pairs):
    """{accession: (how alike the paragraphs about supply are to those of the year before, the same for the whole report)}"""
    import multiprocessing as mp

    global _sec
    _sec = sec
    with mp.get_context("fork").Pool(min(16, os.cpu_count() or 1)) as pool:
        return {
            a: (x, y)
            for part in pool.imap_unordered(_wording, sorted(pairs.items()), chunksize=8)
            for _, a, x, y in part
        }


def customers(D, S, names):
    """{accession: (companies named as customers, all companies named at all)}. A company that was bought keeps the name of its buyer here, so that a merger does not look like a lost customer."""
    same = {
        i: names.exact[t] for t, (i, _) in getattr(names, "early", {}).items() if t in names.exact
    }
    out = {r["accession"]: (set(), set()) for r in D["reports"]}
    for n, (r, c) in enumerate(zip(D["report"], D["company"])):
        a = D["reports"][r]["accession"]
        c = same.get(c, c)
        out[a][1].add(c)
        if S[n, CUSTOMER] >= 0:
            out[a][0].add(c)
    return out


def changed(old, new):
    """(new customers - lost customers) / all of them. Only a company that the other report does not mention at all is new or lost. None when nobody is named."""
    (c0, all0), (c1, all1) = old, new
    every = c0 | c1
    return (len(c1 - all0) - len(c0 - all1)) / len(every) if every else None


def weight(shares):
    """{last day of a year: the sum of the squared shares of the large customers in that year's sales} from one report. shares: see tags.read_shares."""
    best, out = {}, defaultdict(float)
    for who, start, end, x in shares:
        if 340 <= day(end) - day(start) <= 385 and 0 < x <= 1:
            best[end, who] = max(x, best.get((end, who), 0))
    total = defaultdict(float)
    for (end, _), x in best.items():
        total[end] += x
        out[end] += x * x
    return {e: v for e, v in out.items() if total[e] <= 1.05}


def heavier(old, new, period):
    """How much the weight of the large customers rose in a year. The year before is taken from the same report, or else from the report before. old: None when that report was not looked at. None when it is not known."""
    at = lambda W, d: next((v for e, v in W.items() if abs(day(e) - d) <= 15), None)
    d = day(period)
    now, before = at(new, d), at(new, d - 365)
    if before is None and old is not None:
        before = (
            at(old, d - 365) or 0.0
        )  # the report before tagged nobody: there was no large customer
    return None if before is None or not new else (now or 0.0) - before


def events(pairs, words, named, shares):
    """One line for each report that follows another one: (company, day filed, the four signals). NaN where a signal is not known."""
    nan, out = float("nan"), []
    W = {a: weight(s) for a, s in shares.items()}
    for i, P in pairs.items():
        for a, b in P:
            x = (
                changed(named[a["accession"]], named[b["accession"]])
                if a["accession"] in named and b["accession"] in named
                else None
            )
            y = (
                heavier(W.get(a["accession"]), W[b["accession"]], b["period"])
                if b["accession"] in W
                else None
            )
            z = words.get(b["accession"], (nan, nan))
            out.append((i, day(b["filed"]), nan if x is None else x, nan if y is None else y, *z))
    return pd.DataFrame(out, columns=["company", "filed", NAMES, WEIGHT, WORDS_, WHOLE])


# ---------------------------------------------------------------- from signals to portfolios
def place(x, group):
    """Where each value stands among the others of its group: from -0.5 to 0.5. Groups with fewer than ten values are put together."""
    out = np.full(len(x), np.nan)
    ok = np.isfinite(x)
    size = Counter(group[ok])
    g = np.array([k if size[k] >= 10 else "" for k in group])
    for k in set(g[ok]):
        m = ok & (g == k)
        r = pd.Series(x[m]).rank().values
        out[m] = (r - 0.5) / m.sum() - 0.5
    return out


class Shelf:
    """For every month end: each company's newest signals, as places within its industry."""

    def __init__(self, V, px, dollars, industry, extra=None):
        """V: events. dollars: what changes hands of each stock on a day. extra: {name: (month end, company) -> value}, signals that do not come from reports."""
        self.M = M = Market(px)
        col = {c: i for i, c in enumerate(px.columns)}
        self.ids = list(px.columns)
        n, K = len(self.ids), len(M.H)
        O = np.array([d.toordinal() for d in px.index])
        group = np.array([industry.get(i) or "" for i in self.ids])
        V = V[V.company.isin(col)].sort_values("filed")
        who, filed = V.company.map(col).values, V.filed.values
        self.age, self.raw, self.use = (
            np.full((K, n), np.nan),
            {s: np.full((K, n), np.nan) for s in (NAMES, WEIGHT, WORDS_, WHOLE)},
            np.zeros((K, n), bool),
        )
        self.dollars = np.zeros((K, n))
        A = {s: V[s].values for s in self.raw}
        have = px.notna().values
        X = dollars.reindex(index=px.index, columns=px.columns).values
        for k in range(K):
            t = O[M.ends[k]]
            m = np.flatnonzero((filed < t) & (t <= filed + LIFE))
            self.age[k, who[m]] = t - filed[m]  # sorted by date, so the newest report wins
            for s in self.raw:
                self.raw[s][k, who[m]] = A[s][m]
            e = M.ends[k]
            w = slice(max(0, e - 62), e + 1)
            self.dollars[k] = np.nan_to_num(np.nanmedian(np.where(np.isfinite(X[w]), X[w], 0), 0))
            self.use[k] = M.live[M.buy[k]] & (have[w].mean(0) >= 0.95) & (self.dollars[k] >= LIQUID)
        self.use[:, col[MARKET]] = False
        self.tie = 1e-9 * np.random.default_rng(0).random(n)
        Z = {
            s: np.array(
                [place(np.where(self.use[k], self.raw[s][k], np.nan), group) for k in range(K)]
            )
            for s in self.raw
        }
        for s, v in (extra or {}).items():
            Z[s] = np.array([place(np.where(self.use[k], v[k], np.nan), group) for k in range(K)])
        three = np.array([Z[s] for s in (NAMES, WEIGHT, WORDS_)])
        cnt = np.isfinite(three).sum(0)
        self.H = np.minimum(M.H, CAP)
        with np.errstate(invalid="ignore", divide="ignore"):
            Z[ALL] = np.where(np.isfinite(Z[WORDS_]), np.nansum(three, 0) / np.sqrt(cnt), np.nan)
        self.Z = Z
        self.dates = M.dates

    def sides(self, s, k, only=None):
        """(companies to buy, companies to sell short) in a month, or None when there are too few."""
        z = self.Z[s][k]
        c = np.flatnonzero(np.isfinite(z) & (True if only is None else only[k]))
        if len(c) < (FEWEST if only is None else FEWEST // 2):
            return None
        c = c[np.argsort(z[c] + self.tie[c])]
        m = max(5, round(TOP * len(c)))
        return c[-m:], c[:m]

    def run(self, s, cost=COST, only=None):
        """A table with one line for each month: what the best fifth earned more than the worst fifth before and after costs, what the best fifth earned, what all earned, and how much was traded."""
        n = len(self.ids)
        w, rows = [np.zeros(n), np.zeros(n)], []
        for k, h in enumerate(self.H):
            p = self.sides(s, k, only)
            if p is None:
                w = [np.zeros(n), np.zeros(n)]
                continue
            new = [np.bincount(c, minlength=n) / len(c) for c in p]
            moved = [np.abs(a - b).sum() for a, b in zip(new, w)]
            r = [a @ h for a in new]
            every = np.isfinite(self.Z[s][k]) & (True if only is None else only[k])
            rows.append(
                (
                    self.dates[k],
                    r[0] - r[1],
                    r[0] - r[1] - cost * sum(moved),
                    r[0] - cost * moved[0],
                    h[every].mean(),
                    sum(moved),
                    int(every.sum()),
                )
            )
            w = [a * (1 + h) / (1 + x) for a, x in zip(new, r)]
        return pd.DataFrame(
            rows, columns=["date", "gross", "net", "best", "all", "moved", "companies"]
        ).set_index("date")


def stocks(links, px):
    """The oldest idea: how much the stocks of a company's customers rose in the last month, against the market. links: [(day filed, supplier, customer, big)]"""
    M, n = Market(px), px.shape[1]
    col = {c: i for i, c in enumerate(px.columns)}
    O = np.array([d.toordinal() for d in px.index])
    L = np.array(
        [(f, col[s], col[c]) for f, s, c, _ in links if s in col and c in col], np.int64
    ).reshape(-1, 3)
    out = np.full((len(M.H), n), np.nan)
    for k in range(len(M.H)):
        e = M.ends[k]
        A = L[(L[:, 0] < O[e]) & (O[e] <= L[:, 0] + LIFE)]
        pair = np.unique(A[:, 1] * n + A[:, 2])
        s, c = pair // n, pair % n
        r = M.P[e] / M.P[max(0, e - MONTH)] - 1
        r = np.where(M.live[e], r - r[col[MARKET]], np.nan)
        ok = np.isfinite(r[c])
        cnt = np.bincount(s[ok], minlength=n)
        out[k] = np.where(cnt > 0, np.bincount(s[ok], r[c[ok]], n) / np.maximum(cnt, 1), np.nan)
    return out


def push(T, F, px):
    """The customers' news as a signal: how much they lift the forecast of a supplier's sales, for each month end of the portfolios."""
    M = Market(px)
    O = np.array([d.toordinal() for d in px.index])
    col = {c: i for i, c in enumerate(px.columns)}
    out = np.full((len(M.H), px.shape[1]), np.nan)
    at = np.array([col.get(i, -1) for i in T.ids])
    x = F[sales.SPEND] - F[sales.PLAIN]
    for k in range(len(M.H)):
        j = np.searchsorted(T.m, O[M.ends[k]], side="right") - 1
        r = (
            np.flatnonzero((T.month == j) & np.isfinite(x) & (at[T.who] >= 0))
            if j >= 0 and O[M.ends[k]] - T.m[j] <= 35
            else []
        )
        if len(r):
            out[k, at[T.who[r]]] = x[r]
    return out


# ---------------------------------------------------------------- alpha
def known_factors(dates, five=None, mom=None):
    """The six known factors for each month of the portfolios, from Kenneth French's library: market, size, value, profitability, investment, momentum. None where the library does not reach."""
    import century

    century.FILES.update(
        five="F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
        mom="F-F_Momentum_Factor_daily_CSV.zip",
    )
    a, b = century.table(five or century.fetch("five")), century.table(mom or century.fetch("mom"))
    f = a.drop(columns="RF").join(b.iloc[:, :1].set_axis(["Mom"], axis=1), how="inner")
    out = []
    for x, y in zip(dates, dates[1:]):
        g = f.loc[(f.index > x) & (f.index <= y)]
        out.append(
            (1 + g).prod().values - 1
            if len(g) >= 15 and f.index[-1] >= y
            else np.full(f.shape[1], np.nan)
        )
    return pd.DataFrame(out, dates[:-1], f.columns)


def alpha(y, X=None, level=0.95, block=6, draws=4000, seed=0):
    """(what is earned in a year beyond the factors, and its range) from blocks of months. Without factors: the plain average."""
    from scipy.stats import norm, t

    y = np.asarray(y, float)
    A = np.ones((len(y), 1)) if X is None else np.column_stack([np.ones(len(y)), X])
    n = len(y)
    k = math.ceil(n / block)
    rng = np.random.default_rng(seed)
    i = (rng.integers(0, n, (draws, k, 1)) + np.arange(block)).reshape(draws, -1)[:, :n] % n
    m = np.linalg.lstsq(A, y, rcond=None)[0][0]
    G = np.einsum("dni,dnj->dij", A[i], A[i])
    b = np.einsum("dni,dn->di", A[i], y[i])
    x = np.linalg.solve(G + 1e-12 * np.eye(A.shape[1]), b[..., None])[:, 0, 0]
    q = (1 + level) / 2
    wide = math.sqrt(k / (k - 1)) * t.ppf(q, k - 1) / norm.ppf(q)
    lo, hi = np.quantile(x, [1 - q, q])
    return 12 * float(m), 12 * float(m + wide * (lo - m)), 12 * float(m + wide * (hi - m))


def judged(R, f, level=0.95):
    """The numbers of one signal. f: factors for each month."""
    X = f.reindex(R.index) if f is not None else None
    ok = X.notna().all(axis=1).values if X is not None else np.ones(len(R), bool)
    year = 12 * R.moved.mean()
    return dict(
        months=len(R),
        companies=R.companies.mean(),
        gross=alpha(R.gross),
        net=alpha(R.net, None, level),
        alpha=alpha(R.net[ok], X[ok].values, level) if X is not None and ok.sum() >= 36 else None,
        long=alpha(R.best - R["all"]),
        moved=year,
        even=12 * R.gross.mean() / year,
        sharpe=math.sqrt(12) * R.net.mean() / R.net.std(ddof=1),
    )


def says_something(V, data):
    """Do the changes say something about the business? How a company's sales growth changes in the ten months after the report: the best fifth of every signal against the worst fifth."""
    from assess import fifths, wider

    ids = sorted(set(V.company) & set(data))
    at = {i: n for n, i in enumerate(ids)}
    K = sales.Known(data, ids, "sales")
    y = np.full(len(V), np.nan)
    s = np.array([at.get(c, -1) for c in V.company])
    V = V.reset_index(drop=True)
    for f in np.unique(V.filed):
        m = np.flatnonzero((V.filed.values == f) & (s >= 0))
        if len(m):
            now, _ = K.look(f + 5)
            later, end = K.look(f + 305)
            g = later[s[m]] - now[s[m]]
            y[m] = np.where(end[s[m]] > f, g, np.nan)
    q = np.array([sales.quarter(f + 20) for f in V.filed])
    out = {}
    for name in V.columns[2:]:
        ok = np.isfinite(y) & np.isfinite(V[name].values)
        z, more = V[name].values[ok], y[ok].copy()
        for g in np.unique(q[ok]):
            more[q[ok] == g] -= more[q[ok] == g].mean()
        z = z + 1e-9 * np.random.default_rng(0).random(len(z))
        side = fifths(z, q[ok])
        out[name] = (
            (int(ok.sum()), wider(more, [side], (q[ok], s[ok])))
            if min((side == 1).sum(), (side == -1).sum()) >= 100
            else (int(ok.sum()), None)
        )
    return out


# ---------------------------------------------------------------- the report
def report(J, main, parts, facts, n_events, months, more):
    """J: every signal. main: the two main tests, with their wider ranges. more: lines about the waves."""
    from assess import say, years
    from hidden import KNOWN, SOON

    pc = lambda x: f"{x[0]:+.1%} ({x[1]:+.1%} to {x[2]:+.1%})" if x else "not known"
    pt = lambda x: f"{x[0]:+.1f} ({x[1]:+.1f} to {x[2]:+.1f})" if x else "too few"
    best = lambda r: r["alpha"] or r["net"]
    both = (
        " (without the known factors, which could not be loaded)"
        if not any(r and r["alpha"] for r in main.values())
        else ""
    )
    out = [
        "# Can anybody earn money with it?",
        "",
        f"| Question | Answer | A year, after costs and beyond the six known factors{both} |",
        "|---|---|---|",
    ]
    for s, what in (
        (
            SOON,
            "**1. The wave (my idea).** Do the companies that ride a boom of other industries earn more, while their stock does not move with it yet?",
        ),
        (ALL, "**2. The changes.** Do the changes from one report to the next earn anything?"),
    ):
        if s in main:
            r = main[s]
            out.append(
                f"| {what} | {say(best(r))} | {pc(best(r))}, a 97.5% range |"
                if r
                else f"| {what} | too few companies | |"
            )
    if J.get(KNOWN):
        out.append(
            f"| The wave, for stocks that already move with it | {say(best(J[KNOWN]))} | {pc(best(J[KNOWN]))} |"
        )
    n = max(r["months"] for r in J.values() if r)
    out += [
        "",
        f"{months[0].date()} to {months[-1].date()}, {n} months. In every test the best fifth is bought and the worst fifth is sold short, a day after the month end, within each industry. Every dollar traded costs {COST:.1%}. There are two main tests, so each one has to pass a stricter range (97.5%). All others are 95%.",
    ]
    for s, r in main.items():
        if r and not (best(r)[1] > 0 or best(r)[2] < 0):
            y = years(best(r), n / 12)
            out += [
                "",
                f"{s.strip('*')}: with an effect of this size it would take {'more than 200' if y > 200 else f'about {y:.0f}'} years to tell it from luck.",
            ]
    out += [
        "",
        "## Every signal",
        "",
        "| Signal | Companies | Best against worst fifth, before costs | After costs | Beyond the six factors, after costs | Only buying: best fifth against all | Traded in a year | Pays while a trade costs less than |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for k, r in J.items():
        if r:
            even = f"{r['even']:.2%}" if r["even"] > 0 else "never"
            out.append(
                f"| {k} | {r['companies']:,.0f} | {pc(r['gross'])} | {pc(r['net'])} | {pc(r['alpha'])} | {pc(r['long'])} | {r['moved']:.1f} times the money | {even} |"
            )
        else:
            out.append(f"| {k} | too few | | | | | | |")
    out += [
        "",
        "## The two main signals, in parts",
        "",
        "| | After costs | Beyond the six factors, after costs |",
        "|---|---|---|",
        *[
            (
                f"| {k} | {pc(r['net'])} | {pc(r['alpha'])} |"
                if r
                else f"| {k} | too few companies | |"
            )
            for k, r in parts.items()
        ],
        "",
        "## Do the sales follow?",
        "",
        "How the growth of a company's own sales changes in the ten months after its report: the best fifth of each signal against the worst fifth, in points.",
        "",
        "| Signal | Reports | Best against worst fifth |",
        "|---|---|---|",
        *[f"| {k} | {c:,} | {pt(x)} |" for k, (c, x) in facts.items()],
        "",
        "A signal that says something here but earns nothing above is already in the price.",
        "",
        *more,
        f"{n_events:,} reports that follow another one. The rules, the directions and the two main tests were fixed before any result was seen. All other rows are second looks: with so many of them, one can look good by luck. Companies that failed or were bought since 2018 have no prices here. This is a research result, not investment advice.",
        "",
    ]
    return "\n".join(out)


def run(V, px, dollars, industry, data, f=None, extra=None, some=None, more=None):
    """V: events. px, dollars: prices and traded dollars, one column for each company and SPY. f: the known factors for each month. extra: see Shelf. some: {row: (signal, companies that count in each month)}. more: makes further lines of the report from the list of stocks that can be traded in each month."""
    from hidden import SOON

    extra, some = extra or {}, some or {}
    L = Shelf(V, px, dollars, industry, extra)
    full = L.run(ALL)
    if len(full) < 24:
        raise SystemExit("There are too few months with enough companies.")
    R = {
        ALL: full,
        **{k: L.run(s, only=m) for k, (s, m) in some.items()},
        **{s: L.run(s) for s in (NAMES, WEIGHT, WORDS_, WHOLE, *extra)},
    }
    ok = lambda r, level=0.95: judged(r, f, level) if len(r) >= 24 else None
    first = [k for k in (SOON, ALL) if k in R]
    J = {k: ok(R[k]) for k in [*first, *(k for k in R if k not in first)]}
    main = {k: ok(R[k], 0.975) for k in first}
    parts = {}
    for s in first:
        sig, base = some.get(s, (s, None))
        base = np.ones(L.use.shape, bool) if base is None else base
        r, h = R[s], len(R[s]) // 2
        d = r.index
        short = s.strip("*")
        if len(r) >= 48:
            (
                parts[f"{short}: {d[0].date()} to {d[h - 1].date()}"],
                parts[f"{short}: {d[h].date()} to {d[-1].date()}"],
            ) = ok(r.iloc[:h]), ok(r.iloc[h:])
        D = np.where(np.isfinite(L.Z[sig]) & base, L.dollars, np.nan)
        mid = np.array([np.nanmedian(x) if np.isfinite(x).any() else np.nan for x in D])[:, None]
        (
            parts[f"{short}: the half that is traded less"],
            parts[f"{short}: the half that is traded more"],
        ) = ok(L.run(sig, only=D <= mid)), ok(L.run(sig, only=D > mid))
    facts = says_something(V, data)
    text = report(J, main, parts, facts, len(V), full.index, more(L.use) if more else [])
    Path("alpha.md").write_text(text, encoding="utf-8")
    print("\n" + text)
    return J, main, parts, facts, L


# ---------------------------------------------------------------- the whole thing
def market_data(symbols, start="2017-01-01", cache="data/market.pkl", days=4):
    """(closing prices adjusted for splits and dividends, dollars traded on a day), one column for each symbol, from Yahoo Finance. Symbols without an answer are asked for again a little later, because Yahoo slows down long downloads."""
    f = Path(cache)
    P, D = (
        pickle.loads(f.read_bytes())
        if f.exists() and time.time() - f.stat().st_mtime < days * 86400
        else (pd.DataFrame(), pd.DataFrame())
    )
    need = [s for s in dict.fromkeys([MARKET, *symbols]) if s not in P.columns]
    for turn, size in enumerate((100, 50, 25)):
        if not need:
            break
        import yfinance as yf

        print(
            f"Loading the prices of {len(need):,} companies"
            + (" that gave no answer before" if turn else ""),
            flush=True,
        )
        time.sleep(90 if turn else 0)
        for i in range(0, len(need), size):
            x = yf.download(need[i : i + size], start=start, auto_adjust=True, progress=False)
            c, v = (
                x[k] if isinstance(x[k], pd.DataFrame) else x[k].to_frame(need[i])
                for k in ("Close", "Volume")
            )
            good = [s for s in c.columns if c[s].notna().sum() > 60]
            c.index = v.index = pd.to_datetime(c.index).tz_localize(None)
            c, v = c[good].astype("float32"), (c[good] * v[good]).astype("float32")
            P, D = (P.join(c, how="outer"), D.join(v, how="outer")) if len(P) else (c, v)
        need = [s for s in need if s not in P.columns]
        f.parent.mkdir(exist_ok=True)
        f.write_bytes(pickle.dumps((P, D)))
    return P, D


def gather(sec, E, D, S):
    """The signals of every annual report that follows another one."""
    P = in_a_row(E["jobs"])
    print(
        f"Comparing the reports of {len(P):,} companies with those of the year before", flush=True
    )
    shares = {}
    for a in {r["accession"] for L in P.values() for pair in L for r in pair}:
        f = sec.cache / "shares" / f"{a}.gz"
        x = json.loads(gzip.decompress(f.read_bytes())) if f.exists() else None
        if (
            x is not None
        ):  # a report without any tags says nothing, one with tags but without large customers does
            shares[a] = x
    return events(P, wording(sec, P), customers(D, S, E["names"]), shares)


def main(sec, contact, since):
    import everyone, hidden

    E = everyone.everybody(sec, since)
    everyone.fetch(sec, contact, E)
    D = everyone.sentences(sec, E)
    S, _ = everyone.scores(D)
    V = gather(sec, E, D, S)
    names = E["names"]
    have = lambda a: (sec.cache / "text" / f"{a}.gz").exists()
    jobs = [
        (r, i)
        for r, i, _ in E["jobs"]
        if have(r["accession"]) and not re.fullmatch(r"CIK\d+", names.symbol[i][1])
    ]
    sym = {i: names.symbol[i][1] for i in sorted({i for _, i in jobs})}
    print(
        f"{len(V):,} reports follow another one. Known: "
        + ", ".join(f"{k.lower()} {V[k].notna().sum():,}" for k in (NAMES, WEIGHT, WORDS_)),
        flush=True,
    )
    P, X = market_data(sorted(set(sym.values())))
    sym = {i: s for i, s in sym.items() if s in P.columns and s != MARKET}
    px = pd.concat([P[[MARKET]], P[list(sym.values())].set_axis(list(sym), axis=1)], axis=1).astype(
        float
    )
    dollars = pd.concat(
        [X[[MARKET]], X[list(sym.values())].set_axis(list(sym), axis=1)], axis=1
    ).astype(float)
    px = whole_days(px)
    print(f"Prices of {len(sym):,} companies", flush=True)
    data = sales.fetch(sec, names, sorted(set(V.company)))
    jobs = [(r, i) for r, i in jobs if i in sym]
    print(f"Looking for what makes each company grow, in {len(jobs):,} reports", flush=True)
    W = hidden.Wave(
        hidden.Text(sec, [(r["accession"], i) for r, i in jobs]),
        [(day(r["filed"]), i, r["accession"]) for r, i in jobs],
        px,
        E["industry"],
    )
    links = sales.own_links(student.sells(D, S), None, set(names.cik))
    rose, close = hidden.named(links, px)
    soon, known = hidden.halves(W.close, W.score)
    n_soon, n_known = hidden.halves(close, rose)
    O = W.O[W.M.ends[: len(W.M.H)]]
    col = {i: k for k, i in enumerate(px.columns)}
    first = np.searchsorted(O, V.filed.values + 1)
    V[hidden.WAVE] = [
        W.score[k, col[i]] if i in col and k < len(O) else np.nan for k, i in zip(first, V.company)
    ]
    f = FOLDER / "forecasts.pkl"
    T, F = pickle.loads(f.read_bytes()) if f.exists() else (None, None)
    year = "Named customers rose for a year, all"
    extra = {
        hidden.WAVE: W.score,
        year: rose,
        STOCKS: stocks(links, px),
        **({PUSH: push(T, F, px)} if T is not None else {}),
    }
    try:
        factors = known_factors([px.index[i] for i in W.M.buy])
    except Exception as e:
        print(
            f"The known factors could not be loaded ({type(e).__name__}: {str(e)[:100]}), so the main tests run without them.",
            flush=True,
        )
        factors = None
    return run(
        V,
        px,
        dollars,
        E["industry"],
        data,
        factors,
        extra,
        {
            hidden.SOON: (hidden.WAVE, soon),
            hidden.KNOWN: (hidden.WAVE, known),
            hidden.NAMED_SOON: (year, n_soon),
            hidden.NAMED_KNOWN: (year, n_known),
        },
        lambda use: hidden.tables(W, lambda i: names.symbol.get(i, (i,))[0], use=use),
    )
