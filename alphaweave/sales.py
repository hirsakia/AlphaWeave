"""Do a supplier's sales follow its customers? And how fast will each supplier grow next quarter?

Every forecast is made at a month end, from what had been filed with the SEC by that day, for the next quarter that the supplier has not reported yet.
Growth always means: this quarter against the same quarter a year earlier, as first reported.

The forecasts, each one with everything the one before it has:
    1. PLAIN      the supplier's own growth, its industry's growth and everybody's growth, including companies that have already reported the quarter
    2. SELL       what its customers sell
    3. SPEND      what its customers sell and spend (cost of what they sold, and investments). This is the main one
    RANDOM        like 3, but every customer is swapped for a random company of the customer's industry
Fixed before any result was seen: main test = SPEND against PLAIN over all suppliers; second look = only suppliers with a big customer.
"""

import math, re
from collections import defaultdict
from datetime import date

import numpy as np

PLAIN, SELL, SPEND, RANDOM = (
    "Its own past, its industry and the economy",
    "The same, and what its customers sell",
    "The same, and what its customers sell and spend",
    "Random companies in place of the customers",
)
NET, ALONE, SWAPPED = (
    "Graph neural network on top, two steps along the links",
    "The same network without the links",
    "The same network with random companies in place of the neighbours",
)  # see gnn.py
TOTAL = (
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "SalesRevenueNet",
    "SalesRevenueGoodsNet",
    "SalesRevenueServicesNet",
    "RevenuesNetOfInterestExpense",
    "RegulatedAndUnregulatedOperatingRevenue",
    "ElectricUtilityRevenue",
    "HealthCareOrganizationRevenue",
    "RealEstateRevenueNet",
    "OilAndGasRevenue",
)
GOODS = (
    "CostOfRevenue",
    "CostOfGoodsAndServicesSold",
    "CostOfGoodsSold",
    "CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization",
)
INVEST = (
    "PaymentsToAcquirePropertyPlantAndEquipment",
    "PaymentsToAcquireProductiveAssets",
    "PaymentsToAcquireOtherProductiveAssets",
)
LOW, HIGH, SMALLEST = (
    -0.5,
    1.0,
    5e6,
)  # growth beyond these limits is mostly a merger | a quarter with less sales than this says little
FRESH, LIFE, FIRST = (
    200,
    400,
    400,
)  # days until a quarter is old news | days that a report's list of customers counts | outcomes needed before the first forecast


# ---------------------------------------------------------------- the companies' numbers
def day(s):
    return date.fromisoformat(s[:10]).toordinal()


def find(filing, start, end, near=10):
    for (s, e), v in filing.items():
        if abs(s - start) <= near and abs(e - end) <= near:
            return v


def one_concept(rows):
    """{filing: (quarter end, day filed, amount, amount a year earlier)}. Both amounts come from the same filing, so a merger or a new way of counting does not look like growth."""
    F, filed, out = defaultdict(dict), {}, {}
    for r in rows:
        if r.get("start") and r.get("form", "").startswith(("10-K", "10-Q")):
            F[r["accn"]][day(r["start"]), day(r["end"])] = float(r["val"])
            filed[r["accn"]] = day(r["filed"])
    order = sorted(F, key=lambda a: filed[a])
    for i, a in enumerate(order):
        D = F[a]
        E = max(e for _, e in D)
        for s in sorted((s for s, e in D if e == E), reverse=True):  # the shortest stretch first
            now, old = D[s, E], find(D, s - 365, E - 365)
            if old is None or not 75 <= E - s <= 380:
                continue
            if E - s > 125:  # only the year so far is given: take off what the report before said
                for b in reversed(order[:i]):
                    part = next(
                        ((x, y) for x, y in F[b] if abs(x - s) <= 10 and 75 <= E - y <= 125), None
                    )
                    before = part and find(F[b], part[0] - 365, part[1] - 365)
                    if before is not None:
                        now, old = now - F[b][part], old - before
                        break
                else:
                    continue
            out[a] = (E, filed[a], now, old)
            break
    return out


def quarterly(facts, concepts):
    """[(quarter end, day filed, amount, amount a year earlier)], oldest first, one for each quarter, from the filing that reported it first. Where several concepts are filed, the largest is the total."""
    G, best = (facts.get("facts") or {}).get("us-gaap") or {}, {}
    for c in concepts:
        for a, q in one_concept(((G.get(c) or {}).get("units") or {}).get("USD") or []).items():
            if a not in best or q[2] > best[a][2]:
                best[a] = q
    first = {}
    for q in sorted(best.values(), key=lambda q: q[1]):
        first.setdefault(q[0], q)
    return [first[e] for e in sorted(first)]


def reduce(facts):
    """What is kept of one company's file: its sales, and what it spends (cost of what it sold, and investments)."""
    sales, goods, invest = (quarterly(facts, c) for c in (TOTAL, GOODS, INVEST))
    more = {q[0]: q for q in invest}
    spend = [
        (e, max(f, more[e][1]), a + more[e][2], b + more[e][3]) if e in more else (e, f, a, b)
        for e, f, a, b in goods
    ]
    return dict(sales=sales, spend=spend)


def fetch(sec, names, ids, folder="data/facts", days=20):
    """{company: reduced file} from the SEC's free database of reported numbers. Remembered on disk, because the full files are large."""
    import gzip, json, time
    from pathlib import Path
    from sec import parallel, store

    Path(folder).mkdir(parents=True, exist_ok=True)

    def one(i):
        f = Path(folder) / f"{names.cik[i]}.json.gz"
        if not f.exists() or time.time() - f.stat().st_mtime > days * 86400:
            r = sec.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{names.cik[i]:010d}.json")
            store(f, json.dumps(reduce(r.json()) if r is not None else dict(sales=[], spend=[])))
        return json.loads(gzip.decompress(f.read_bytes()))

    ids, out = [i for i in ids if i in names.cik], {}
    for k in range(0, len(ids), 200):
        out.update((i, r) for i, r in parallel(one, ids[k : k + 200], workers=4) if r)
        print(f"  {min(k + 200, len(ids)):,} of {len(ids):,}", flush=True)
    return out


class Known:
    """What was known about every company's growth on any day."""

    def __init__(self, data, ids, what):
        Q = [
            [
                (e, f, min(max(a / b - 1, LOW), HIGH))
                for e, f, a, b in (data.get(i) or {}).get(what, [])
                if b >= SMALLEST and a > 0
            ]
            for i in ids
        ]
        n, k = len(ids), max([len(q) for q in Q] + [1])
        self.end, self.filed, self.g = (
            np.full((n, k), 10**8),
            np.full((n, k), 10**8),
            np.full((n, k), np.nan),
        )
        for i, q in enumerate(Q):
            for j, (e, f, g) in enumerate(q):
                self.end[i, j], self.filed[i, j], self.g[i, j] = e, f, g
        self.row = np.arange(n)

    def newest(self, today, until=10**7):
        """The place of the newest quarter that had been filed by today and ended by a given day. -1 where there is none."""
        ok = (self.filed <= today) & (self.end <= until)
        return np.where(ok.any(1), ok.shape[1] - 1 - ok[:, ::-1].argmax(1), -1)

    def look(self, today):
        """(growth in the newest quarter, its end). NaN for companies that have not filed for a while."""
        k = self.newest(today)
        e = np.where(k >= 0, self.end[self.row, k], 0)
        return np.where(e >= today - FRESH, self.g[self.row, k], np.nan), e

    def news(self, today, end, now, e):
        """How growth has changed since the quarter that ended on a given day. NaN for companies that have not reported a later one."""
        k = self.newest(today, end + 15)
        old = np.where(k >= 0, self.g[self.row, k], np.nan)
        return np.where(e > end + 15, now - old, np.nan)


# ---------------------------------------------------------------- the links
DEAL = re.compile(
    r"royalt|milestone|\bloans?\b|credit (?:agreement|facility)|\blenders?\b|indemnif|tax (?:equity|sharing)|asset purchase|purchase price|spectrum|\bacquired\b|acquisition of|divest|separation|transition services|private placement|warrants?\b|\bnotes? payable|promissory",
    re.I,
)
TRADE = re.compile(
    r"customers?\b|\bsuppl(?:y|ies|ied|ier|iers)\b|net sales|\brevenues?\b|sales to|purchase[sd]? (?:from|our)|products?\b|services?\b|distribut",
    re.I,
)
BIG = re.compile(
    r"\b(?:largest|major|significant|principal|key|top)\s+(?:\w+\s+){0,2}customers?\b|\bcustomers? (?:that|who|which)? ?(?:individually )?(?:represent|account)|\b10 ?%|\bten percent|accounted for|concentration",
    re.I,
)


def own_links(edges, tags, known, keep=0.5, how="model"):
    """[(day filed, supplier, customer, big)]: customers that a listed supplier names in its own annual report, without loans, royalties and sold businesses.
    big: the customer makes up 10% of sales or more, is tagged as a major customer, or is called one.
    """
    tagged = {(a, c) for a, L in (tags or {}).items() for kind, c, _ in L if kind == "customer"}
    out = {}
    for e in edges:
        if (
            e["how"] == how
            and e["p"] >= keep
            and e["filer"] == e["supplier"] != e["customer"]
            and e["supplier"] in known
            and e["customer"] in known
            and (not DEAL.search(e["sentence"]) or TRADE.search(e["sentence"]))
        ):
            k = (e["accession"], e["supplier"], e["customer"])
            big = (
                (e["share"] or 0) >= 10
                or (e["accession"], e["customer"]) in tagged
                or bool(BIG.search(f"{e.get('before') or ''} {e['sentence']}"))
            )
            out[k] = (
                day(e["filed"]),
                e["supplier"],
                e["customer"],
                big or (k in out and out[k][3]),
            )
    return list(out.values())


# ---------------------------------------------------------------- one row for each supplier and month end
class Table:
    """All forecasts to make. x[version]: what is known about each. y: how growth changed, known from the day `told` on. last: the last forecast before the supplier reported."""

    def __init__(self, data, links, ids, industry, month_ends, draws=20, seed=0, rows=None):
        """rows: other links that decide which suppliers are in the table. What is known about the customers always comes from links. To compare maps on the same forecasts."""
        self.ids, at = ids, {c: i for i, c in enumerate(ids)}
        S, Z = Known(data, ids, "sales"), Known(data, ids, "spend")
        n = len(ids)
        code = np.unique([industry.get(i) or f"alone {i}" for i in ids], return_inverse=True)[1]
        self.m = month_ends = np.asarray(month_ends)
        table = lambda links: np.array(
            [(f, at[s], at[c], b) for f, s, c, b in links if s in at and c in at], dtype=np.int64
        ).reshape(-1, 4)
        L, R = table(links), None if rows is None else table(rows)
        rng = np.random.default_rng(seed)
        X, fake, info = {PLAIN: [], SELL: [], SPEND: []}, [[] for _ in range(draws)], []
        self.L = L
        for j, t in enumerate(month_ends):
            s_, c_, big = self.pairs(t)
            here = np.unique(s_ if R is None else R[(R[:, 0] < t) & (t <= R[:, 0] + LIFE), 1])
            if not len(here):
                continue
            now, e = S.look(t)
            k = S.newest(t)
            spend, e2 = Z.look(t)
            suppliers = np.array(
                [
                    s
                    for s in here
                    if np.isfinite(now[s])
                    and k[s] >= 3
                    and 255 <= e[s] - S.end[s, k[s] - 3] <= 295
                    and 75 <= e[s] - S.end[s, k[s] - 1] <= 125
                ],
                int,
            )
            if not len(suppliers):
                continue
            all_, all2 = np.nanmedian(now), np.nanmedian(spend) if np.isfinite(spend).any() else 0.0
            there = np.flatnonzero(np.isfinite(now))
            order = there[np.argsort(code[there], kind="stable")]
            first, size = (
                np.searchsorted(code[order], code),
                np.bincount(code[there], minlength=code.max() + 1)[code],
            )
            for end in np.unique(e[suppliers]):
                who = suppliers[e[suppliers] == end]
                new, new2 = S.news(t, end, now, e), Z.news(t, end, spend, e2)
                mean_new, mean_new2 = (
                    float(np.nanmean(v)) if np.isfinite(v).sum() >= 10 else 0.0 for v in (new, new2)
                )
                m = np.isin(s_, who)
                a, c, b = np.searchsorted(who, s_[m]), c_[m], big[m]
                base = np.array(
                    [self.plain(S, s, k[s], now, new, code, all_, mean_new) for s in who]
                )
                feats = lambda c: (
                    self.group(now - all_, new - mean_new, a, c, b, len(who)),
                    self.group(spend - all2, new2 - mean_new2, a, c, b, len(who)),
                )
                f1, f2 = feats(c)
                X[PLAIN].append(base)
                X[SELL].append(np.hstack([base, f1]))
                X[SPEND].append(np.hstack([base, f1, f2]))
                for d in range(
                    draws
                ):  # a random company of the customer's own industry. A customer without numbers stays without numbers
                    r = np.where(
                        np.isfinite(now[c]),
                        order[
                            np.minimum(
                                first[c] + (rng.random(len(c)) * size[c]).astype(int),
                                len(order) - 1,
                            )
                        ],
                        c,
                    )
                    f1, f2 = feats(r)
                    fake[d].append(np.hstack([base, f1, f2]))
                for q, s in enumerate(who):
                    nxt = k[s] + 1
                    done = nxt < S.end.shape[1] and 75 <= S.end[s, nxt] - end <= 125
                    told = int(S.filed[s, nxt]) if done else 10**8
                    info.append(
                        (
                            j,
                            s,
                            end,
                            now[s],
                            S.g[s, nxt] - now[s] if done else np.nan,
                            told,
                            done and (j + 1 >= len(month_ends) or told <= month_ends[j + 1]),
                            bool(big[(s_ == s)].any()),
                        )
                    )
        self.x = {v: np.vstack(r) if r else np.zeros((0, 1)) for v, r in X.items()}
        self.fake = [np.vstack(r) for r in fake] if info else []
        (
            self.month,
            self.who,
            self.end,
            self.last_growth,
            self.y,
            self.told,
            self.last,
            self.has_big,
        ) = (
            (np.array(v) for v in zip(*info)) if info else [np.zeros(0)] * 8
        )
        self.sales, self.spend = S, Z

    def pairs(self, t):
        """(suppliers, customers, big) of the links that count on a day: from reports filed before it, and not older than 400 days."""
        A, n = self.L[(self.L[:, 0] < t) & (t <= self.L[:, 0] + LIFE)], len(self.ids)
        code = A[:, 1] * n + A[:, 2]
        pair = np.unique(code)
        big = np.zeros(len(pair), bool)
        np.logical_or.at(big, np.searchsorted(pair, code), A[:, 3] > 0)
        return pair // n, pair % n, big

    def links(self, t):
        return [(self.ids[s], self.ids[c], bool(b)) for s, c, b in zip(*self.pairs(t))]

    @staticmethod
    def plain(S, s, k, now, new, code, all_, mean_new):
        """The supplier's own past, and how its industry and everybody else are doing."""
        peers = np.flatnonzero(code == code[s])
        peers = peers[peers != s]
        a, b = now[peers], new[peers]
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        return [
            1,
            now[s],
            now[s] - S.g[s, k - 1],
            S.g[s, k - 3],
            np.median(a) if len(a) >= 3 else all_,
            b.mean() if len(b) >= 3 else mean_new,
            all_,
            mean_new,
        ]

    @staticmethod
    def group(level, news, a, c, big, n):
        """For big and for other customers: average growth and average change against everybody else, and whether there are any."""
        out = []
        for m in (big, ~big):
            for v in (level, news):
                x = v[c[m]]
                ok = np.isfinite(x)
                cnt = np.bincount(a[m][ok], minlength=n)
                out.append(np.bincount(a[m][ok], weights=x[ok], minlength=n) / np.maximum(cnt, 1))
            out.append((np.bincount(a[m][np.isfinite(level[c[m]])], minlength=n) > 0).astype(float))
        return np.column_stack(out)


# ---------------------------------------------------------------- learning and forecasting
def fit(X, y, ridge=5.0, rounds=15):
    """Straight-line model that is not thrown off by a few wild quarters (Huber's loss). Returns one weight for each column."""
    mean, sd = X.mean(0), X.std(0)
    mean[0], sd[0] = 0, 1
    sd[sd < 1e-9] = 1e9
    Z = (X - mean) / sd
    w = np.ones(len(y))
    P = ridge * np.eye(X.shape[1])
    P[0, 0] = 0
    for _ in range(rounds):
        b = np.linalg.solve(Z.T @ (Z * w[:, None]) + P, Z.T @ (y * w))
        r = np.abs(y - Z @ b)
        w = np.minimum(1, 1.345 * max(1.4826 * np.median(r), 1e-9) / np.maximum(r, 1e-12))
    c = b / sd
    c[0] = b[0] - (b[1:] / sd[1:]) @ mean[1:]
    return c


def walk(T, X, first=FIRST, every=1, window=None):
    """The forecast of how growth changes, for every row, each from a model that has only seen outcomes filed by that day. NaN until enough outcomes are known.
    The model learns anew every month from all the past. every: only every so many months. window: only from outcomes of the last so many days.
    """
    out = np.full(len(T.y), np.nan)
    use = T.last.astype(bool)
    model = learned = None
    for j in np.unique(T.month):
        seen = use & (T.told <= T.m[j])
        rows = T.month == j
        if seen.sum() >= first and (model is None or j - learned >= every):
            seen &= T.told > T.m[j] - (window or 10**8)
            model, learned = fit(X[seen], T.y[seen]), j
        if model is not None:
            out[rows] = X[rows] @ model
    return out


def forecasts(T):
    F = {v: walk(T, x) for v, x in T.x.items()}
    F[RANDOM] = [walk(T, x) for x in T.fake]
    return F


# ---------------------------------------------------------------- how good are they?
def quarter(o):
    d = date.fromordinal(int(o) - 20)
    return f"{d.year} Q{(d.month - 1) // 3 + 1}"  # a quarter that ends in early January belongs to the old year


def sure(d, groups, draws=4000, seed=0):
    """(average, 95% range) of a difference. Quarters are drawn anew, and suppliers are drawn anew; the wider range counts. Widened for a small number of groups."""
    from scipy.stats import t

    best, m = None, d.mean()
    rng = np.random.default_rng(seed)
    for g in groups:
        c = np.unique(g, return_inverse=True)[1]
        k = c.max() + 1
        tot, cnt = np.bincount(c, weights=d), np.bincount(c)
        i = rng.integers(0, k, (draws, k))
        x = tot[i].sum(1) / cnt[i].sum(1)
        lo, hi = m + math.sqrt(k / (k - 1)) * t.ppf(0.975, k - 1) / 1.96 * (
            np.quantile(x, [0.025, 0.975]) - m
        )
        if best is None or hi - lo > best[1] - best[0]:
            best = (lo, hi)
    return float(m), float(best[0]), float(best[1])


def apart(more, push, q, draws=2000, seed=0):
    """How far apart the fifth that is pushed up most and the fifth that is pushed down most end up, in points, with a 95% range (quarters drawn anew)."""
    rng = np.random.default_rng(seed)
    D = []
    for g in np.unique(q):
        i = np.flatnonzero(q == g)
        if len(i) >= 25:
            i = i[np.argsort(push[i], kind="stable")]
            k = len(i) // 5
            D.append((more[i[-k:]].mean() - more[i[:k]].mean(), k))
    if len(D) < 3:
        return None
    d, k = np.array(D).T
    i = rng.integers(0, len(d), (draws, len(d)))
    x = (d[i] * k[i]).sum(1) / k[i].sum(1)
    return (
        100 * float((d * k).sum() / k.sum()),
        *(100 * float(v) for v in np.quantile(x, [0.025, 0.975])),
    )


def judge(T, F):
    """Every forecast against what the suppliers then reported. One forecast for each supplier and quarter: the last one before the report."""
    ok = T.last.astype(bool) & np.isfinite(F[SPEND])
    y = T.y[ok]
    q, s = np.array([quarter(e + 91) for e in T.end[ok]]), T.who[ok]
    big = T.has_big[ok].astype(bool)
    miss = {v: np.abs(y - F[v][ok]) for v in (PLAIN, SELL, SPEND)}
    miss[RANDOM] = np.mean([np.abs(y - f[ok]) for f in F[RANDOM]], axis=0)
    right = {v: (np.sign(y) == np.sign(F[v][ok])).mean() for v in (PLAIN, SELL, SPEND)}
    right[RANDOM] = np.mean([(np.sign(y) == np.sign(f[ok])).mean() for f in F[RANDOM]])
    push = (F[SPEND] - F[PLAIN])[ok]
    more = y - F[PLAIN][ok]
    fifth = np.full(len(y), -1)
    for g in np.unique(
        q
    ):  # five equal groups in every quarter, by how much the customers push the forecast
        i = np.flatnonzero(q == g)
        if len(i) >= 25:
            fifth[i[np.argsort(push[i], kind="stable")]] = np.arange(len(i)) * 5 // len(i)
    out = dict(
        n=int(ok.sum()),
        draws=len(F[RANDOM]),
        suppliers=len(np.unique(s)),
        quarters=len(np.unique(q)),
        start=min(q),
        end=max(q),
        rows={
            v: (float(m.mean()), float(np.quantile(m, 0.9)), float(right[v]))
            for v, m in miss.items()
        },
    )
    out["gain"] = sure(miss[SPEND] - miss[PLAIN], (q, s))
    out["sell"] = sure(miss[SELL] - miss[PLAIN], (q, s))
    out["random"] = sure(miss[SPEND] - miss[RANDOM], (q, s))
    for name, m in (("big", big), ("other", ~big)):
        out[name] = (
            (
                int(m.sum()),
                float(miss[PLAIN][m].mean()),
                float(miss[SPEND][m].mean()),
                sure((miss[SPEND] - miss[PLAIN])[m], (q[m], s[m])),
            )
            if m.sum() >= 100
            else None
        )
    out["fifths"] = (
        [
            (
                float(100 * push[fifth == k].mean()),
                *(100 * v for v in sure(more[fifth == k], (q[fifth == k],))),
            )
            for k in range(5)
        ]
        if (fifth >= 0).any()
        else []
    )
    out["apart"] = apart(more, push, q)
    fake = [apart(more, (f - F[PLAIN])[ok], q, draws=1) for f in F[RANDOM]]
    out["apart_random"] = (
        float(np.mean([x[0] for x in fake])) if fake and fake[0] else None
    )  # added after the first results: do random customers sort them as well?
    return out


def follow(T, seed=0, draws=300):
    """How many points faster a supplier grows when its big customers speed up by 10 points more than everybody else (their sales and their spending together), with a 95% range."""
    use = T.last.astype(bool)
    X, y, q = T.x[SPEND][use], T.y[use], T.end[use]
    i = [T.x[PLAIN].shape[1] + 1, T.x[SELL].shape[1] + 1]
    rng = np.random.default_rng(seed)
    c = np.unique([quarter(e) for e in q], return_inverse=True)[1]
    rows = [np.flatnonzero(c == k) for k in range(c.max() + 1)]
    B = [
        10 * fit(X[r], y[r])[i].sum()
        for r in (
            np.concatenate([rows[k] for k in rng.integers(0, len(rows), len(rows))])
            for _ in range(draws)
        )
    ]
    return float(10 * fit(X, y)[i].sum()), *map(float, np.quantile(B, [0.025, 0.975]))
