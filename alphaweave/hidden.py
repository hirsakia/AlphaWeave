"""Riding the wave sooner (my idea): when a company sells more, the companies that sell to it sell more too, a little later. So their stocks should follow with a lag.

Caterpillar shows when that is true. Its sales of power generation grew 29% in 2023 and 22% in 2024, helped by data centers, and its stock only kept pace with the S&P 500. In 2025 the market noticed, and the stock rose 60%. By December 2026 it fell on the day after one data center was paused.
So the lag is there while a link is hidden, and gone when everybody knows it. And Caterpillar's report names no data center company at all. It only says what makes its sales grow. So hidden links have to be found by content and not by name:

    1. Which words do the winners of the last year use more often than other companies? In 2023 that could be "data center" or "GPU".
    2. Who explains its own growing sales with these words, but belongs to another industry?
    3. Does its stock already move together with those winners? If not, the market may not have noticed the link.

Fixed after the Caterpillar case and before any other result. Main test: among the companies whose stock does not move with the wave yet, does the fifth that rides it most earn more than the fifth that rides it least, after costs and beyond the six known factors?
"""

import gzip, math, os, re
from collections import Counter, defaultdict

import numpy as np

import links as L
from alpha import STOP
from follow import MARKET
from invest import Market
from sales import LIFE

WAVE, SOON, KNOWN, NAMED_SOON, NAMED_KNOWN = (
    "The wave, all companies",
    "**The wave, stocks that do not move with it yet**",
    "The wave, stocks that already do",
    "Named customers rose for a year, stocks that do not move with them yet",
    "Named customers rose for a year, stocks that already do",
)
YEAR, RELATIVES, OFTEN = (
    252,
    30,
    5,
)  # trading days that make a wave | companies that a stock is compared with | companies that must use a word to explain growth before it counts
UP = re.compile(
    r"\b(increas\w*|grew|grow\w*|higher|strong\w*|record|driven by|rising|rose|robust|expan\w+)\b",
    re.I,
)
DOWN = re.compile(
    r"\b(decreas\w*|declin\w*|lower|weak\w*|reduc\w*|adverse\w*|could|may|might|loss\w*|impair\w*|offset\w*)\b",
    re.I,
)
WHAT = re.compile(
    r"\b(sales|revenues?|demands?|orders?|backlog|volumes?|shipments?|bookings)\b", re.I
)


# ---------------------------------------------------------------- what makes a company grow, and what it is about
def growth(paragraphs):
    """The sentences that say that sales, orders or demand grow, without those about falling numbers and risks."""
    return [
        s
        for p in paragraphs
        if " | " not in p
        for s in L.sentences(p)
        if 6 <= len(s.split()) <= 80 and WHAT.search(s) and UP.search(s) and not DOWN.search(s)
    ]


def stem(w):
    """One form for one thing and many: "centers" is "center", "countries" is "country"."""
    return (
        w[:-3] + "y"
        if len(w) > 5 and w.endswith("ies")
        else w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith(("ss", "us")) else w
    )


def words(text, show=None):
    """Single words, and pairs written as one word, so that "data centers", "data-center" and "datacenter" are the same."""
    c = Counter()
    for part in re.split(r"[.;:()|,]", text.lower().replace("-", " ")):
        w = [stem(x) for x in re.findall(r"[a-z]{2,}", part)]
        w = [x if x not in STOP and len(x) > 2 else None for x in w]
        c.update(x for x in w if x)
        for a, b in zip(w, w[1:]):
            if a and b:
                c[a + b] += 1
                if show is not None:
                    show.setdefault(a + b, f"{a} {b}")
    return c


_sec = _known = None


def _first(accession):
    f = _sec.cache / "text" / f"{accession}.gz"
    if not f.exists():
        return accession, [], Counter(), {}
    show = {}
    S = growth(gzip.decompress(f.read_bytes()).decode().split("\n"))[:80]
    return accession, S, words("\n".join(S), show), show


def _second(accession):
    f = _sec.cache / "text" / f"{accession}.gz"
    if not f.exists():
        return accession, [], [], 0
    c = words(
        "\n".join(p for p in gzip.decompress(f.read_bytes()).decode().split("\n") if " | " not in p)
    )
    r = [(_known[w], n) for w, n in c.items() if n >= 3 and w in _known]
    return accession, [a for a, _ in r], [b for _, b in r], sum(c.values())


class Text:
    """For every report: how often it uses each word when it explains growth, and in the whole text. Only words that several companies use to explain growth."""

    def __init__(self, sec, jobs):
        """jobs: [(accession, company)]"""
        import multiprocessing as mp
        from scipy.sparse import csr_matrix

        global _sec, _known
        _sec = sec
        A = sorted({a for a, _ in jobs})
        who = dict(jobs)
        self.row = {a: k for k, a in enumerate(A)}
        self.sentences, G, show, users = {}, {}, {}, defaultdict(set)
        helpers = min(16, os.cpu_count() or 1)
        with mp.get_context("fork").Pool(helpers) as pool:
            for a, S, c, s in pool.imap_unordered(_first, A, chunksize=16):
                self.sentences[a], G[a] = S, c
                for w in c:
                    users[w].add(who[a])
                    if w in s:
                        show.setdefault(w, s[w])
        n = len(set(who.values()))
        keep = sorted(w for w, u in users.items() if OFTEN <= len(u) <= 0.5 * n)
        _known = {w: k for k, w in enumerate(keep)}
        self.words = [show.get(w, w) for w in keep]
        with mp.get_context("fork").Pool(helpers) as pool:
            D = {a: (i, x, t) for a, i, x, t in pool.imap_unordered(_second, A, chunksize=16)}
        cells = lambda rows: csr_matrix(
            (
                np.concatenate([np.asarray(r[1], np.float32) for r in rows]) if rows else [],
                np.concatenate([np.asarray(r[0], np.int32) for r in rows]) if rows else [],
                np.cumsum([0] + [len(r[0]) for r in rows]),
            ),
            (len(rows), len(keep)),
        )
        self.G = cells(
            [
                (
                    [_known[w] for w in G[a] if w in _known],
                    [x for w, x in G[a].items() if w in _known],
                )
                for a in A
            ]
        )
        self.D = cells([D[a][:2] for a in A])
        self.size_g, self.size_d = np.array(
            [max(1, sum(G[a].values())) for a in A], float
        ), np.array([max(1, D[a][2]) for a in A], float)


def over(C, size, half):
    """How many times more often than all others a report uses a word, in logs. half: a word that stands so many times counts half. Every report has length one."""
    from scipy.sparse import csr_matrix

    C = C.tocsr()
    usual = (np.asarray(C.sum(0)).ravel() + 5) / size.sum()
    row = np.repeat(np.arange(C.shape[0]), np.diff(C.indptr))
    v = np.maximum(0, np.log(C.data / size[row] / usual[C.indices])) * C.data / (C.data + half)
    norm = np.sqrt(np.bincount(row, v * v, C.shape[0]))
    return csr_matrix((v / np.maximum(norm[row], 1e-12), C.indices, C.indptr), C.shape)


# ---------------------------------------------------------------- the wave
def ranks(x):
    """From -0.5 for the worst to 0.5 for the best. 0 where nothing is known."""
    out, ok = np.zeros(len(x)), np.isfinite(x)
    r = np.argsort(np.argsort(x[ok], kind="stable"), kind="stable")
    out[ok] = (r + 0.5) / max(ok.sum(), 1) - 0.5
    return out


def together(own, basket):
    """How closely each stock moved with its basket: the correlation of daily returns. One column for each stock. NaN when a stock was hardly traded."""
    ok = np.isfinite(own) & np.isfinite(basket)
    n = ok.sum(0)
    a, b = np.where(ok, own, 0), np.where(ok, basket, 0)
    n_ = np.maximum(n, 1)
    a, b = np.where(ok, a - a.sum(0) / n_, 0), np.where(ok, b - b.sum(0) / n_, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n >= 150, (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0)), np.nan)


class Wave:
    """For every month end and company: how much its growth rides on what is booming elsewhere, and how closely its stock already moves with those companies."""

    def __init__(self, text, filed, px, industry):
        """filed: [(day filed, company, accession)]"""
        self.text, self.px = text, px
        self.M = M = Market(px)
        self.ids = list(px.columns)
        col = {c: k for k, c in enumerate(self.ids)}
        self.m = col[MARKET]
        n = len(self.ids)
        O = np.array([d.toordinal() for d in px.index])
        R = np.full(px.shape, np.nan)
        P = px.values
        R[1:] = P[1:] / P[:-1] - 1
        R = np.clip(R, -0.5, 0.5)
        self.R = R - R[:, [self.m]]
        self.code = np.unique(
            [industry.get(i) or f"alone {i}" for i in self.ids], return_inverse=True
        )[1]
        F = sorted((f, col[i], text.row[a]) for f, i, a in filed if i in col and a in text.row)
        self.F = np.array(F, np.int64).reshape(-1, 3)
        K = len(M.H)
        self.score, self.close, self.k = np.full((K, n), np.nan), np.full((K, n), np.nan), {}
        self.O = O
        for k in range(K):
            r = self.month(k)
            if r is not None:
                who, x, c = r[:3]
                self.score[k, who], self.close[k, who] = x, c

    def now(self, k):
        """(companies, rows of their newest reports) that were known at a month end."""
        t = self.O[self.M.ends[k]]
        A = self.F[(self.F[:, 0] < t) & (t <= self.F[:, 0] + LIFE)]
        last = dict(zip(A[:, 1], A[:, 2]))
        who = np.array(sorted(last), int)
        return who, np.array([last[i] for i in who], int)

    def month(self, k, details=False):
        if details:  # the last month that was looked at closely is remembered
            if self.k.get("month") != k:
                self.k = dict(month=k, all=self._month(k, True))
            return self.k["all"]
        return self._month(k)

    def _month(self, k, details=False):
        e = self.M.ends[k]
        who, rows = self.now(k)
        if e < YEAR or len(who) < 50:
            return None
        T = self.text
        G, D = over(T.G[rows], T.size_g[rows], 1), over(T.D[rows], T.size_d[rows], 5)
        P = self.M.P
        rose = np.where(
            self.M.live[e, who] & np.isfinite(P[e - YEAR, who]),
            P[e, who] / P[e - YEAR, who] - 1,
            np.nan,
        )
        x = ranks(rose)
        S = (G @ D.T).toarray().astype(np.float32)
        S[self.code[who][:, None] == self.code[who][None]] = 0  # only companies of other industries
        has = np.asarray(G.getnnz(1)) > 0
        score = np.where(has, S @ x, np.nan)
        W = S * np.maximum(x, 0)[None]
        top = np.argpartition(-W, min(RELATIVES, W.shape[1] - 1), 1)[:, :RELATIVES]
        w = np.take_along_axis(W, top, 1)
        w /= np.maximum(w.sum(1, keepdims=True), 1e-12)
        r = np.nan_to_num(self.R[e - YEAR + 1 : e + 1][:, who])
        basket = np.einsum("dik,ik->di", r[:, top], w)
        close = together(self.R[e - YEAR + 1 : e + 1][:, who], basket)
        close = np.where(w.sum(1) > 0, close, np.nan)
        return (who, score, close, G, D, x, top, w) if details else (who, score, close)

    def booming(self, k, top=12):
        """The words that the winners of the last year use more often than the losers."""
        r = self.month(k, True)
        if r is None:
            return []
        b = np.asarray(r[4].T @ r[5]).ravel()
        use = np.asarray((r[4] > 0).sum(0)).ravel()
        b = np.where(use >= 8, b / np.sqrt(np.maximum(use, 1)), 0)
        return self.apart([self.text.words[i] for i in np.argsort(-b)[: 4 * top]], top)

    def why(self, i, k, top=6):
        """(its place among all companies from 0 to 100, how closely its stock moves with the wave, the words of the wave in its growth sentences, its hidden relatives) at a month end."""
        r = self.month(k, True)
        j = self.ids.index(i)
        if r is None or j not in r[0]:
            return None
        who, score, close, G, D, x, near, w = r
        a = int(np.flatnonzero(who == j)[0])
        other = self.code[who] != self.code[j]
        b = np.asarray(D[np.flatnonzero(other)].T @ x[other]).ravel()
        g = G[a].toarray().ravel() * b
        words_ = self.apart(
            [self.text.words[v] for v in np.argsort(-g)[: 4 * top] if g[v] > 0], top
        )
        ok = np.isfinite(score)
        return (
            100 * float((score[ok] < score[a]).mean()),
            float(close[a]),
            words_,
            [self.ids[who[c]] for c in near[a][np.argsort(-w[a])][:5]],
        )

    def evidence(self, i, k):
        """The sentence in which a company explains its growth with the words of the wave."""
        r = self.month(k, True)
        j = self.ids.index(i)
        who, rows = self.now(k)
        a = int(np.flatnonzero(who == j)[0])
        other = self.code[who] != self.code[j]
        b = np.maximum(np.asarray(r[4][np.flatnonzero(other)].T @ r[5][other]).ravel(), 0)
        g = r[3][a].toarray().ravel() * b
        at = {w.replace(" ", ""): v for w, v in zip(self.text.words, g) if v > 0}
        acc = next(x for x, n in self.text.row.items() if n == rows[a])
        S = self.text.sentences[acc]
        return max(S, key=lambda s: sum(at.get(w, 0) for w in words(s))) if S and at else ""

    @staticmethod
    def apart(names, top):
        """Without words that are a part of one that is already there."""
        out = []
        for w in names:
            if not any(set(w.split()) & set(v.split()) for v in out):
                out.append(w)
        return out[:top]


def tables(W, name, case="CAT", use=None):
    """The booming words of every year, the Caterpillar case, and the companies that look today like Caterpillar did in 2023. use: which stocks can be traded in each month."""
    d, K = W.M.dates, len(W.M.H)
    last = {}
    for k in range(K):
        if np.isfinite(W.score[k]).sum() >= 50:
            last[d[k].year] = k
    if not last:
        return []
    out = [
        "## The waves",
        "",
        "The words that the winners of the last twelve months use more often than the losers, at the end of each year.",
        "",
        "| Year | Booming |",
        "|---|---|",
        *[f"| {y} | {', '.join(W.booming(k))} |" for y, k in last.items()],
        "",
    ]
    if case in W.ids:
        rows = []
        for y, k in last.items():
            r = W.why(case, k)
            if r:
                rows.append(
                    f"| {y} | {r[0]:.0f} | {r[1]:.2f} | {', '.join(r[2])} | {', '.join(name(x) for x in r[3])} |"
                )
        out += [
            f"## {name(case)}, the case that it started with",
            "",
            "Place: 100 rides the wave more than all others. Closeness: how much its stock moves with the companies behind the wave (0 is not at all, 1 is the same).",
            "",
            "| Year | Place | Closeness | Wave words in its growth sentences | Closest winners in other industries |",
            "|---|---|---|---|---|",
            *rows,
            "",
        ]
    k = max(last.values())
    soon, _ = halves(W.close, W.score)
    ok = np.flatnonzero(soon[k] & (True if use is None else use[k]))
    best = ok[np.argsort(-W.score[k, ok])][:15]
    out += [
        "## Who looks today like Caterpillar in 2023?",
        "",
        f"The 15 companies that ride the wave most while their stock does not move with it yet, on {d[k].date()}. This is what the rule finds, not advice to buy anything.",
        "",
        "| Company | Closeness | Wave words | How it explains its growth |",
        "|---|---|---|---|",
    ]
    for j in best:
        r = W.why(W.ids[j], k)
        out.append(
            f"| {name(W.ids[j])} | {r[1]:.2f} | {', '.join(r[2][:4])} | {W.evidence(W.ids[j], k)[:220].replace('|', ' ')} |"
        )
    return out + [""]


def named(links, px):
    """The same with the customers that a company names: (how much their stocks rose in a year, how closely its own stock moves with them)."""
    M, n = Market(px), px.shape[1]
    col = {c: i for i, c in enumerate(px.columns)}
    m = col[MARKET]
    O = np.array([d.toordinal() for d in px.index])
    A = np.array(
        [(f, col[s], col[c]) for f, s, c, _ in links if s in col and c in col], np.int64
    ).reshape(-1, 3)
    R = np.full(px.shape, np.nan)
    P = px.values
    R[1:] = P[1:] / P[:-1] - 1
    R = np.clip(R, -0.5, 0.5)
    R = R - R[:, [m]]
    K = len(M.H)
    rose, close = np.full((K, n), np.nan), np.full((K, n), np.nan)
    for k in range(K):
        e = M.ends[k]
        B = A[(A[:, 0] < O[e]) & (O[e] <= A[:, 0] + LIFE)]
        pair = np.unique(B[:, 1] * n + B[:, 2])
        s, c = pair // n, pair % n
        if e < YEAR or not len(s):
            continue
        r = np.where(M.live[e] & np.isfinite(M.P[e - YEAR]), M.P[e] / M.P[e - YEAR] - 1, np.nan)
        r = np.minimum(r - r[m], 3)
        ok = np.isfinite(r[c])
        s, c = s[ok], c[ok]
        cnt = np.bincount(s, minlength=n)
        rose[k] = np.where(cnt > 0, np.bincount(s, r[c], n) / np.maximum(cnt, 1), np.nan)
        one = np.unique(s)
        basket = (
            np.column_stack(
                [
                    np.nanmean(
                        np.where(
                            np.isfinite(R[e - YEAR + 1 : e + 1][:, c[s == i]]),
                            R[e - YEAR + 1 : e + 1][:, c[s == i]],
                            0,
                        ),
                        1,
                    )
                    for i in one
                ]
            )
            if len(one)
            else np.zeros((YEAR, 0))
        )
        close[k, one] = together(R[e - YEAR + 1 : e + 1][:, one], basket)
    return rose, close


def halves(close, value):
    """(stocks that move less than the middle one with the companies that should pull them, stocks that move more), for every month."""
    c = np.where(np.isfinite(value), close, np.nan)
    mid = np.array([np.nanmedian(x) if np.isfinite(x).any() else np.nan for x in c])[:, None]
    return c < mid, c >= mid
