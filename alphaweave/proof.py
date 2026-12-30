"""Two questions that the chain left open.

1. Does the AI matter? The same forecasts of the same suppliers, but the links come from different places: the companies' own tags and a keyword search (no AI), the LLM's first version, and the LLM with its second check.
   If a better map gives a better signal, the reading is worth its cost. And do the links that the second check brought back say something, while those that it threw out do not?
2. Does the market already know? About 6,000 days on which a supplier reported its quarter: did its stock move in the direction its customers had pointed at?
   A control that must work: the stock has to move with what the sales really did.

Fixed before any result was seen. Main test of 1: how far apart the outer fifths end up, our map against the companies' own tags and against the keyword search, over all the same forecasts.
Main test of 2: the stock against the S&P 500 from the day before the report to the day after it, for the fifth that the customers push up most against the fifth that they push down most.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

import sales, verify
from assess import fifths, say, wider
from follow import MARKET
from invest import Market, whole_days
from sales import day

TAGS, WORDS, FIRST, SECOND, OURS, BACK, OUT = (
    "The companies' own tags (no AI)",
    "Keyword search (no AI)",
    "The LLM, first version",
    "The LLM with its second check",
    "**Ours: second check and tags**",
    "Links that the second check brought back",
    "Links that the second check threw out",
)
CLIP = 0.25  # a larger move on one report counts as this much


# ---------------------------------------------------------------- 1. the maps
_names = _sec = None  # shared with the helpers of the keyword search


def _search(job):
    import links as L

    filing, i, name = job
    out = []
    for p in L.passages(_sec.text(filing), name, _names):
        for x in L.by_rule(p, i, _names):
            if x["role"] == "customer":
                out.append(
                    dict(
                        how="rule",
                        p=1.0,
                        filer=i,
                        supplier=i,
                        supplier_name=name,
                        customer=x["id"],
                        customer_name=x["name"],
                        share=None,
                        accession=filing["accession"],
                        filed=filing["filed"],
                        before=p["before"],
                        sentence=p["sentence"],
                    )
                )
    return out


def listing(edges, names, sec, since="2018-01-01"):
    """[(report, company, its name)] of every annual report of every company that wrote one in the map. All of them are on disk afterwards, so that helpers can read them without asking the SEC."""
    from sec import parallel

    filers = sorted({e["filer"] for e in edges if e["filer"] in names.cik})
    jobs = [
        (r, i, names.symbol.get(i, (i,))[0])
        for i, rs in parallel(lambda i: sec.annual_reports(names.cik[i], 12, since), filers)
        for r in rs or []
    ]
    have = lambda r: (sec.cache / "text" / f"{r['accession']}.gz").exists()
    parallel(lambda j: sec.text(j[0]) and None, [j for j in jobs if not have(j[0])])
    return [j for j in jobs if have(j[0])]


def keyword_links(edges, names, sec, since="2018-01-01"):
    """The reports of the map's companies, searched for the names of listed companies in sentences about customers."""
    import multiprocessing as mp

    global _names, _sec
    _names, _sec = names, sec
    jobs = listing(edges, names, sec, since)
    print(f"Searching {len(jobs):,} annual reports for company names, without any AI", flush=True)
    with mp.get_context("fork").Pool(min(16, os.cpu_count() or 1)) as pool:
        return verify.Ids(names).tidy(
            [e for part in pool.imap_unordered(_search, jobs, chunksize=8) for e in part]
        )


def maps(first, checked, tags, names, words):
    """{name: links}. first: the links as the LLM found them. words: the links of the keyword search."""
    known = set(names.cik)
    own = lambda E, t=None, **k: sales.own_links(E, t, known, **k)
    second = verify.apply(first, checked, None, names)
    filing = {e["accession"]: e for e in first}
    tagged = [
        (day(filing[a]["filed"]), filing[a]["filer"], c, True)
        for a, L in (tags or {}).items()
        if a in filing
        for kind, c, _ in L
        if kind == "customer"
        and c != filing[a]["filer"]
        and c in known
        and filing[a]["filer"] in known
    ]
    M = {
        TAGS: tagged,
        WORDS: own(words, how="rule"),
        FIRST: own(first),
        SECOND: own(second),
        OURS: own(verify.apply(first, checked, tags, names), tags),
    }
    a, b = ({l[:3] for l in M[k]} for k in (FIRST, SECOND))
    M[BACK], M[OUT] = [l for l in M[SECOND] if l[:3] not in a], [
        l for l in M[FIRST] if l[:3] not in b
    ]
    return M


def compare(M, data, ids, industry, days, main=OURS):
    """One row for each map. Every map forecasts the same quarters of the same suppliers: all that any of the maps knows."""
    everyone = [l for k, L in M.items() for l in L]
    T = sales.Table(data, everyone, ids, industry, days, 0)
    plain = sales.walk(T, T.x[sales.PLAIN])
    ok = T.last.astype(bool) & np.isfinite(plain)
    y, q, s = T.y[ok], np.array([sales.quarter(e + 91) for e in T.end[ok]]), T.who[ok]
    more = y - plain[ok]
    side, rows = {}, {}
    for g in np.unique(q):
        more[q == g] -= more[q == g].mean()
    for name, L in M.items():
        t = sales.Table(data, L, ids, industry, days, 0, rows=everyone)
        assert np.array_equal(t.who, T.who) and np.array_equal(t.end, T.end)
        f = sales.walk(t, t.x[sales.SPEND])
        x = t.x[sales.SELL][ok]
        n = t.x[sales.PLAIN].shape[1]
        has = x[:, n + 2] + x[:, n + 5] > 0  # does the map name a customer with numbers?
        push = f[ok] - plain[ok]
        side[name] = fifths(push, q)
        own = np.zeros(len(q), int)
        own[has] = fifths(push[has], q[has])
        rows[name] = dict(
            links=len({l[1:3] for l in L}),
            suppliers=len(np.unique(s[has])),
            forecasts=int(has.sum()),
            all=wider(more, [side[name]], (q, s)),
            own=(
                wider(more[has], [own[has]], (q[has], s[has]))
                if min((own == 1).sum(), (own == -1).sum()) >= 100
                else None
            ),
            push=push,
        )
    for name in rows:
        rows[name]["ours"] = (
            None if name == main else wider(more, [side[main]], (q, s), [side[name]])
        )
    return rows, len(y), len(np.unique(s))


# ---------------------------------------------------------------- 2. the day of the report
def releases(sec, cik, since="2018-06-01"):
    """The days on which a company told the public its quarter (form 8-K, item 2.02), oldest first."""
    d = sec.json(f"sub{cik}", f"https://data.sec.gov/submissions/CIK{cik:010d}.json", days=90) or {}
    f = d.get("filings") or {}
    blocks = [f.get("recent") or {}] + [
        sec.json(
            x["name"].removesuffix(".json"),
            f"https://data.sec.gov/submissions/{x['name']}",
            days=365,
        )
        or {}
        for x in f.get("files") or []
        if x.get("filingTo", "9999") >= since
    ]
    return sorted(
        {
            day(filed)
            for b in blocks
            for form, items, filed in zip(
                b.get("form", []), b.get("items", []), b.get("filingDate", [])
            )
            if form.startswith("8-K") and "2.02" in (items or "") and filed >= since
        }
    )


def events(T, F, px, told):
    """One line for each quarter that a supplier reported: (table row, quarter, move on the report, move from the forecast to the day before). told: {company: days of its reports}.
    The forecast is the last one that leaves a day to buy the stock before the move on the report begins.
    """
    P = px.ffill().values
    live = px.notna().rolling(5, min_periods=1).max().values.astype(bool)
    col = {c: i for i, c in enumerate(px.columns)}
    m = col[MARKET]
    O = np.array([d.toordinal() for d in px.index])
    ends = {int(t): int(np.searchsorted(O, t)) for t in T.m}
    out = []
    order = np.lexsort((T.month, T.end, T.who))
    i = 0
    while i < len(order):
        j = i
        while (
            j < len(order)
            and T.who[order[j]] == T.who[order[i]]
            and T.end[order[j]] == T.end[order[i]]
        ):
            j += 1
        R = order[i:j]
        i = j
        s, end = T.who[R[0]], T.end[R[0]]
        c = col.get(T.ids[s])
        if c is None or not np.isfinite(T.y[R[0]]):
            continue
        E = T.sales.end[s]
        nxt = E[np.searchsorted(E, end) + 1]
        filed = T.told[R[0]]
        r = next((x for x in told.get(T.ids[s], []) if nxt < x <= filed + 3), filed)
        d = int(np.searchsorted(O, r))
        buy = lambda k: ends[int(T.m[T.month[k]])] + 1
        R = [k for k in R if buy(k) <= d - 1 and np.isfinite(F[sales.SPEND][k])]
        if not R:
            continue
        k = max(R, key=lambda k: T.month[k])
        a = buy(k)
        move = lambda x, y: P[y, c] / P[x, c] - P[y, m] / P[x, m]
        if (
            d + 1 >= len(O)
            or not (live[d - 1, c] and live[d + 1, c])
            or not np.isfinite(P[d - 1, c])
        ):
            continue
        out.append(
            (
                k,
                sales.quarter(r),
                np.clip(move(d - 1, d + 1), -CLIP, CLIP),
                np.clip(move(a, d - 1), -CLIP, CLIP) if a < d - 1 and np.isfinite(P[a, c]) else 0.0,
            )
        )
    return [np.array(v) for v in zip(*out)]


def report_days(T, F, px, told):
    """{sorted by: (move on the report, move before it)} for the outer fifths."""
    k, q, jump, before = events(T, F, px, told)
    s = T.who[k]
    plain = F[sales.PLAIN][k]
    side = lambda f: fifths(f[k] - plain, q)
    real, ours, fake = (
        fifths(T.y[k] - plain, q),
        side(F[sales.SPEND]),
        [side(f) for f in F[sales.RANDOM]],
    )
    g = (q, s)
    both = lambda *a: (wider(jump, *a), wider(before, *a))
    for x in (jump, before):
        for u in np.unique(q):
            x[q == u] -= x[q == u].mean()
    return dict(
        n=len(k),
        suppliers=len(np.unique(s)),
        start=min(q),
        end=max(q),
        usual=float(np.abs(jump).mean()),
        real=both([real], g),
        ours=both([ours], g),
        random=both(fake, g),
        gap=both([ours], g, fake),
        big=[
            wider(x[b], [ours[b]], (q[b], s[b]))
            for b in [T.has_big[k].astype(bool)]
            for x in (jump, before)
        ],
    )


# ---------------------------------------------------------------- the report
def words(rows, n, suppliers, D):
    pt = lambda x: f"{x[0]:+.1f} ({x[1]:+.1f} to {x[2]:+.1f})" if x else "too few"
    pc = lambda x: f"{x[0]:+.2f}% ({x[1]:+.2f}% to {x[2]:+.2f}%)"
    line = (
        lambda k: f"| {k} | {rows[k]['links']:,} | {rows[k]['suppliers']} | {pt(rows[k]['all'])} | {pt(rows[k]['own'])} | {pt(rows[k]['ours']) if rows[k]['ours'] else ''} |"
    )
    out = [
        "# What the AI adds, and what the market knows",
        "",
        "| Question | Answer | Numbers (95% range) |",
        "|---|---|---|",
        *[
            f"| Is our map worth more than {what}? | {say(rows[k]['ours'])} | the outer fifths end up {pt(rows[k]['ours'])} points further apart |"
            for k, what in (
                (TAGS, "the companies' own tags"),
                (WORDS, "a keyword search"),
                (FIRST, "the LLM's first version"),
            )
        ],
    ]
    if D:
        out += [
            f"| Does the stock move with the customers' news when the supplier reports? | {say(D['ours'][0])} | {pc(D['ours'][0])} between the outer fifths |",
            f"| Does the test work at all? The stock against what sales really did | {say(D['real'][0])} | {pc(D['real'][0])} |",
        ]
    out += [
        "",
        "## 1. Does the AI matter?",
        "",
        f"{n:,} forecasts for {suppliers} suppliers, the same ones for every map. How far apart the outer fifths end up, in points of sales growth.",
        "",
        "| The links come from | Links | Suppliers | Over all forecasts | Only where the map names a customer | Ours is better by |",
        "|---|---|---|---|---|---|",
        *[line(k) for k in (TAGS, WORDS, FIRST, SECOND, OURS)],
        "",
        "What the second check changed:",
        "",
        "| | Links | Suppliers | Over all forecasts | Only where the map names a customer | |",
        "|---|---|---|---|---|---|",
        *[line(k).rsplit("|", 2)[0] + "| |" for k in (BACK, OUT)],
        "",
    ]
    if D:
        out += [
            "## 2. Does the market already know?",
            "",
            f"{D['n']:,} reports of {D['suppliers']} suppliers, {D['start']} to {D['end']}. The stock against the S&P 500, the fifth pushed up most against the fifth pushed down most. A usual move on a report is {D['usual']:.1%}.",
            "",
            "| Sorted by | On the report (the day before to the day after) | From the forecast to the day before the report |",
            "|---|---|---|",
            f"| what sales really did (this must work) | {pc(D['real'][0])} | {pc(D['real'][1])} |",
            f"| **what the customers pointed at** | {pc(D['ours'][0])} | {pc(D['ours'][1])} |",
            f"| random companies of the customers' industries | {pc(D['random'][0])} | {pc(D['random'][1])} |",
            f"| real customers against random companies | {pc(D['gap'][0])} | {pc(D['gap'][1])} |",
            f"| only suppliers with a big customer | {pc(D['big'][0])} | {pc(D['big'][1])} |",
            "",
        ]
    return "\n".join(
        out
        + [
            "The rules and the main tests were fixed before any result was seen. Ranges are the wider of two: quarters drawn anew, and suppliers drawn anew. This is a research result, not investment advice.",
            "",
        ]
    )


def run(first, checked, tags, names, sec, px, industry, words_=None, data=None, told=None):
    px = whole_days(px)
    W = keyword_links(first, names, sec) if words_ is None else words_
    M = maps(first, checked, tags, names, W)
    ids = sorted({x for L in M.values() for l in L for x in l[1:3]})
    print(
        "Links by map: " + ", ".join(f"{len({l[1:3] for l in L}):,}" for L in M.values()),
        flush=True,
    )
    if data is None:
        print(f"Reading the reported numbers of {len(ids):,} companies", flush=True)
        data = sales.fetch(sec, names, ids)
    K = Market(px)
    days = [px.index[i].toordinal() for i in K.ends] + [px.index[-1].toordinal() + 1]
    print("Making the forecasts with every map", flush=True)
    rows, n, k = compare(M, data, ids, industry, days)
    mine = sorted({x for l in M[OURS] for x in l[1:3]})
    T = sales.Table(data, M[OURS], mine, industry, days, 20)
    F = sales.forecasts(T)
    if told is None:
        from sec import parallel

        S = [T.ids[i] for i in np.unique(T.who)]
        print(f"Looking up the report days of {len(S):,} suppliers", flush=True)
        told = {i: r for i, r in parallel(lambda i: releases(sec, names.cik[i]), S) if r}
    D = report_days(T, F, px, told)
    text = words(rows, n, k, D)
    Path("proof.md").write_text(text, encoding="utf-8")
    print("\n" + text)
    return rows, D
