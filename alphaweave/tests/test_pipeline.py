"""Run with: python -m pytest -q      (no internet, no GPU; an invented world with companies whose sales we know)"""

import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pipeline, sales

ENDS = [(3, 31), (6, 30), (9, 30), (12, 31)]


def file_of(amounts, first_year, wait=(30, 60), concept="Revenues", three_months=True):
    """The SEC's file of a company with the given quarterly amounts. 10-Q: this quarter and the year so far, each with the year before. 10-K: the whole year only, as in real life."""
    rows, A = [], {(first_year + i // 4, i % 4): a for i, a in enumerate(amounts)}
    end = lambda y, q: date(y, *ENDS[q])
    begin = lambda y, q: date(y, 3 * q + 1, 1)
    for y, q in A:
        if (y - 1, 0) not in A:
            continue
        filed = end(y, q) + timedelta(days=wait[q == 3])
        for z in (y, y - 1):
            spans = [(0, 3)] if q == 3 else [(q, q), (0, q)] if three_months else [(0, q)]
            for a, b in dict.fromkeys(spans):
                rows.append(
                    dict(
                        start=str(begin(z, a)),
                        end=str(end(z, b)),
                        val=sum(A[z, i] for i in range(a, b + 1)),
                        accn=f"{y}{q}",
                        form="10-K" if q == 3 else "10-Q",
                        filed=str(filed),
                    )
                )
    return {concept: dict(units=dict(USD=rows))}


def test_quarters_are_read_as_first_reported():
    a = [100, 110, 120, 130, 120, 99, 150, 143, 132, 120, 165, 200]
    for three in (True, False):  # investments are only given for the year so far
        G = sales.quarterly(
            {"facts": {"us-gaap": file_of(a, 2020, three_months=three)}}, sales.TOTAL
        )
        assert [round(q[2] / q[3] - 1, 6) for q in G] == [
            round(a[i] / a[i - 4] - 1, 6) for i in range(4, 12)
        ]
        assert (
            [q[2] for q in G] == a[4:]
            and G[3][0] == date(2021, 12, 31).toordinal()
            and G[3][1] == G[3][0] + 60
            and G[0][1] == G[0][0] + 30
        )
    F = file_of(a, 2020)
    later = [
        dict(r, val=2 * r["val"], accn="late", filed="2025-01-01", form="10-K/A")
        for r in F["Revenues"]["units"]["USD"]
        if r["accn"] == "20213"
    ]
    F["Revenues"]["units"][
        "USD"
    ] += later  # a correction years later changes nothing that was known then
    assert sales.quarterly({"facts": {"us-gaap": F}}, sales.TOTAL)[3][2] == 143
    F["SalesRevenueGoodsNet"] = file_of([x / 2 for x in a], 2020)["Revenues"]
    assert (
        sales.quarterly({"facts": {"us-gaap": F}}, sales.TOTAL)[0][2] == 120
    )  # the total, not a part
    assert sales.quarterly({"facts": {}}, sales.TOTAL) == []


def test_which_links_count():
    e = dict(
        how="model",
        p=0.9,
        filer="S",
        supplier="S",
        customer="C",
        share=None,
        accession="1",
        filed="2024-02-01",
        before="",
        sentence="Our customers include C.",
    )
    L = lambda x, tags=None: sales.own_links([dict(e, **x)], tags, {"S", "C"})
    assert (
        L({}) == [(sales.day("2024-02-01"), "S", "C", False)]
        and L(dict(share=22))[0][3]
        and L({}, {"1": [["customer", "C", None]]})[0][3]
        and L(dict(sentence="C accounted for 14% of net sales."))[0][3]
    )
    assert (
        L(dict(p=0.3))
        == L(dict(filer="C"))
        == L(dict(customer="private firm"))
        == L(dict(sentence="We repaid the loan from C."))
        == []
    )


def world(effect, seed=0, n_s=150, n_c=60, years=8, spend=True):
    """Suppliers with one to three customers. effect: how much of its customers' growth in a quarter a supplier takes over in the same quarter."""
    rng = np.random.default_rng(seed)
    Q = 4 * (years + 3)
    first = 2015
    cust, supp = [f"C{i}" for i in range(n_c)], [f"S{i}" for i in range(n_s)]
    ind = {
        **{c: str(i % 6) for i, c in enumerate(cust)},
        **{s: str(6 + i % 8) for i, s in enumerate(supp)},
    }
    common = np.zeros(Q)
    branch = np.zeros((14, Q))
    gc, gs = np.zeros((n_c, Q)), np.zeros((n_s, Q))
    of = [rng.choice(n_c, rng.integers(1, 4), replace=False) for _ in supp]
    for t in range(1, Q):
        common[t] = 0.7 * common[t - 1] + rng.normal(0, 0.015)
        branch[:, t] = 0.7 * branch[:, t - 1] + rng.normal(0, 0.015, 14)
        gc[:, t] = 0.8 * gc[:, t - 1] + rng.normal(0, 0.06, n_c)
        gs[:, t] = (
            0.5 * gs[:, t - 1]
            + effect * np.array([gc[o, t].mean() for o in of])
            + rng.normal(0, 0.05, n_s)
        )
    gc += common + branch[[int(ind[c]) for c in cust]]
    gs += common + branch[[int(ind[s]) for s in supp]]

    def amounts(g):
        a = list(2e7 * np.exp(rng.normal(0, 0.1, 4)))
        for t in range(4, Q):
            a.append(a[t - 4] * (1 + np.clip(g[t], -0.45, 0.95)))
        return a

    data = {}
    for i, c in enumerate(cust):
        a = amounts(gc[i])
        data[c] = sales.reduce(
            {
                "facts": {
                    "us-gaap": {
                        **file_of(a, first, (26, 45)),
                        **file_of([0.6 * x for x in a], first, (26, 45), "CostOfRevenue"),
                    }
                }
            }
        )
    for i, s in enumerate(supp):
        data[s] = sales.reduce({"facts": {"us-gaap": file_of(amounts(gs[i]), first, (40, 70))}})
    links = [
        (date(y, 2, 20).toordinal(), s, cust[c], j == 0)
        for y in range(first + 2, first + years + 3)
        for s, o in zip(supp, of)
        for j, c in enumerate(o)
    ]
    months = [
        d.toordinal()
        for d in pd.date_range(f"{first + 2}-03-31", f"{first + years + 2}-12-31", freq="ME")
    ]
    return data, links, sorted(cust + supp), ind, months


def test_planted_effect_is_found_and_only_with_the_real_customers():
    T = sales.Table(*world(0.6), draws=5)
    F = sales.forecasts(T)
    P = sales.judge(T, F)
    r = P["rows"]
    assert (
        P["gain"][2] < 0
        and P["random"][2] < 0
        and r[sales.SPEND][0] < r[sales.PLAIN][0] - 0.002
        and abs(r[sales.RANDOM][0] - r[sales.PLAIN][0]) < 0.002
    )
    assert P["fifths"][0][1] < -1 < 1 < P["fifths"][4][1] and sales.follow(T, draws=60)[1] > 0
    for i in range(0, len(T.y), 97):  # every row knows the real numbers of its supplier
        k = T.sales.newest(T.m[T.month[i]])[T.who[i]]
        assert (
            T.sales.end[T.who[i], k] == T.end[i]
            and T.sales.filed[T.who[i], k] <= T.m[T.month[i]] < T.told[i]
        )


def test_no_effect_is_rarely_called_one():
    found = [
        sales.judge(T, sales.forecasts(T))["gain"][2] < 0
        for T in (
            sales.Table(*world(0, seed=s, n_s=80, n_c=40, years=6), draws=1) for s in range(12)
        )
    ]
    assert sum(found) <= 1


def test_nothing_that_was_filed_later_changes_a_forecast():
    data, links, ids, ind, months = world(0.5, n_s=60, n_c=30, years=6)
    stop = months[50]
    rng = np.random.default_rng(1)
    changed = {
        i: {
            k: [
                (e, f, a * rng.uniform(0.5, 2), b) if f > stop else (e, f, a, b) for e, f, a, b in v
            ]
            for k, v in d.items()
        }
        for i, d in data.items()
    }
    links2 = [l if l[0] <= stop else (l[0], l[1], ids[0], True) for l in links]
    a, b = sales.Table(data, links, ids, ind, months, 1), sales.Table(
        changed, links2, ids, ind, months, 1
    )
    m, n = a.month <= 50, b.month <= 50
    for x, y in ((sales.forecasts(a), sales.forecasts(b)),):
        for v in (sales.PLAIN, sales.SELL, sales.SPEND):
            np.testing.assert_allclose(x[v][m], y[v][n])
        assert np.isfinite(x[sales.SPEND][m]).sum() > 500


# ---------------------------------------------------------------- the money side
def test_sizes_are_the_best_possible():
    rng = np.random.default_rng(0)
    R = rng.standard_t(4, (252, 24)) * np.linspace(0.005, 0.03, 24)
    held = np.full(24, 1 / 24)
    w = pipeline.tail_sizes(R, held, cap=0.2)
    assert abs(w.sum() - 1) < 1e-9 and w.min() >= 0 and w.max() <= 0.2 + 1e-9
    C = np.clip(R, np.quantile(R, 0.005, axis=0), np.quantile(R, 0.995, axis=0))
    value = (
        lambda x: (
            lambda l, k: (
                np.sort(l)[::-1][: int(k)].sum() + (k - int(k)) * np.sort(l)[::-1][int(k)]
            )
            / k
        )(-C @ x, 0.05 * 252)
        + 0.002 * np.abs(x - held).sum()
    )
    for _ in range(300):  # no small change is better
        i, j = rng.choice(24, 2, replace=False)
        d = min(w[i], 0.2 - w[j], 0.01) * rng.random()
        x = w.copy()
        x[i] -= d
        x[j] += d
        assert value(x) >= value(w) - 1e-7
    assert value(w) < value(held)


def test_returns_are_what_an_account_would_show():
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2020-01-01", periods=400)
    px = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.01, (400, 5)), 0)), days, ["SPY", *"ABCD"]
    )
    M = pipeline.Market(px)
    W = [np.r_[0, rng.dirichlet(np.ones(4))] for _ in M.H]
    r, curve, _ = pipeline.hold(W, M)
    cash, shares = 1.0, np.zeros(5)
    for k, w in enumerate(W):
        p = px.values[M.buy[k]]
        value = cash + shares @ p
        value -= pipeline.COST * np.abs(w - shares * p / value).sum() * value
        shares, cash = w * value / p, 0.0
        assert np.prod(1 + r[: k + 1]) == pytest.approx(shares @ px.values[M.buy[k + 1]], rel=1e-9)
    assert np.prod(1 + r) == pytest.approx(curve.iloc[-1])


def test_the_whole_chain(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data, links, ids, ind, _ = world(0.6, n_s=90, n_c=40, years=7)
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2016-01-04", "2025-03-20")
    n = len(days)
    market = rng.standard_t(4, n) * 0.006
    calm = rng.uniform(0, 1, len(ids))
    px = pd.DataFrame(
        100
        * np.exp(
            np.cumsum(
                np.column_stack(
                    [
                        market,
                        *(
                            (0.4 + 1.4 * v) * market + rng.standard_t(4, n) * (0.004 + 0.015 * v)
                            for v in calm
                        ),
                    ]
                ),
                0,
            )
        ),
        days,
        ["SPY", *ids],
    )
    px.iloc[:1500, 5] = np.nan
    edges = [
        dict(
            how="model",
            p=0.9,
            filer=s,
            supplier=s,
            customer=c,
            share=20 if b else None,
            accession=f"{s}{f}",
            filed=str(date.fromordinal(f)),
            before="",
            sentence="Our customers include them.",
        )
        for f, s, c, b in links
    ]

    class Names:
        cik = {i: 1 for i in ids}
        symbol = {i: (f"Company {i}", i) for i in ids}

    T, F, P, C, B, now, _ = pipeline.run(
        edges, {}, px, ind, Names, data=data, draws=3, network=False
    )
    assert (
        P["gain"][2] < 0
        and B["months"] > 40
        and B["size"][1] > 0
        and abs(sum(x["size"] for x in now) - 1) < 1e-6
        and max(x["size"] for x in now) <= max(0.05, 2 / len(now)) + 1e-6
    )
    assert (tmp_path / "pipeline.md").exists() and len(
        pipeline.json.loads((tmp_path / "record_v3.json").read_text())
    ) == 1
    pipeline.keep_record(now, T, F, px.index[-1] + pd.Timedelta(days=10))
    assert len(pipeline.json.loads((tmp_path / "record_v3.json").read_text())) == 1  # once a month
    assert (
        pipeline.past_record(px.index[-1] + pd.Timedelta(days=10)) == []
        and len(pipeline.past_record(px.index[-1] + pd.Timedelta(days=31))) == 1
    )
    pipeline.keep_record(now, T, F, px.index[-1] + pd.Timedelta(days=31))
    assert len(pipeline.json.loads((tmp_path / "record_v3.json").read_text())) == 2
