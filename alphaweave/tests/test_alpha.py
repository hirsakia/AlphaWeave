"""Can money be earned with the changes in the reports? On invented companies where the answer is known. Run with: python -m pytest -q"""

import gzip, sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import alpha
from alpha import ALL, NAMES, PUSH, WEIGHT, WHOLE, WORDS_
from everyone import Everyone
from tags import read_shares


def invented(kind, seed=0, n=300, per_month=0.012):
    """reports: every February to April each company files, and the companies with good changes earn more for a year. market: they only move more with the market. nothing: the changes mean nothing."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2017-01-02", "2025-03-28")
    ids = [f"A{i}" for i in range(n)]
    O = np.array([d.toordinal() for d in days])
    m = rng.normal(0.0004, 0.01, len(days))
    drift = np.zeros((len(days), n))
    beta = np.ones((len(days), n))
    rows = []
    for i in range(n):
        for y in range(2018, 2025):
            f = pd.Timestamp(y, 2, 1).toordinal() + int(rng.integers(0, 80))
            x = rng.normal(0, 1, 4)
            good = x[:3].sum() / 3**0.5
            rows.append((ids[i], f, x[0], x[1] if rng.random() < 0.4 else np.nan, x[2], x[3]))
            on = (O > f) & (O <= f + 365)
            drift[on, i] = per_month / 21 * good * (kind == "reports")
            beta[on, i] = 1 + 0.5 * good * (kind == "market")
    r = m[:, None] * beta + rng.normal(0, 0.02, (len(days), n)) + drift
    px = pd.DataFrame(100 * np.exp(np.cumsum(np.column_stack([m, r]), 0)), days, ["SPY", *ids])
    V = pd.DataFrame(rows, columns=["company", "filed", NAMES, WEIGHT, WORDS_, WHOLE])
    return (
        V,
        px,
        pd.DataFrame(5e6, days, px.columns),
        {i: str(20 + k % 6) for k, i in enumerate(ids)},
        m,
    )


def factor(px, L):
    return pd.DataFrame({"Mkt": L.H[:, L.ids.index("SPY")]}, L.dates[:-1])


def test_it_finds_money_that_is_there():
    V, px, dol, ind, _ = invented("reports")
    L = alpha.Shelf(V, px, dol, ind)
    R = L.run(ALL)
    J = alpha.judged(R, factor(px, L))
    assert (
        len(R) >= 80
        and J["companies"] > 290
        and J["alpha"][1] > 0
        and J["net"][0] < J["gross"][0]
        and J["long"][1] > 0
        and J["even"] > 0.01
        and J["moved"] < 8
    )
    assert (
        alpha.judged(L.run(WHOLE), None)["net"][1] < 0
        or not alpha.judged(L.run(WHOLE), None)["net"][1] > 0
    )  # a signal that means nothing


def test_more_of_the_market_is_not_alpha():
    V, px, dol, ind, _ = invented("market")
    L = alpha.Shelf(V, px, dol, ind)
    J = alpha.judged(L.run(ALL, cost=0), factor(px, L))
    plain = alpha.judged(L.run(ALL, cost=0), None)
    assert plain["net"][0] > J["alpha"][0] and not J["alpha"][1] > 0 and abs(J["alpha"][0]) < 0.04


def test_few_false_alarms():
    yes = 0
    for seed in range(12):
        V, px, dol, ind, _ = invented("nothing", seed + 10, n=150)
        L = alpha.Shelf(V, px, dol, ind)
        a = alpha.alpha(L.run(ALL, cost=0).gross)
        yes += a[1] > 0 or a[2] < 0
    assert yes <= 2


def test_nothing_from_the_future():
    V, px, dol, ind, _ = invented("reports", 3, n=150)
    L = alpha.Shelf(V, px, dol, ind)
    k = 40
    t = px.index[L.M.ends[k]].toordinal()
    a = L.sides(ALL, k)
    late = V.copy()
    late.loc[late.filed >= t, [NAMES, WEIGHT, WORDS_]] = 99.0
    q = px.copy()
    q.iloc[L.M.buy[k] + 1 :] = 1.0
    b = alpha.Shelf(late, q, dol, ind).sides(ALL, k)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    m = V[(V.filed < t) & (V.filed >= t - alpha.LIFE)]
    assert set(np.array(L.ids)[np.concatenate(a)]) <= set(m.company)
    few = dol.copy()
    few.iloc[:, 1:76] = 1e4
    assert not set(px.columns[1:76]) & set(
        np.array(L.ids)[
            np.concatenate(
                [np.r_[alpha.Shelf(V, px, few, ind).sides(ALL, k, np.ones((len(L.H), 151), bool))]]
            )
        ]
    )  # stocks that hardly trade are left out


def test_the_oldest_idea():
    V, px, dol, ind, _ = invented("nothing", 1, n=40)
    t = px.index[600].toordinal()
    X = alpha.stocks(
        [(t - 5, "A0", "A1", True), (t - 5, "A0", "A2", False), (t - 900, "A3", "A1", True)], px
    )
    M = alpha.Market(px)
    k = next(k for k, e in enumerate(M.ends) if e >= 600)
    r = px.iloc[M.ends[k]] / px.iloc[M.ends[k] - alpha.MONTH] - 1
    assert (
        X[k, 1] == pytest.approx((r["A1"] + r["A2"]) / 2 - r["SPY"])
        and np.isfinite(X[k]).sum() == 1
        and not np.isfinite(X[k - 1]).any()
    )


def test_two_reports_in_a_row():
    r = lambda a, p, f: dict(accession=a, period=p, filed=f)
    P = alpha.in_a_row(
        [
            (x, "A", "A")
            for x in (
                r("3", "2021-12-31", "2022-02-20"),
                r("1", "2018-12-31", "2019-02-20"),
                r("2", "2019-12-31", "2020-02-20"),
                r("4", "2023-01-02", "2023-02-25"),
            )
        ]
    )
    assert [(a["accession"], b["accession"]) for a, b in P["A"]] == [("1", "2"), ("3", "4")]


def test_new_and_lost_customers():
    N = Everyone(
        [(1, "AMD", "Advanced Micro Devices Inc"), (2, "WMT", "Walmart Inc")],
        [(743988, "XILINX INC", "2022-01-28")],
    )
    D = dict(
        reports=[dict(accession="old"), dict(accession="new")],
        report=np.array([0, 0, 1, 1]),
        company=["CIK743988", "WMT", "AMD", "TGT"],
    )
    S = np.array([[0, 1, -9], [0, 1, -9], [0, 1, -9], [0, 1, -9]], float)
    C = alpha.customers(D, S, N)
    assert C["old"][0] == {"AMD", "WMT"}
    assert (
        alpha.changed(C["old"], C["new"]) == 0
        and alpha.changed(({"A", "B"}, {"A", "B"}), ({"A"}, {"A", "B"})) == 0
        and alpha.changed(({"A", "B"}, {"A", "B"}), ({"A"}, {"A"})) == -0.5
        and alpha.changed((set(), {"A"}), (set(), set())) is None
    )  # B is still mentioned: not lost


def test_shares_from_tags():
    box = (
        lambda i, who, of, a, b, more="": f'<xbrli:context id="{i}"><xbrli:entity><xbrli:segment><xbrldi:explicitMember dimension="srt:MajorCustomersAxis">x:{who}Member</xbrldi:explicitMember><xbrldi:explicitMember dimension="us-gaap:ConcentrationRiskByBenchmarkAxis">us-gaap:{of}Member</xbrldi:explicitMember><xbrldi:explicitMember dimension="us-gaap:ConcentrationRiskByTypeAxis">us-gaap:CustomerConcentrationRiskMember</xbrldi:explicitMember>{more}</xbrli:segment></xbrli:entity><xbrli:period><xbrli:startDate>{a}</xbrli:startDate><xbrli:endDate>{b}</xbrli:endDate></xbrli:period></xbrli:context>'
    )
    fact = (
        lambda i, v: f'<ix:nonFraction name="us-gaap:ConcentrationRiskPercentage1" contextRef="{i}" scale="-2">{v}</ix:nonFraction>'
    )
    year = ("2023-01-01", "2023-12-31")
    before = ("2022-01-01", "2022-12-31")
    R = "RevenueFromContractWithCustomer"
    page = (
        box("a", "CustomerA", R, *year)
        + box("b", "CustomerA", R, *before)
        + box("c", "CustomerB", R, *year)
        + box("d", "CustomerA", "AccountsReceivable", *year)
        + box(
            "e",
            "CustomerA",
            R,
            *year,
            more='<xbrldi:explicitMember dimension="us-gaap:StatementBusinessSegmentsAxis">x:PartsMember</xbrldi:explicitMember>',
        )
        + fact("a", 30)
        + fact("b", "20")
        + fact("c", "10")
        + fact("d", 70)
        + fact("e", 90)
    )
    assert read_shares("<p>an old report</p>") is None and read_shares(fact("zz", 5)) == []
    s = read_shares(page)
    assert sorted(s) == [
        ["customera", *before, 0.2],
        ["customera", *year, 0.3],
        ["customerb", *year, 0.1],
    ]
    w = alpha.weight(s)
    assert w == pytest.approx({"2023-12-31": 0.1, "2022-12-31": 0.04})
    assert (
        alpha.heavier(None, w, "2023-12-31") == pytest.approx(0.06)
        and alpha.heavier(None, {"2023-12-31": 0.1}, "2023-12-31") is None
        and alpha.heavier({}, {"2023-12-31": 0.1}, "2023-12-31") == pytest.approx(0.1)
        and alpha.heavier({"2022-12-31": 0.04}, {}, "2023-12-31") is None
        and alpha.heavier(None, {"2022-12-31": 0.04}, "2023-12-31") == pytest.approx(-0.04)
    )


def test_wording(tmp_path):
    (tmp_path / "text").mkdir()
    same = [
        "Our customers buy machines and our suppliers deliver steel under long agreements for every plant."
        for _ in range(20)
    ]
    other = [
        "A single customer cancelled its orders, tariffs hurt distributors, and we search other vendors in Mexico."
        for _ in range(20)
    ]
    rest = [
        "The weather in the region was mild and nothing about it matters here at all today."
    ] * 20
    for a, t in (("x", same + rest), ("y", same + rest), ("z", other + rest)):
        (tmp_path / "text" / f"{a}.gz").write_bytes(gzip.compress("\n".join(t).encode()))

    class Sec:
        cache = tmp_path

    r = lambda a: dict(accession=a)
    W = alpha.wording(
        Sec(), {"A": [(r("x"), r("y"))], "B": [(r("x"), r("z"))], "C": [(r("x"), r("missing"))]}
    )
    assert (
        W["y"] == pytest.approx((1, 1)) and W["z"][0] < 0.2 < W["z"][1] < 0.9 and "missing" not in W
    )
