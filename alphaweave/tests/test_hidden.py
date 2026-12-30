"""Hidden links by content: on invented companies where the answer is known. Run with: python -m pytest -q"""

import gzip, sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import alpha, hidden
from alpha import ALL, NAMES, WEIGHT, WHOLE, WORDS_

THINGS = [
    ["zorba turbine", "zorbine"],
    ["mellow lantern", "mellonite"],
    ["quixal harbor", "quixalor"],
    ["brindle copper", "brindlet"],
    ["fennel engine", "fennelar"],
    ["tamarisk glass", "tamarine"],
]


def invented(root, kind="lag", seed=0, each=40):
    """Six industries, each about its own things. Every company explains its growth with the things of one other industry. Half of the companies follow that industry with a lag of months (hidden), the other half on the same day (known)."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2016-01-04", "2025-03-28")
    T, n = len(days), 6 * each
    ids = [f"A{i:03d}" for i in range(n)]
    ind = np.arange(n) % 6
    pull = (ind + 1 + rng.integers(0, 5, n)) % 6
    late = rng.random(n) < 0.5
    m = rng.normal(0.0004, 0.01, T)
    e = rng.normal(0, 0.01, (T, 6))
    C = np.vstack([np.zeros((1, 6)), np.cumsum(e, 0)])
    past = np.array([C[t] - C[max(0, t - 252)] for t in range(T)]) / 252
    r = m[:, None] + e[:, ind] + rng.normal(0, 0.015, (T, n))
    if kind == "lag":
        r += np.where(late[None], past[:, pull] * 1.0, e[:, pull] * 0.8)
    px = pd.DataFrame(100 * np.exp(np.cumsum(np.column_stack([m, r]), 0)), days, ["SPY", *ids])
    (root / "text").mkdir(parents=True, exist_ok=True)
    filed, jobs, rows = [], [], []
    filler = [
        "The company was founded long ago and has offices in several cities.",
        "Employees receive training every year in all of our locations.",
    ]
    for i in range(n):
        for y in range(2016, 2025):
            a = f"{ids[i]}-{y}"
            own, buy = THINGS[ind[i]], THINGS[pull[i]]
            text = (
                filler
                + [
                    f"We design, make and service {own[0]} products and {own[1]} parts for many buyers in this country."
                ]
                * 8
                + [
                    f"Sales increased in this year on strong demand for our work in {buy[0]} applications.",
                    f"Our orders grew because of record {buy[1]} projects in every region that we serve.",
                    f"Revenue declined in the unit for {THINGS[(ind[i] + 3) % 6][0]} goods because of weak volumes.",
                ]
            )
            (root / "text" / f"{a}.gz").write_bytes(gzip.compress("\n".join(text).encode()))
            f = pd.Timestamp(y, 2, 1).toordinal() + int(rng.integers(0, 60))
            filed.append((f, ids[i], a))
            jobs.append((a, ids[i]))
            rows.append((ids[i], f, 0.0, np.nan, rng.normal(), rng.normal()))

    class Sec:
        cache = root

    return (
        Sec(),
        jobs,
        filed,
        px,
        {i: str(20 + k) for i, k in zip(ids, ind)},
        pull,
        late,
        pd.DataFrame(rows, columns=["company", "filed", NAMES, WEIGHT, WORDS_, WHOLE]),
    )


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("hidden")
    sec, jobs, filed, px, ind, pull, late, V = invented(root)
    T = hidden.Text(sec, jobs)
    return sec, jobs, filed, px, ind, pull, late, V, T, hidden.Wave(T, filed, px, ind)


def test_sentences_about_growth():
    S = hidden.growth(
        [
            "Sales increased on strong demand for data center applications this year.",
            "Sales decreased because demand for data center applications was weak.",
            "Demand could grow if our customers build more data centers next year.",
            "Revenue | 100 | 90 | increased demand | 5 | 6",
        ]
    )
    assert S == ["Sales increased on strong demand for data center applications this year."]
    a, b = hidden.words("data-center and data centers"), hidden.words("datacenters")
    assert (
        a["datacenter"] == 2
        and b["datacenter"] == 1
        and hidden.stem("countries") == "country"
        and hidden.stem("gas") == "gas"
    )


def test_it_finds_the_industry_that_pulls(world):
    *_, px, ind, pull, late, V, T, W = world
    assert any("zorba" in w for w in T.words)
    r = W.month(60, True)
    who, near = r[0], r[6]
    names = [W.ids[i] for i in who]
    hit = []
    for a in range(0, len(who), 7):
        i = int(names[a][1:])
        c = [int(names[j][1:]) % 6 for j in near[a][r[7][a] > 1e-6]]
        hit.append(np.mean(np.array(c) == pull[i]) if c else np.nan)
    assert np.nanmean(hit) > 0.9
    c = np.nanmean(W.close[40:], 0)[1:]
    assert (
        np.nanmean(c[~late]) > 0.3 > 0.15 > abs(np.nanmean(c[late]))
    )  # stocks that follow on the same day move together, hidden ones do not


def test_only_hidden_links_pay(world):
    sec, jobs, filed, px, ind, pull, late, V, T, W = world
    dol = pd.DataFrame(5e6, px.index, px.columns)
    L = alpha.Shelf(V, px, dol, ind, {hidden.WAVE: W.score})
    soon, known = hidden.halves(W.close, W.score)
    a, b = (alpha.alpha(L.run(hidden.WAVE, only=m).net) for m in (soon, known))
    assert a[1] > 0 and not b[1] > 0 and a[0] > b[0]
    k = 70
    pct, close, words, near = W.why(W.ids[1 + int(np.flatnonzero(~late)[0])], k)
    assert 0 <= pct <= 100 and close > 0.2 and len(near) == 5 and len(W.booming(k)) > 3


def test_nothing_from_the_future(world):
    sec, jobs, filed, px, ind, pull, late, V, T, W = world
    k = 50
    e = W.M.ends[k]
    q = px.copy()
    q.iloc[e + 1 :] = q.iloc[e + 1 :] * np.random.default_rng(1).uniform(
        0.5, 2, q.iloc[e + 1 :].shape
    )
    t = px.index[e].toordinal()
    X = hidden.Wave(T, [f for f in filed if f[0] < t], q, ind)
    assert np.array_equal(np.nan_to_num(X.score[k]), np.nan_to_num(W.score[k])) and np.allclose(
        np.nan_to_num(X.close[k]), np.nan_to_num(W.close[k])
    )


def test_named_customers():
    days = pd.bdate_range("2018-01-01", "2021-12-31")
    r = np.random.default_rng(0)
    c = r.normal(0, 0.02, len(days))
    m = r.normal(0, 0.01, len(days))
    X = np.column_stack(
        [
            m,
            m + c + 0.001,
            m + 0.8 * c + r.normal(0, 0.005, len(days)),
            m + r.normal(0, 0.02, len(days)),
        ]
    )
    px = pd.DataFrame(100 * np.exp(np.cumsum(X, 0)), days, ["SPY", "BUY", "SAME", "ALONE"])
    f = days[300].toordinal()
    rose, close = hidden.named([(f, "SAME", "BUY", True), (f, "ALONE", "BUY", True)], px)
    M = hidden.Market(px)
    k = next(k for k, e in enumerate(M.ends) if e > 320)
    e = M.ends[k]
    p = px.iloc[e] / px.iloc[e - 252] - 1
    assert (
        rose[k, 2] == pytest.approx(p["BUY"] - p["SPY"])
        and close[k, 2] > 0.9
        and abs(close[k, 3]) < 0.25
        and np.isnan(rose[k, 1])
    )


def test_the_whole_report(world, tmp_path, monkeypatch):
    sec, jobs, filed, px, ind, pull, late, V, T, W = world
    monkeypatch.chdir(tmp_path)
    dol = pd.DataFrame(5e6, px.index, px.columns)
    soon, known = hidden.halves(W.close, W.score)
    V = V.copy()
    V[hidden.WAVE] = np.random.default_rng(0).normal(size=len(V))
    r = np.random.default_rng(1)
    data = {
        i: dict(
            sales=[
                (e, e + 30, float(x), 2e7)
                for e, x in (
                    (pd.Timestamp(d).toordinal() - 1, 2e7 * np.exp(r.normal(0, 0.1)))
                    for d in pd.date_range("2016-01-01", "2025-01-01", freq="QS")
                )
            ],
            spend=[],
        )
        for i in ind
    }
    J, main, parts, facts, L = alpha.run(
        V,
        px,
        dol,
        ind,
        data,
        None,
        {hidden.WAVE: W.score},
        {hidden.SOON: (hidden.WAVE, soon), hidden.KNOWN: (hidden.WAVE, known)},
        lambda use: hidden.tables(W, lambda i: f"Name of {i}", "A003", use),
    )
    text = (tmp_path / "alpha.md").read_text()
    assert (
        main[hidden.SOON]["net"][1] > 0
        and "| **yes** |" in text.split("\n")[4]
        and "nan" not in text.lower().replace("finance", "")
        and "Name of A003, the case" in text
        and text.count("Name of A") > 15
        and "could not be loaded" in text
        and set(main) == {hidden.SOON, ALL}
    )
