"""Who is in danger: on invented sales and prices with a known answer. Run with: python -m pytest -q"""

import gzip, json, sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import risk, sales


def shaky(effect, seed=0, n_s=300, n_c=80, years=9):
    """Suppliers with wild sales. effect: how much of its customers' growth in a quarter a supplier takes over in the same quarter. Customers report first."""
    rng = np.random.default_rng(seed)
    E = [d.toordinal() for d in pd.date_range("2016-03-31", periods=4 * years + 4, freq="QE")]
    Q = len(E)
    cust, supp = [f"C{i}" for i in range(n_c)], [f"S{i}" for i in range(n_s)]
    ind = {
        **{c: str(i % 6) for i, c in enumerate(cust)},
        **{s: str(6 + i % 8) for i, s in enumerate(supp)},
    }
    gc, gs, of = (
        np.zeros((n_c, Q)),
        np.zeros((n_s, Q)),
        [rng.choice(n_c, rng.integers(1, 4), replace=False) for _ in supp],
    )
    for t in range(1, Q):
        gc[:, t] = 0.8 * gc[:, t - 1] + rng.normal(0, 0.12, n_c)
        gs[:, t] = (
            0.5 * gs[:, t - 1]
            + effect * np.array([gc[o, t].mean() for o in of])
            + rng.standard_t(4, n_s) * 0.08
        )
    data = {}
    for who, G, wait in ((cust, gc, (26, 45)), (supp, gs, (46, 80))):
        for i, c in enumerate(who):
            a = list(10 ** rng.uniform(7.2, 9, 1) * np.exp(rng.normal(0, 0.1, 4)))
            for t in range(4, Q):
                a.append(a[t - 4] * (1 + np.clip(G[i, t], -0.6, 1)))
            rows = [[E[t], E[t] + int(rng.integers(*wait)), a[t], a[t - 4]] for t in range(4, Q)]
            data[c] = dict(sales=rows, spend=rows if c[0] == "C" else [])
    links = [
        (pd.Timestamp(y, 2, 20).toordinal(), s, cust[c], j == 0)
        for y in range(2017, 2017 + years)
        for s, o in zip(supp, of)
        for j, c in enumerate(o)
    ]
    return (
        data,
        links,
        sorted(cust + supp),
        ind,
        [d.toordinal() for d in pd.date_range("2017-06-30", periods=12 * (years - 1), freq="ME")],
    )


def test_customers_in_trouble_make_collapses_more_likely():
    data, *rest = shaky(0.7)
    T = sales.Table(data, *rest, 5)
    use, fell, L = risk.chances(T, data)
    everybody = set(T.ids)
    R = risk.collapses(T, use, fell, L, everybody, risk.LEVEL)
    assert (
        R["real"][1] > 0
        and R["bad"][1] > R["bad"][0] > 0
        and R["good"][1] < R["good"][0]
        and R["full"] > R["plain"]
        and 0.02 < R["rate"] < 0.3
    )
    assert (
        (T.last_growth[use] > risk.FALL).all()
        and set(np.unique(fell[use])) == {0.0, 1.0}
        and risk.collapses(T, use, fell, L, set(T.ids[:20])) is None
    )
    early = np.isfinite(L[sales.SPEND]) & (T.month == T.month[np.isfinite(L[sales.SPEND])].min())
    assert (
        (T.told <= T.m[T.month[early][0]]) & use
    ).sum() >= risk.ROWS  # no forecast before enough was known
    data, links, *rest = shaky(0.7, seed=1)
    rng = np.random.default_rng(0)
    wrong = {}
    C = [i for i in rest[0] if i[0] == "C"]
    links = [(f, s, wrong.setdefault((s, c), str(rng.choice(C))), b) for f, s, c, b in links]
    T = sales.Table(data, links, *rest, 5)
    R = risk.collapses(T, *risk.chances(T, data), set(T.ids), risk.LEVEL)
    assert not R["real"][1] > 0


def test_the_line_of_chances_is_right():
    rng = np.random.default_rng(0)
    X = np.column_stack(
        [np.ones(20000), rng.normal(3, 2, 20000), rng.normal(0, 0.1, 20000), np.zeros(20000)]
    )
    true = np.array([-3.0, 0.5, 4.0, 0])
    y = (rng.random(20000) < 1 / (1 + np.exp(-X @ true))).astype(float)
    b = risk.learn(X, y)
    assert np.abs(b[:3] - true[:3]).max() < 0.3 and abs(b[3]) < 1e-6
    z = np.arange(100.0)
    q = np.repeat(["a", "b"], 50)
    r = risk.riskiest(z, q)
    assert r.sum() == 10 and r[45:50].all() and r[95:].all()


def stocks(usual=0.05, news=0.3, late=0.0, seed=0, n=400, days=1500, n_c=60):
    """Every fifth industry holds the customers. usual: how much of a customer's ordinary days its suppliers take over. news: how much of its crashes and jumps, on the same day. late: how much more in the four days after."""
    rng = np.random.default_rng(seed)
    ids = [f"C{i}" for i in range(n_c)] + [f"S{i}" for i in range(n - n_c)]
    ind = {i: str(90 + int(i[1:]) % 5) if i[0] == "C" else str(int(i[1:]) % 10) for i in ids}
    m = rng.normal(0, 0.01, days)
    calm = rng.normal(0, 0.015, (days, n))
    shock = np.zeros((days, n))
    shock[:, :n_c] = np.where(
        rng.random((days, n_c)) < 0.012,
        rng.choice([-1, 1], (days, n_c)) * rng.uniform(0.07, 0.2, (days, n_c)),
        0,
    )
    sup = list(range(n_c, n_c + 120))
    links = []
    own = calm + shock
    for s in sup:
        for c in rng.choice(n_c, 2, replace=False):
            links += [
                (pd.Timestamp(y, 3, 1).toordinal(), ids[s], ids[c], bool(rng.random() < 0.5))
                for y in range(2017, 2024)
            ]
            own[:, s] += usual * calm[:, c] + news * shock[:, c]
            for h in range(1, 5):
                own[h:, s] += late / 4 * shock[:-h, c]
    P = np.exp(np.cumsum(own + m[:, None], 0)) * 50
    px = pd.DataFrame(
        np.column_stack([np.exp(np.cumsum(m)) * 100, P]),
        pd.bdate_range("2017-01-02", periods=days),
        ["SPY", *ids],
    )
    return px, links, ind, px * 0 + rng.uniform(1e5, 1e8, n + 1)


def test_who_falls_with_a_customer():
    px, links, ind, dollars = stocks()
    E = risk.crashes(px, links, ind, dollars)
    C = E[E.customer_moved < 0]
    r = risk.together(C, risk.LEVEL)
    assert (
        r["extra"][1] > 0.5
        and r["customer"] > 7
        and r["supplier"] > r["industry"] + 0.5
        and abs(r["industry"]) < 0.3
        and not risk.together(E)[5][1] > 0
    )
    assert (
        set(E.columns) >= {"after_1", "after_5", "after_20"}
        and E.dollars.notna().mean() > 0.95
        and (E.day >= risk.PAST).all()
        and risk.together(C.iloc[:50]) is None
    )
    px, links, ind, dollars = stocks(usual=0.3, news=0.3, seed=1)
    r = risk.together(risk.crashes(px, links, ind))
    assert not r["extra"][1] > 0 and r["explained"] > 0.5  # past prices knew it already
    px, links, ind, dollars = stocks(news=0, late=0.4, seed=2)
    r = risk.together(risk.crashes(px, links, ind))
    assert r[5][1] > 0 and not r["extra"][1] > 0.1  # a lag


def test_only_links_that_were_known_count():
    px, links, ind, _ = stocks(days=900)
    day = pd.Timestamp(2019, 3, 1).toordinal()
    late = [l for l in links if l[0] >= day]
    E = risk.crashes(px, late, ind)
    assert len(E) and all(px.index[d].toordinal() > day for d in E.day)


def test_report_and_map(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data, links, ids, ind, months = shaky(0.7)
    T = sales.Table(data, links, ids, ind, months, 3)
    px, l2, i2, dollars = stocks()
    R, K, E = risk.run(
        T,
        data,
        dict(all=set(ids), new=set(ids[::2]), old=set(ids[1::2]), gone=set(ids[:5])),
        px,
        l2,
        i2,
        dollars,
    )
    text = Path("risk.md").read_text()
    assert (
        text.count("**yes**") == 2
        and "Whose sales collapse?" in text
        and "too few" in text
        and "nan" not in text
        and "—" not in text
    )
    D = dict(
        reports=[
            dict(filer="S1", filed=str(pd.Timestamp.today().date()), accession="a1"),
            dict(filer="S1", filed="2019-01-01", accession="a0"),
        ],
        report=np.array([0, 0, 1]),
        company=["C1", "C2", "C3"],
        text=np.array([0, 1, 0]),
        texts=[("", "", "Our customers include C1."), ("", "", "We buy from C2.")],
    )
    S = np.array([[0, 0.5, -1], [0, -1, 0.4], [0, 0.9, -1.0]])
    names = SimpleNamespace(symbol={"C1": ("One", "ONE")}, cik={})
    out = risk.export(
        dict(
            names=names, industry={"C1": "35"}, jobs=[(dict(accession="a1", url="u1"), "S1", "S")]
        ),
        D,
        S,
        data,
    )
    back = json.loads(gzip.decompress(Path("map_all.json.gz").read_bytes()))
    assert (
        back == out
        and [(l["supplier"], l["customer"]) for l in back["links"]] == [("C2", "S1"), ("S1", "C1")]
        and back["links"][1]["report"] == "u1"
        and back["companies"]["C1"]
        == dict(name="One", industry="35", sales=back["companies"]["C1"]["sales"])
    )
