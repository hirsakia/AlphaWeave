"""Does the AI matter, and does the market already know? On invented companies where the answer is known. Run with: python -m pytest -q"""

import gzip, sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import pipeline, proof, sales
from test_pipeline import world


def test_a_better_map_gives_a_better_signal():
    data, links, ids, ind, months = world(1.0, n_s=150, n_c=50, years=7)
    rng = np.random.default_rng(0)
    C = [i for i in ids if i[0] == "C"]
    keep = {k: rng.random() < 0.3 for k in {l[1:3] for l in links}}
    wrong = {k: str(rng.choice(C)) for k in keep}
    M = {
        proof.OURS: links,
        "a third": [l for l in links if keep[l[1:3]]],
        "wrong ones": [(l[0], l[1], wrong[l[1:3]], l[3]) for l in links],
        "none": [],
    }
    R, n, k = proof.compare(M, data, ids, ind, months)
    assert (
        k == 150
        and R[proof.OURS]["forecasts"] == n > R["a third"]["forecasts"] > 0
        and R["none"]["forecasts"] == 0
        and R["none"]["own"] is None
    )
    assert (
        R[proof.OURS]["all"][1] > 0
        and R["wrong ones"]["ours"][1] > 0
        and R["a third"]["ours"][0] > 0
        and R[proof.OURS]["all"][0] > R["a third"]["all"][0]
        and not R["wrong ones"]["all"][1] > 0
    )


def invented(kind, seed=0):
    """report: the market learns about the customers' news only when the supplier reports. earlier: it knew before our forecast. In both cases the stock moves on the report with what the market did not expect."""
    data, links, ids, ind, _ = world(1.0, n_s=150, n_c=50, years=7, seed=seed)
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2016-01-04", "2026-01-30")
    R = rng.normal(0, 0.012, (len(days), len(ids) + 1))
    O = np.array([d.toordinal() for d in days])
    px = lambda: pd.DataFrame(100 * np.exp(np.cumsum(R, 0)), days, ["SPY", *ids])
    M = pipeline.Market(px())
    T = sales.Table(
        data, links, ids, ind, [days[i].toordinal() for i in M.ends] + [days[-1].toordinal() + 1], 3
    )
    F = sales.forecasts(T)
    told = {}
    for i in np.flatnonzero(T.last.astype(bool) & np.isfinite(F[sales.SPEND])):
        r = int(T.told[i]) - 6
        told.setdefault(ids[T.who[i]], []).append(r)
        d = int(np.searchsorted(O, r))
        push = (F[sales.SPEND] - F[sales.PLAIN])[i]
        E = T.sales.end[T.who[i]]
        know = int(
            np.searchsorted(O, E[np.searchsorted(E, T.end[i]) + 1] + 3)
        )  # just after the quarter ended, before any forecast that counts
        if d < len(O):
            R[d, T.who[i] + 1] += 0.5 * (
                T.y[i] - F[sales.PLAIN if kind == "report" else sales.SPEND][i]
            )
            R[know, T.who[i] + 1] += 0.5 * push * (kind == "earlier")
    return T, F, px(), {k: sorted(v) for k, v in told.items()}


@pytest.mark.parametrize("kind", ["report", "earlier"])
def test_the_stock_on_the_day_of_the_report(kind):
    T, F, px, told = invented(kind)
    D = proof.report_days(T, F, px, told)
    assert D["n"] > 2000 and D["suppliers"] == 150 and D["real"][0][1] > 0  # the control works
    if kind == "report":
        assert D["ours"][0][1] > 0 and D["gap"][0][1] > 0
    if kind == "earlier":  # news that the market had before the forecast earns nothing afterwards
        assert not D["ours"][0][1] > 0 and not D["ours"][1][1] > 0
    k, q, jump, before = proof.events(T, F, px, told)
    O = np.array([d.toordinal() for d in px.index])
    for i in k[::50]:  # the forecast is older than the move, with a day to buy in between
        r = next(x for x in told[T.ids[T.who[i]]] if x > T.m[T.month[i]])
        assert np.searchsorted(O, T.m[T.month[i]]) + 1 <= np.searchsorted(O, r) - 1


def test_maps_and_keyword_search(tmp_path):
    from names import Companies

    names = Companies(
        [
            (1, "TINY", "Tiny Parts Inc"),
            (2, "AAPL", "Apple Inc"),
            (3, "WMT", "Walmart Inc"),
            (4, "INTC", "Intel Corp"),
        ]
    )
    (tmp_path / "text").mkdir()
    rep = dict(cik=1, accession="a1", form="10-K", filed="2024-02-01", period="2023-12-31", url="u")
    lines = [
        "Sales to Walmart accounted for 22% of our net sales, and Walmart is our largest customer.",
        "We purchase components from Intel and other suppliers for our products.",
    ]
    (tmp_path / "text" / "a1.gz").write_bytes(gzip.compress("\n".join(lines).encode()))

    class Sec:
        cache = tmp_path

        def annual_reports(self, cik, n, since):
            return [rep] if cik == 1 else []

        def text(self, f):
            return (
                gzip.decompress((tmp_path / "text" / f"{f['accession']}.gz").read_bytes())
                .decode()
                .split("\n")
            )

    e = lambda c, p, s: dict(
        how="model",
        p=p,
        filer="TINY",
        supplier="TINY",
        supplier_name="Tiny Parts",
        customer=c,
        customer_name=c,
        accession="a1",
        filed="2024-02-01",
        share=None,
        before="",
        sentence=s,
        what="",
        url="u",
    )
    first = [e("WMT", 0.2, lines[0]), e("INTC", 0.9, "Intel is a customer of ours.")]
    checked = [
        dict(supplier="TINY", customer="WMT", p=0.97, back=None),
        dict(supplier="TINY", customer="INTC", p=0.04, back=None),
    ]
    W = proof.keyword_links(first, names, Sec())
    assert {(x["supplier"], x["customer"]) for x in W} == {("TINY", "WMT")}
    M = proof.maps(
        first, checked, {"a1": [["customer", "AAPL", 0.3], ["lender", "INTC", None]]}, names, W
    )
    to = lambda k: {l[2] for l in M[k]}
    assert (
        to(proof.TAGS) == {"AAPL"}
        and to(proof.WORDS) == {"WMT"}
        and to(proof.FIRST) == {"INTC"}
        and to(proof.SECOND) == {"WMT"}
        and to(proof.OURS) == {"WMT", "AAPL"}
        and to(proof.BACK) == {"WMT"}
        and to(proof.OUT) == {"INTC"}
    )


def test_report_days_from_the_sec():
    class Sec:
        def json(self, name, url, days=7):
            new = dict(
                form=["8-K", "10-Q", "8-K", "8-K/A"],
                items=["2.02,9.01", "", "5.02", "2.02"],
                filingDate=["2024-05-02", "2024-05-06", "2024-05-08", "2024-05-09"],
            )
            return (
                dict(
                    filings=dict(
                        recent=new,
                        files=[
                            dict(name="CIK1-submissions-001.json", filingTo="2023-12-31"),
                            dict(name="CIK1-submissions-002.json", filingTo="2010-12-31"),
                        ],
                    )
                )
                if name.startswith("sub")
                else dict(form=["8-K"], items=["2.02"], filingDate=["2019-02-01"])
            )

    assert proof.releases(Sec(), 1) == [
        sales.day(d) for d in ("2019-02-01", "2024-05-02", "2024-05-09")
    ]
