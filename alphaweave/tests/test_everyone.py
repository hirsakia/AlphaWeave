"""Every company, also those that are gone: on an invented SEC. Run with: python -m pytest -q"""

import gzip, json, sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import everyone, sales
from everyone import Everyone
from test_pipeline import world


def test_an_old_name_means_the_old_company():
    N = Everyone(
        [
            (1, "AMD", "Advanced Micro Devices Inc"),
            (2, "XYZ", "Block, Inc."),
            (3, "ELV", "Elevance Health, Inc."),
        ],
        [(743988, "XILINX INC", "2022-01-28"), (50, "BIG LOTS INC", "2024-06-01")],
        [(60, "Tiny Vanished Corp", "2020-05-01")],
        [(2, "Square, Inc."), (3, "ANTHEM, INC."), (1, "Global Corp")],
    )
    N.today = "2021-02-01"
    assert N.resolve("Xilinx")[0] == "CIK743988" and N.resolve("Xilinx, Inc.")[1] == "Xilinx"
    N.today = "2023-02-01"
    assert (
        N.resolve("Xilinx")[0] == "AMD"
        and N.resolve("Anthem, Inc.")[0] == "ELV"
        and N.resolve("Square, Inc.")[0] == "XYZ"
        and N.resolve("Big Lots")[0] == "CIK50"
    )
    assert (
        not N.resolve("Tiny Vanished")[2]
        and N.symbol["CIK60"][0] == "Tiny Vanished"
        and N.cik["CIK60"] == 60
        and not N.resolve("Global")[2]
    )


class Fake:
    """Six companies: a listed one, one that was bought, a bank, a small one, a parent and its part that file one report together."""

    def __init__(self, root):
        self.cache = root / "cache"

    def companies(self):
        return [
            (1, "AAA", "Alder Machines Inc"),
            (3, "BNK", "Birch Bank Corp"),
            (4, "SML", "Small Cedar Inc"),
            (5, "PAR", "Parent Dogwood Inc"),
        ]

    sold = {1: 9e8, 2: 7e8, 3: 5e9, 4: 1e6, 5: 3e9, 6: 1e9}
    title = {
        1: "Alder Machines Inc",
        2: "GONE ELM CORP",
        3: "Birch Bank Corp",
        4: "Small Cedar Inc",
        5: "Parent Dogwood Inc",
        6: "Part Dogwood LLC",
    }

    def json(self, name, url, days=7):
        if name.startswith("frame_"):
            _, tag, y = name.split("_")
            return (
                dict(
                    data=[
                        dict(cik=c, entityName=self.title[c], val=v if y == "2021" else v / 2)
                        for c, v in self.sold.items()
                        if (c != 2 or int(y) < 2022)
                    ]
                )
                if tag in ("Revenues", "SalesRevenueNet")
                else None
            )
        c = int(name[3:])
        new = (date.today() - timedelta(40)).isoformat()
        return dict(
            sic="6021" if c == 3 else "3570",
            formerNames=[dict(name="Old Alder Tools Inc", to="2019-01-01T00:00")] if c == 1 else [],
            filings=dict(
                recent=dict(
                    form=["10-Q", "10-K"],
                    filingDate=["2021-11-05" if c == 2 else new, "2021-02-20"],
                )
            ),
        )

    def annual_reports(self, c, n=2, since=""):
        return [
            dict(
                cik=c,
                accession={5: "joint", 6: "joint"}.get(c, f"a{c}"),
                form="10-K",
                filed="2021-02-20",
                period="2020-12-31",
                url=f"u{c}",
            ),
            dict(
                cik=c,
                accession=f"f{c}",
                form="20-F",
                filed="2020-02-20",
                period="2019-12-31",
                url="x",
            ),
        ]


def test_who_is_read(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    E = everyone.everybody(Fake(tmp_path))
    assert (
        {(j[0]["accession"], j[1]) for j in E["jobs"]}
        == {("a1", "AAA"), ("a2", "CIK2"), ("joint", "PAR")}
        and E["stopped"] == {"CIK2"}
        and E["ids"] == ["AAA", "CIK2", "CIK6", "PAR"]
    )  # no bank, no small one, one joint report
    N = E["names"]
    assert (
        N.resolve("Gone Elm")[0] == "CIK2"
        and N.resolve("Old Alder Tools")[0] == "AAA"
        and E["industry"]["AAA"] == "35"
    )
    monkeypatch.setattr(everyone, "universe", None)
    assert len(everyone.everybody(Fake(tmp_path))["jobs"]) == 3  # looked up only once


def test_downloads_keep_text_tags_and_numbers(tmp_path, monkeypatch):
    html = '<html><body><xbrli:context id="c1"><xbrli:entity><xbrldi:explicitMember dimension="srt:MajorCustomersAxis">x:AlderMachinesMember</xbrldi:explicitMember></xbrli:entity></xbrli:context><p>Sales to Alder Machines accounted for <ix:nonFraction name="us-gaap:ConcentrationRiskPercentage" contextRef="c1" scale="-2">22</ix:nonFraction>% of our net sales.</p></body></html>'

    class R:
        content = html.encode()

        def json(self):
            return dict(facts={})

    class S:
        cache = tmp_path / "cache"

        def __init__(self, *a):
            pass

        def get(self, url):
            if url == "bad":
                raise RuntimeError("no answer")
            return R()

    (tmp_path / "cache/text").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(everyone, "Sec", S)
    jobs = [(dict(accession=a, url=u), "CIK9", "Nine") for a, u in (("r1", "good"), ("r2", "bad"))]
    E = dict(jobs=jobs, ids=["AAA"], names=Everyone([(1, "AAA", "Alder Machines Inc")], []))
    everyone.fetch(S(), "a@b", E, helpers=2)
    assert (
        "accounted for 22% of our net sales"
        in gzip.decompress((tmp_path / "cache/text/r1.gz").read_bytes()).decode()
        and not (tmp_path / "cache/text/r2.gz").exists()
        and (tmp_path / "data/facts/1.json.gz").exists()
    )
    assert everyone.tagged(S(), E, set()) == ({"r1"}, {("CIK9", "AAA")}) and everyone.tagged(
        S(), E, {"CIK9"}
    ) == (set(), set())


def test_months():
    m = [date.fromordinal(x) for x in everyone.months()]
    assert (
        m[:3] == [date(2017, 1, 31), date(2017, 2, 28), date(2017, 3, 31)]
        and date(2019, 12, 31) in m
        and m[-1] == date.today()
        and len(set(m)) == len(m)
        and all((d + timedelta(1)).day == 1 for d in m[:-1])
    )


def test_new_suppliers_are_judged_alone():
    data, links, ids, ind, months = world(1.0, n_s=150, n_c=50, years=7)
    S = [i for i in ids if i[0] != "C"]
    half = set(S[::2])
    T = sales.Table(data, links, ids, ind, months, 5)
    F = sales.forecasts(T)
    a, b = everyone.line(T, F, half), everyone.line(T, F, set(ids))
    assert (
        a["suppliers"] == 75
        and b["suppliers"] == 150
        and a["real"][1] > 0
        and a["gap"][1] > 0
        and a["full"] < a["plain"]
        and everyone.line(T, F, set(S[:10])) is None
    )
    rng = np.random.default_rng(0)
    C = [i for i in ids if i[0] == "C"]
    wrong = {k: str(rng.choice(C)) for k in {l[1:3] for l in links}}
    T = sales.Table(data, [(l[0], l[1], wrong[l[1:3]], l[3]) for l in links], ids, ind, months, 5)
    assert not everyone.line(T, sales.forecasts(T), half)["real"][1] > 0
