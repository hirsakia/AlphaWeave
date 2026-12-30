"""Run with: python -m pytest -q      (no internet, no GPU; the filings below are invented)"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import links as L
from follow import alerts, gate, surprises
from names import Companies
from research import wilson
from sec import paragraphs
from weave import best, current, rank

C = Companies(
    [
        (1, "BIG", "BIGCHIP CORP"),
        (2, "MEM", "Memora Technology Inc"),
        (3, "TOOL", "TOOLWORKS HOLDINGS LTD /DE/"),
        (4, "DRV", "Drive Shack Inc"),
        (5, "TSM", "Taiwan Semiconductor Manufacturing Co Ltd"),
    ]
)


def link(s, c, filer=None, filed="2026-02-01", p=0.9, what="", sole=False):
    return dict(
        supplier=s,
        supplier_name=s,
        customer=c,
        customer_name=c,
        what=what,
        share=None,
        sole=sole,
        how="model",
        filer=filer or c,
        filed=filed,
        period="",
        url="",
        accession=f"{filer or c}{filed}",
        heading="",
        sentence="",
        before="",
        written=s,
        p=p,
    )


def test_filing_text_keeps_paragraphs_and_joins_page_breaks():
    html = (
        "<html><body><div style='display:none'>hidden</div><div><span>We buy memory from Memora Technology, Inc. and we expect that this will</span></div><div>27</div>"
        "<div>continue for years.</div><table><tr><td>Sales</td><td>$</td><td>12</td></tr></table></body></html>"
    )
    assert paragraphs(html) == [
        "We buy memory from Memora Technology, Inc. and we expect that this will continue for years.",
        "Sales | $ | 12",
    ]


def test_names():
    assert (
        C.resolve("Memora")[0] == "MEM"
        and C.resolve("Memora Technology, Inc.")[0] == "MEM"
        and C.resolve("ToolWorks Ltd.")[0] == "TOOL"
    )
    assert C.resolve("Drive")[2] == ""  # not Drive Shack
    assert C.resolve("Taiwan Semiconductor Manufacturing Company Limited, or TSMC")[0] == "TSM"
    assert C.resolve("Samsung")[0] == C.resolve("Samsung Electronics Co., Ltd.")[0]


def test_only_what_the_text_says_survives():
    p = dict(
        heading="Manufacturing",
        before="",
        sentence="We purchase memory from Memora Technology, Inc. and Samsung.",
    )
    said = L.parse(
        'Sure! [{"company": "Memora Technology, Inc.", "role": "supplier", "what": "memory"}, {"company": "Samsung", "role": "supplier", "what": "rocket engines"}, '
        '{"company": "Invented Corp", "role": "supplier", "what": "memory"}, {"company": "BigChip", "role": "supplier", "what": ""}]'
    )
    got = L.checked(said, p, "BIG", C)
    assert [(g["id"], g["what"]) for g in got] == [
        ("MEM", "memory"),
        ("Samsung Electronics", ""),
    ]  # invented company gone, invented product blanked


def test_cut_off_answer_is_still_read():
    assert (
        len(L.parse('[{"company": "A", "role": "supplier", "what": "x"}, {"company": "B", "ro'))
        == 1
    )


def test_hidden_supplier_needs_two_of_the_suppliers():
    E = [
        link("MEM", "BIG", what="memory"),
        link("TSM", "BIG", what="wafers", sole=True),
        link("TOOL", "MEM"),
        link("TOOL", "TSM"),
        link("DRV", "MEM"),
    ]
    R = {r["id"]: r for r in rank(E, "BIG")}
    assert (
        set(R) == {"MEM", "TSM", "TOOL"}
        and R["TOOL"]["behind"] == ["MEM", "TSM"]
        and not R["TOOL"]["named"]
    )
    assert rank(E, "BIG")[0]["id"] == "TSM"


def test_only_the_newest_report_counts_and_weak_links_do_not():
    E = [
        link("MEM", "BIG", filed="2025-02-01"),
        link("TSM", "BIG", filed="2026-02-01"),
        link("TOOL", "BIG", p=0.2),
    ]
    assert [e["supplier"] for e in best(current(E))] == ["TSM"]


def test_the_gate_uses_only_the_past_and_speaks_rarely():
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2023-01-02", periods=700)
    r = rng.standard_t(4, (700, 6)) * 0.01
    r[650, 1] = -0.25
    px = pd.DataFrame(100 * np.exp(r.cumsum(0)), days, ["SPY", *"ABCDE"])
    z = surprises(px)[1]
    cut = surprises(px.iloc[:600])[1]
    pd.testing.assert_frame_equal(
        z.iloc[:600], cut
    )  # later prices change nothing that was known earlier
    pd.testing.assert_frame_equal(gate(z).iloc[:600], gate(cut))
    A = alerts(px, last=250)
    assert any(s == "A" and d == days[650] for d, s, *_ in A) and len(A) / 5 < 6


def test_interval():
    p, lo, hi = wilson(90, 100)
    assert p == 0.9 and 0.82 < lo < 0.83 and 0.94 < hi < 0.95


def test_lists_carry_their_opening_line_and_competitors_are_left_out():
    big = Companies(
        [
            (1, "MU", "MICRON TECHNOLOGY INC"),
            (2, "GLW", "CORNING INC /NY"),
            (3, "AMD", "ADVANCED MICRO DEVICES INC"),
            (4, "INTC", "INTEL CORP"),
            (5, "AVGO", "Broadcom Inc."),
            (6, "DELL", "Dell Technologies Inc."),
            (7, "ARW", "ARROW ELECTRONICS, INC."),
        ]
    )
    P = [
        "Manufacturing",
        "We buy memory from Micron Technology, Inc.",
        "Our main suppliers of glass include:",
        "\u2022Corning Incorporated, our supplier of display glass;",
        "Sales go through distributors such as Arrow Electronics, Inc.",
        "Our current competitors include:",
        "\u2022suppliers and licensors of hardware, such as Advanced Micro Devices, Inc. and Intel Corporation;",
        "After the list we again purchase wafers from Samsung Electronics Co., Ltd.",
        "Competition",
        "We compete with suppliers such as Broadcom Inc. in many markets.",
        "Customers",
        "Dell Technologies Inc. accounted for 12% of our revenue.",
    ]
    got = {p["sentence"]: p["before"] for p in L.passages(P, "Acme Devices", big)}
    text = " ".join(got)
    assert (
        "Micron" in text
        and "Corning" in text
        and "Samsung" in text
        and "Dell" in text
        and not any(w in text for w in ("suppliers and licensors", "We compete with"))
    )
    assert (
        next(b for s, b in got.items() if "Corning" in s) == "Our main suppliers of glass include:"
    )


def test_money_words_are_not_products():
    for w in (
        "net sales",
        "net revenue",
        "revenues",
        "our products",
        "products and services",
        "total net revenue",
        "product sales",
        "customers",
    ):
        assert L.VAGUE.fullmatch(w), w
    for w in (
        "memory",
        "semiconductor wafers",
        "memory interface chips",
        "cloud services",
        "display glass",
        "customer support software",
        "products for aircraft",
    ):
        assert not L.VAGUE.fullmatch(w), w


def test_a_marked_sheet_is_never_replaced(tmp_path, capsys):
    from research import score_sheet, write_sheet

    p = str(tmp_path / "label_me.csv")
    E = [dict(link(f"S{i}", "BIG"), sentence=f"sentence {i}") for i in range(8)]
    assert write_sheet(E, p) == 8
    a = open(p, encoding="utf-8-sig").read()
    write_sheet(E[:5], p)
    assert open(p, encoding="utf-8-sig").read() != a  # no marks yet: replaced
    d = pd.read_csv(p, encoding="utf-8-sig").astype({"correct (y/n)": object})
    d.loc[0, "correct (y/n)"] = "y"
    d.loc[1, "correct (y/n)"] = "n"
    d.to_csv(p, index=False)
    b = open(p).read()
    assert write_sheet(E, p) == 5 and open(p).read() == b
    capsys.readouterr()
    score_sheet(p)
    assert "2 of 5 marked" in capsys.readouterr().out


# ---------------------------------------------------------------- the evidence check (RAG)
def test_similar_names_and_places_are_not_companies():
    D = Companies(
        [
            (1, "GHC", "Graham Holdings Co"),
            (2, "GPJA", "GEORGIA POWER CO"),
            (3, "DOW", "DOW INC."),
            (4, "AVGO", "Broadcom Inc."),
        ]
    )
    assert (
        D.resolve("Graham Packaging")[2] == "" and D.resolve("Graham Holdings Company")[0] == "GHC"
    )
    assert D.resolve("Georgia")[2] == "" and D.resolve("Georgia Power")[0] == "GPJA"
    assert D.resolve("DoW")[2] == "" and D.resolve("Dow")[0] == "DOW"
    assert D.resolve("Broadcom Semiconductor")[0] == "AVGO" and D.resolve("Acme Limited (Taiwan)")[
        1
    ].startswith("Acme")


class Words:
    """Stands in for the two search models: meaning is shared words."""

    def embed(self, texts, query=False):
        from evidence import words

        out = np.zeros((len(texts), 256))
        for i, t in enumerate(texts):
            for w in words(t):
                out[i, sum(map(ord, w)) % 256] += 1
        return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)

    def rerank(self, query, texts):
        from evidence import words

        return np.array([len(set(words(query)) & set(words(t))) for t in texts])

    def close(self):
        pass


REPORT = [
    "Liquidity",
    "In 2024 we signed a credit agreement with Memora Bank for a term loan of $50 million that ends in 2029, and we pay interest on it every quarter of the year at a floating rate.",
    "Suppliers",
    "We buy all of our memory chips from Toolworks under a contract that runs until 2030, and we do not have a second source for these chips at this time or a plan to find one.",
]
FILLED = REPORT + [
    (
        f"Note {i}"
        if j == 0
        else f"This paragraph number {i} talks about leases, taxes, pensions and other things that have nothing to do with the question, and it is here to make the report long enough."
    )
    for i in range(60)
    for j in (0, 1)
]


def test_search_finds_the_passage_and_never_shows_it_twice():
    from evidence import Report

    r = Report(
        FILLED + REPORT[2:], "BigChip", Words()
    )  # the supplier paragraph stands in the report twice
    hits = r.search("Who supplies memory chips under contract?", 3)
    assert (
        "Toolworks" in r.shown[hits[0]]
        and r.shown[hits[0]].startswith("[BigChip: Suppliers]")
        and sum("Toolworks" in r.shown[i] for i in hits) == 1
    )
    assert r.search("anything", 3, among=[]) == []


class Files:
    """Stands in for the SEC."""

    def __init__(self):
        self.asked = 0

    def text(self, filing):
        self.asked += 1
        return (
            FILLED
            if filing["accession"] == "a1"
            else [
                "Business",
                "Toolworks makes memory chips and sells them to computer makers. " * 4,
            ]
        )

    def annual_reports(self, cik, n):
        return [dict(accession=f"own{cik}", url="")]


def test_every_link_is_judged_with_evidence_in_both_orders(tmp_path):
    from evidence import LETTERS, review

    seen = []

    class Model:
        def choose(
            self, system, users, letters
        ):  # always says the first letter: a model that only looks at the position
            seen.extend(users)
            return [[1.0] + [0.0] * (len(letters) - 1) for _ in users]

    e = dict(
        link("TOOL", "BIG", filed="2026-02-01"),
        supplier_name="Toolworks",
        customer_name="BigChip",
        written="Toolworks",
        accession="a1",
        url="u",
        sentence=REPORT[3],
        what="memory chips",
    )
    sec = Files()
    out = review([dict(e)], sec, C, Words, Model, notes=tmp_path / "notes.json")[0]
    assert (
        out["found"] == 0.5 and out["again"]
    )  # half for "supplies", half for the last option: the position alone decides nothing
    assert (
        any("no second" in u or "do not have a second source" in u for u in seen)
        and "Toolworks makes memory chips" in out["proof"]
        and all(u.count("\n" + c + ". ") == 1 for u in seen for c in LETTERS)
    )
    n = sec.asked
    review([dict(e)], sec, C, None, Model, notes=tmp_path / "notes.json")
    assert sec.asked == n  # a second start looks nothing up again


def test_marks_on_the_disputed_links_say_who_was_right(tmp_path, monkeypatch, capsys):
    import csv
    import marking

    monkeypatch.chdir(tmp_path)
    S = []
    for i in range(
        60
    ):  # RAG turns 20 links down: 15 of them are wrong indeed. All others are right.
        S.append(
            dict(
                n=i,
                model=True,
                link=dict(
                    link("TOOL", "BIG"),
                    p=0.9,
                    alone=0.9,
                    found=0.1 if i < 20 else 0.9,
                    verdict="only money" if i < 20 else "supplies",
                    proof="- text",
                    sentence="s",
                    url="u",
                ),
            )
        )
    need, more = marking.choose(S)
    assert sorted(r["n"] for r in need) == list(range(20)) and len(more) == marking.EXTRA
    page = marking.write_page(S) and Path("mark_these.html").read_text()
    assert "only money" not in page and "__" not in page.split("<script>")[1][:40]
    with open("marks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "correct (y/n)", "claim"])
        [w.writerow([r["n"], "n" if r["n"] < 15 else "y", ""]) for r in need + more]
    capsys.readouterr()
    marking.result(S)
    said = capsys.readouterr().out
    assert (
        "RAG was right on 15, the first reader on 5" in said
        and "+17 more right" in said
        and "right now 75%" in said
        and "it would be 100%" in said
    )
    assert Path("mistakes.md").read_text().count("## ") == 5


# ---------------------------------------------------------------- the investor
def market(effect, seed=1, years=6, n_c=40, n_s=120):
    """A made-up market. effect: how much of its customers' last month a supplier's stock makes up for this month."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2018-01-01", periods=252 * years)
    T = len(days)
    m = rng.normal(0.0004, 0.01, T)
    e = rng.normal(0, 0.015, (T, n_c + n_s))
    mine = [rng.choice(n_c, 2, replace=False) for _ in range(n_s)]
    r = m[:, None] + e
    k = days.to_period("M").astype("int64").values
    k = k - k[0]
    for j in range(1, k[-1] + 1):
        for s in range(n_s):
            r[k == j, n_c + s] += effect * e[k == j - 1][:, mine[s]].sum(0).mean() / (k == j).sum()
    px = pd.DataFrame(
        100 * np.exp(np.column_stack([m, r]).cumsum(0)),
        days,
        ["SPY"] + [f"C{i}" for i in range(n_c)] + [f"S{i}" for i in range(n_s)],
    )
    return [
        dict(link(f"S{s}", f"C{c}", filed=f"{y}-02-10", filer=f"S{s}"), url="", accession=f"{s}{y}")
        for y in range(2017, 2018 + years)
        for s in range(n_s)
        for c in mine[s]
    ], px


def test_investor_finds_a_planted_effect_and_only_then():
    import invest as I

    E, px = market(0.4)
    b = I.backtest(E, px, {}, tries=10)
    assert b["edge"][1] > 0.05 and b["swap"] > 0.05 and b["luck"] <= 0.1
    E, px = market(0)
    b = I.backtest(E, px, {}, tries=10)
    assert b["edge"][1] < 0.02 and b["edge"][2] > -0.12
    r = b["rows"]["S&P 500"]["curve"]
    assert (
        abs(r.iloc[-1] / r.iloc[0] - px["SPY"][r.index[-1]] / px["SPY"][r.index[0]] * 0.999) < 0.002
    )


def test_investor_never_looks_ahead():
    import invest as I

    E, px = market(0.4)
    M = I.Market(px)
    a = M.run(I.links_at(E, px, M.ends[: len(M.H)]))[0]
    k = 30
    day = px.index[M.ends[k]]
    q = px.copy()
    q.loc[q.index > day] *= np.random.default_rng(0).lognormal(0, 0.5, q.loc[q.index > day].shape)
    F = [e if pd.Timestamp(e["filed"]) <= day else dict(e, customer="C0") for e in E]
    N = I.Market(q)
    b = N.run(I.links_at(F, q, N.ends[: len(N.H)]))[0]
    assert (
        all(np.array_equal(x, y) for x, y in zip(a[: k + 1], b[: k + 1]))
        and not all(np.array_equal(x, y) for x, y in zip(a[k + 1 :], b[k + 1 :]))
        and M.buy[k] == M.ends[k] + 1
    )


def test_record_is_written_once_a_month_and_counted_from_the_next_day(tmp_path, monkeypatch):
    import invest as I

    monkeypatch.chdir(tmp_path)
    E, px = market(0)
    one = [dict(id="S1"), dict(id="S2")]
    R = I.keep_record(one, ["S1", "S2", "S3"], px.index[100])
    R = I.keep_record([dict(id="S3")], ["S1"], px.index[105])
    assert len(R) == 1 and R[0]["buy"] == ["S1", "S2"]
    assert I.live(R, px.iloc[:102]) is None
    got = I.live(R, px.iloc[:140])["rise"]
    want = (px.iloc[139][["S1", "S2"]] / px.iloc[101][["S1", "S2"]] - 1).mean()
    assert abs((1 + got) - (1 - I.COST) * (1 + want)) < 1e-9


# ---------------------------------------------------------------- the companies' own tags
def test_tags_name_customers_suppliers_and_the_group():
    from tags import bare, read_tags

    c = (
        lambda i, *m: f'<xbrli:context id="{i}"><xbrli:entity><xbrli:segment>'
        + "".join(
            f'<xbrldi:explicitMember dimension="{a}">{b}</xbrldi:explicitMember>' for a, b in m
        )
        + "</xbrli:segment></xbrli:entity></xbrli:context>"
    )
    h = (
        c(
            "a",
            ("srt:MajorCustomersAxis", "x:WalmartInc.AndItsAffiliatesMember"),
            ("us-gaap:ConcentrationRiskByTypeAxis", "us-gaap:CustomerConcentrationRiskMember"),
        )
        + c(
            "b",
            ("srt:MajorCustomersAxis", "x:ToolworksMember"),
            ("us-gaap:ConcentrationRiskByTypeAxis", "us-gaap:SupplierConcentrationRiskMember"),
        )
        + c("d", ("us-gaap:BusinessAcquisitionAxis", "x:HessCorporationMember"))
        + c("e", ("us-gaap:DebtInstrumentAxis", "x:SomeNotesMember"))
        + '<ix:nonFraction name="us-gaap:ConcentrationRiskPercentage" contextRef="a" scale="-2" format="x">16</ix:nonFraction><ix:nonFraction name="us-gaap:Revenues" contextRef="b">5</ix:nonFraction>'
    )
    assert read_tags(h) == {
        ("customer", "walmart"): 0.16,
        ("supplier", "toolworks"): None,
        ("same group", "hess"): None,
    }
    assert bare("x:McKessonCorporationMember") == bare("McKesson Corp.") == "mckesson"


# ---------------------------------------------------------------- the new check
class Answers:
    """Stands in for the language model. table: what it says about a claim, as (fast, after thinking); each is the letter position of its answer."""

    def __init__(self, table):
        self.table, self.thought = table, 0

    def choose(self, system, users, letters, thoughts=None):
        import re

        out = []
        for u in users:
            want = next(v for k, v in self.table.items() if f"Claim: {k}." in u)[
                1 if thoughts else 0
            ]
            lines = re.findall(r"^([A-H])\. (.+)$", u, re.M)
            first = "makes, sells or provides" in lines[0][1]
            p = [0.01] * 8
            p[want if first else 7 - want] = 0.93
            out.append(p)
        return out

    def think(self, system, users, **k):
        self.thought += len(users)
        return ["..."] * len(users)


def pair(s, c, **k):
    e = dict(
        link(s, c, filed="2026-02-01"),
        supplier_name=s.title(),
        customer_name=c.title(),
        written=c.title(),
        accession="a1",
        url="u",
        sentence=REPORT[3],
        what="net sales",
    )
    e.update(k)
    return e


def test_new_check_brings_back_what_the_first_threw_away_and_turns_links_round(tmp_path):
    import verify as V

    E = [
        pair("BIG", "SHOP", p=0.0),
        pair("BANK", "BIG", p=0.9, filer="BIG", what="loans"),
        pair("MINE", "BIG", p=0.8, filer="BIG", what="ore"),
        pair("BIG", "SHOP", p=0.0, filed="2024-02-01", accession="a0"),
    ]
    M = Answers(
        {
            "Big supplies Shop": (0, 0),
            "Bank supplies Big": (1, 1),
            "Mine supplies Big": (5, 5),
            "Big supplies Mine": (0, 0),
        }
    )
    V.work(E, Files(), C, Words, lambda: M, folder=tmp_path, chunk=2)
    R = V.load(tmp_path)
    assert len(R) == 3 and M.thought > 0
    out = V.apply(E, R)
    kept = {(e["supplier"], e["customer"], e["filed"][:4]) for e in out if e["p"] >= 0.5}
    assert kept == {
        ("BIG", "SHOP", "2026"),
        ("BIG", "SHOP", "2024"),
        ("BIG", "MINE", "2026"),
    }  # the pair counts in both years; the bank is gone; the mine is a customer
    assert (
        next(e for e in out if e["customer"] == "SHOP")["what"] == ""
    )  # "net sales" is not a product
    before = M.thought
    V.work(E, None, C, None, None, folder=tmp_path, chunk=2)
    assert M.thought == before  # nothing left to do the second time


def test_two_workers_never_check_the_same_piece(tmp_path):
    import verify as V

    E = [pair("BIG", f"S{i}", p=0.9) for i in range(6)]
    M = Answers({f"Big supplies S{i}": (0, 0) for i in range(6)})
    (tmp_path / "1.lock").touch()
    V.work(E, Files(), C, Words, lambda: M, folder=tmp_path, chunk=2)
    assert sorted(f.name for f in tmp_path.glob("*.json")) == ["0.json", "2.json"]


def test_one_company_with_two_tickers_and_tagged_customers():
    import verify as V

    D = Companies(
        [
            (14, "BMY", "BRISTOL MYERS SQUIBB CO"),
            (14, "CELG-RI", "BRISTOL MYERS SQUIBB CO"),
            (5, "MCK", "MCKESSON CORP"),
        ]
    )
    E = V.Ids(D).tidy([pair("CELG-RI", "MCK", p=0.0, filer="CELG-RI")])
    assert E[0]["supplier"] == E[0]["filer"] == "BMY"
    out = V.apply(E, [], {"a1": [["customer", "MCK", 0.3], ["same group", "BMY", None]]}, D)
    new = [e for e in out if e["p"] == 1.0]
    assert len(new) == 1 and new[0]["share"] == 30 and "30%" in new[0]["sentence"]


def test_a_half_filled_last_day_is_left_out():
    import invest as I

    E, px = market(0)
    px = px.iloc[:200].copy()
    px.iloc[-1, :100] = np.nan
    assert I.whole_days(px).index[-1] == px.index[-2]
