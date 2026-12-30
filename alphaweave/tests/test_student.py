"""The small model on invented reports, with a tiny network that starts from nothing. Run with: python -m pytest -q"""

import gzip, hashlib, json, sqlite3, sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import links as L
import student
from names import Companies

SAY = {
    "customer": [
        "Sales to {c} accounted for 22% of our net sales in 2023.",
        "Our customer {c} represented 14% of revenue in our components business.",
        "Our largest customers include {c} and other manufacturers of components.",
    ],
    "supplier": [
        "We purchase wafers from {c} and depend on this supplier for our products.",
        "Our components are supplied by {c} under a long supply agreement.",
        "We rely on {c} as a vendor that manufactures parts for us.",
    ],
    "other": [
        "Our customers may instead purchase components that {c} manufactures and sells against us.",
        "Before joining us she managed purchasing for customers at {c} in Ohio for ten years.",
        "The customers of {c} are not related to our supply of components in any way.",
    ],
}
SYL = [
    "zor",
    "bex",
    "qui",
    "nel",
    "tav",
    "rok",
    "mib",
    "dax",
    "fel",
    "gur",
    "hop",
    "jin",
    "kav",
    "lum",
    "nox",
    "pel",
]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("student")
    mp = pytest.MonkeyPatch()
    mp.chdir(root)
    r = np.random.default_rng(0)
    words = sorted({(a + b + c).title() for a, b, c in r.choice(SYL, (400, 3))})[:120]
    names = Companies([(100 + i, f"T{i:03d}", f"{w} Corp") for i, w in enumerate(words)])
    ids = list(names.cik)
    F, C = ids[:60], ids[60:]
    (root / "data").mkdir()
    (root / "cache/text").mkdir(parents=True)
    db = sqlite3.connect(root / "data/answers.db")
    db.execute("create table a (k text primary key, v text)")
    reports, edges, checked, tags = {}, [], {}, {}
    for f in F:
        for y in (2021, 2022, 2023):
            acc = f"{f}-{y}"
            reports.setdefault(names.cik[f], []).append(
                dict(
                    cik=names.cik[f],
                    accession=acc,
                    form="10-K",
                    filed=f"{y}-02-20",
                    period="",
                    url="u",
                )
            )
            lines = []
            seen = {
                c: list(SAY)[int(hashlib.sha1((f + c).encode()).hexdigest(), 16) % 3]
                for c in r.choice(C, 6, replace=False)
            }
            tags[acc] = [
                ["customer", c, 0.2]
                for c, k in seen.items()
                if k == "customer" and r.random() < 0.5
            ]
            for c, k in seen.items():
                lines.append(SAY[k][r.integers(3)].format(c=names.symbol[c][0]))
            (root / f"cache/text/{acc}.gz").write_bytes(gzip.compress("\n".join(lines).encode()))
            if F.index(f) < 45:  # the LLM never read the reports of the last 15 companies
                me = names.symbol[f][0]
                for p in L.passages(lines, me, names):
                    c = next(c for c in seen if names.symbol[c][0] in p["sentence"])
                    k = seen[c]
                    db.execute(
                        "insert or replace into a values (?, ?)",
                        (
                            hashlib.sha1(
                                f"ask|Qwen/Qwen3-8B|{L.ASK.format(filer=me, **p)}".encode()
                            ).hexdigest(),
                            json.dumps(
                                json.dumps([dict(company=names.symbol[c][0], role=k, what="")])
                            ),
                        ),
                    )
                    if k != "other":
                        s, b = (f, c) if k == "customer" else (c, f)
                        edges.append(
                            dict(
                                how="model",
                                p=0.9,
                                supplier=s,
                                supplier_name=s,
                                customer=b,
                                customer_name=b,
                                filer=f,
                                accession=acc,
                                filed=f"{y}-02-20",
                                before="",
                                sentence=p["sentence"],
                                heading="",
                                what="",
                                share=None,
                            )
                        )
                        checked[(s, b)] = dict(supplier=s, customer=b, p=0.97, back=None)
            else:
                edges.append(
                    dict(
                        how="model",
                        p=0.1,
                        supplier=f,
                        supplier_name=f,
                        customer=C[0],
                        customer_name=C[0],
                        filer=f,
                        accession=acc,
                        filed=f"{y}-02-20",
                        before="",
                        sentence="x",
                        heading="",
                        what="",
                        share=None,
                    )
                )
    db.commit()
    db.close()

    class Sec:
        cache = root / "cache"

        def annual_reports(self, cik, n=2, since=""):
            return reports.get(cik, [])

        def text(self, f):
            return (
                gzip.decompress((root / f"cache/text/{f['accession']}.gz").read_bytes())
                .decode()
                .split("\n")
            )

    D = student.examples(edges, list(checked.values()), names, Sec())
    yield root, D, names, edges, list(checked.values()), tags, F, C
    mp.undo()


def tiny(root, D):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors, trainers
    from transformers import BertConfig, BertForSequenceClassification, PreTrainedTokenizerFast

    t = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    t.train_from_iterator(
        [" ".join(student.question(D, n)) for n in range(len(D["label"]))],
        trainers.WordPieceTrainer(
            vocab_size=600, special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]"]
        ),
    )
    t.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
    )
    f = PreTrainedTokenizerFast(
        tokenizer_object=t,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    )
    f.model_input_names = ["input_ids", "attention_mask"]
    f.save_pretrained(root / "tiny")
    BertForSequenceClassification(
        BertConfig(
            vocab_size=len(f),
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=128,
            max_position_embeddings=256,
            num_labels=3,
        )
    ).save_pretrained(root / "tiny")
    return str(root / "tiny")


def test_the_examples_carry_the_checked_answers(world):
    root, D, names, edges, checked, tags, F, C = world
    y, s = D["label"], D["said"]
    read = np.array([D["reports"][r]["read"] for r in D["report"]])
    assert (
        len(D["reports"]) == 180
        and (y[~read] == -1).all()
        and (s[~read] == -1).all()
        and (y[read] >= 0).mean() > 0.95
        and {0, 1, 2} <= set(y)
    )
    for n in np.flatnonzero(y >= 0)[::37]:
        assert (
            D["texts"][D["text"][n]][2].count(D["written"][n])
            and ("[[ " + D["written"][n] + " ]]") in student.question(D, n)[1]
        )
    # turned round, thrown out, and right but standing elsewhere
    d = dict(
        reports=[dict(filer="F")],
        report=[0] * 4,
        company=["A", "B", "C", "A"],
        said=np.array([1, 1, 1, 0]),
    )
    assert list(
        student.teach(
            d,
            [
                dict(supplier="F", customer="A", p=0.9, back=None),
                dict(supplier="F", customer="B", p=0.1, back=0.8),
                dict(supplier="F", customer="C", p=0.2, back=None),
            ],
        )
    ) == [1, 2, 0, -1]


def test_no_network_sees_the_companies_that_it_reads(world):
    _, D, *_ = world
    who = lambda rows: {D["reports"][D["report"][n]]["filer"] for n in rows}
    seen = []
    for k in range(student.FOLDS):
        learn, held, new = student.split(D, k)
        assert not who(learn) & who(new) and not who(held) & who(new) and not who(learn) & who(held)
        seen.append(new)
    assert np.array_equal(np.sort(np.concatenate(seen)), np.arange(len(D["label"])))


def test_the_threshold_lies_between_right_and_wrong():
    D = dict(
        reports=[dict(filer="F")],
        report=[0] * 5,
        company=list("ABCDE"),
        label=np.array([1, 1, 0, 0, 1]),
    )
    P = np.array([[0.01, 0.99, 0], [0.05, 0.95, 0], [0.7, 0.3, 0], [0.9, 0.1, 0], [0.2, 0.8, 0]])
    cut = student.threshold(D, np.arange(5), P)
    assert 0.5 < cut < 0.65 and list(student.margin(P[:, 1], cut) >= 0) == [
        True,
        True,
        False,
        False,
        True,
    ]


def test_long_sentences_keep_the_company():
    s = "Our customers include " + ", ".join(f"Company{i}" for i in range(300)) + " and others."
    D = dict(
        texts=[("Customers", "", s)],
        text=[0],
        written=["Company250"],
        report=[0],
        reports=[dict(name="Us")],
        show={"X": "Company250 Inc"},
        company=["X"],
    )
    q = student.question(D, 0)[1]
    assert (
        "[[ Company250 ]]" in q
        and q.startswith("Customers.  Our customers include")
        and len(q.split()) < 125
    )


def test_it_learns_reads_and_is_judged(world, monkeypatch):
    root, D, names, edges, checked, tags, F, C = world
    monkeypatch.setattr(student, "RATE", 2e-3)
    monkeypatch.setattr(student, "EPOCHS", 25)
    monkeypatch.setattr(student, "SEEDS", 1)
    monkeypatch.setattr(student, "HELD", 4)
    (root / "data/student").mkdir(exist_ok=True)
    base = tiny(root, D)
    student.work(D, base, seeds=1)
    done = sorted((root / "data/student").glob("read_*.npz"))
    assert len(done) == student.FOLDS and not list((root / "data/student").glob("*.lock"))
    t = [f.stat().st_mtime_ns for f in done]
    student.work(D, base, seeds=1)
    assert t == [f.stat().st_mtime_ns for f in done]  # nothing is done twice
    small, sec = student.answers(D, 1)
    truth = {k: v for v, S in SAY.items() for k in S}
    P = small[0]
    label = np.array(
        [
            {"customer": 1, "supplier": 2, "other": 0}[
                next(
                    v
                    for v, S in SAY.items()
                    if any(set(x.format(c="").split()) <= set(D["texts"][t][2].split()) for x in S)
                )
            ]
            for t in D["text"]
        ]
    )
    assert (
        np.where(P[:, 1:].max(1) < 0, 0, 1 + P[:, 1:].argmax(1)) == label
    ).mean() > 0.9  # also for companies that no network had seen, and for reports that the LLM never read
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2019-01-01", "2025-01-31")
    px = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.01, (len(days), len(F) + 1)), 0)), days, ["SPY", *F]
    )
    ends = [d.toordinal() - 1 for d in pd.date_range("2016-01-01", "2025-01-01", freq="QS")]

    def sales_(i):
        a = list(2e7 * np.exp(rng.normal(0, 0.1, len(ends))))
        q = [
            (e, e + int(rng.integers(25, 45)), a[t], a[t - 4]) for t, e in enumerate(ends) if t >= 4
        ]
        return dict(sales=q, spend=q)

    W, key, rows = student.run(
        D,
        edges,
        checked,
        tags,
        names,
        1,
        data={i: sales_(i) for i in F + C},
        industry={i: str(i[-1]) for i in F + C},
        px=px,
        ours=[],
    )
    text = (root / "student.md").read_text()
    f = {w: student.found(S, W[student.WORDS], key)[0] for w, S in W.items()}
    right = {(e["supplier"], e["customer"]) for e in edges if e["p"] > 0.5}
    good = lambda S: np.mean([k in right for k in S])
    assert (
        key
        and f[student.LARGE] == 1
        and f[student.SMALL] > 0.9
        and good(W[student.SMALL]) > 0.9 > good(W[student.WORDS])
        and "nan" not in text
        and len(rows) == 4
    )
    G, K = json.loads((root / "data/student/grade_me.json").read_text()), json.loads(
        (root / "data/student/grade_key.json").read_text()
    )
    assert len(G) == len(K) and set(K.values()) == set(W) and not any(w in json.dumps(G) for w in W)
