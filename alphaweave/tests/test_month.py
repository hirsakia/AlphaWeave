"""The monthly run: only what is new is read and checked, and the models learn anew. Run with: python -m pytest -q"""

import json, os, subprocess, sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(Path(__file__).resolve().parent)]
import alphaweave, assess, sales, verify
from test_pipeline import world


def edge(s, c, a="1", filed="2025-02-01"):
    return dict(
        how="model",
        p=0.9,
        filer=s,
        supplier=s,
        supplier_name=s,
        customer=c,
        customer_name=c,
        accession=a,
        filed=filed,
        sentence="Our customers include them.",
        what="",
        share=None,
    )


def test_a_later_run_checks_only_new_pairs(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(verify, "Evidence", lambda *a, **k: None)
    monkeypatch.setattr(
        verify,
        "check",
        lambda E, book, reader: [
            asked.append((e["supplier"], e["customer"]))
            or dict(supplier=e["supplier"], customer=e["customer"], p=0.9, way="fast", back=None)
            for e in E
        ],
    )
    first = [edge(f"S{i:02d}", "C") for i in range(0, 20, 2)]
    run = lambda E, **k: verify.work(
        E, None, None, lambda: None, lambda: None, folder=tmp_path / "v", chunk=4, **k
    )
    run(first)
    assert len(asked) == 10 and len(verify.load(tmp_path / "v")) == 10
    later = first + [edge(f"S{i:02d}", "C", "2") for i in range(1, 20, 2)]
    asked.clear()
    run(later, new=True)  # the new ones lie between the old ones
    assert sorted(asked) == [(f"S{i:02d}", "C") for i in range(1, 20, 2)] and {
        r["supplier"] for r in verify.load(tmp_path / "v")
    } == {e["supplier"] for e in later}
    asked.clear()
    run(later, new=True)
    assert not asked


def test_update_reads_each_new_report_once(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data/map.json").write_text(json.dumps([edge("AAPL", "MSFT", "old-1")]))
    (tmp_path / "data/history.json").write_text("[]")
    read, loaded = [], []
    report = lambda i, a, d: dict(cik=i, accession=a, form="10-K", filed=d, period=d, url="u")
    newest = {1: "old-1", 2: "new-2"}

    class Fake(alphaweave.Sec):
        def __init__(self, *a, **k):
            pass

        def companies(self):
            return [
                (1, "AAPL", "Apple Inc"),
                (2, "MSFT", "Microsoft Corp"),
                (3, "TINY", "Tiny Parts Inc"),
            ]

        def annual_reports(self, cik, n=2, since=""):
            return [report(cik, newest[cik], "2027-02-01")] if cik in newest else []

    class Weave:
        def __init__(self, sec, names, reader):
            self.reader = reader

        def who_names(self, ids, limit=150, months=15):
            assert months == 2
            return [(report(3, "new-3", "2027-02-03"), "TINY", "Tiny Parts")]

        def read(self, jobs, rule=False):
            assert self.reader
            read.extend(j[0]["accession"] for j in jobs)
            return [
                edge(j[1], "AAPL", j[0]["accession"], j[0]["filed"]) for j in jobs if j[1] != "MSFT"
            ]

    import types

    monkeypatch.setattr(alphaweave, "Sec", Fake)
    monkeypatch.setattr(alphaweave, "Weave", Weave)
    monkeypatch.setitem(
        sys.modules, "reader", types.SimpleNamespace(Reader=lambda *a: loaded.append(1) or "model")
    )
    monkeypatch.setattr(sys, "argv", ["alphaweave.py", "update"])
    monkeypatch.setenv("SEC_CONTACT", "a@b")
    alphaweave.main()
    H = json.loads((tmp_path / "data/history.json").read_text())
    assert (
        sorted(read) == ["new-2", "new-3"]
        and [e["accession"] for e in H] == ["new-3"]
        and loaded == [1]
    )
    alphaweave.main()
    assert sorted(read) == ["new-2", "new-3"] and loaded == [
        1
    ]  # nothing new: the model is not even loaded
    newest[1] = "new-1"
    alphaweave.main()
    assert read[-1] == "new-1" and len(read) == 3


def test_the_script_goes_on_when_a_part_fails(tmp_path):
    for f in ("month.sh", "pipeline.sh"):
        (tmp_path / f).write_text((HERE / f).read_text())
    (tmp_path / "alphaweave.py").write_text(
        "import sys; print('ran', *sys.argv[1:]); sys.exit(sys.argv[1] == 'update')"
    )
    b = tmp_path / "bin"
    b.mkdir()
    (b / "nvidia-smi").write_text("#!/bin/bash\necho '0, 500'; echo '1, 20000'\n")
    (b / "nvidia-smi").chmod(0o755)
    lock = tmp_path / "data/verified/new_2027-01-01"
    lock.mkdir(parents=True)
    (lock / "3.lock").write_text("")
    go = lambda **k: subprocess.run(
        ["bash", str(tmp_path / "month.sh")],
        capture_output=True,
        text=True,
        env={**os.environ, "PATH": f"{b}:{os.environ['PATH']}", "SEC_CONTACT": "a@b", **k},
    ).stdout
    out = go()
    assert (
        "ran update" in out
        and "This part failed" in out
        and "ran verify --new" in out
        and "ran tags" in out
        and "ran pipeline" in out
        and out.index("ran tags") < out.index("ran pipeline")
        and (lock / "3.lock.old").exists()
    )
    out = go(NEED="99999", TRIES="1", PAUSE="0")
    assert "ran update" not in out and "No GPU was free" in out and "ran pipeline" in out
    assert "Start it like this" in go(SEC_CONTACT="")


def test_retraining_pays_when_the_world_changes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    a, links, ids, ind, months = world(1.2, n_s=120, n_c=40, years=8)
    T = sales.Table(a, links, ids, ind, months, 1)
    X = T.x[sales.SPEND]
    y = T.y.copy()
    half = np.unique(T.month)[len(np.unique(T.month)) // 2]
    ours = sales.walk(T, X)
    assert np.array_equal(ours, sales.walk(T, X, every=1, window=None), equal_nan=True)
    T.y = np.where(T.month < half, y, y - 1.5 * (X[:, 1] - X[:, 6]))
    F = {sales.SPEND: sales.walk(T, X), sales.PLAIN: sales.walk(T, T.x[sales.PLAIN])}
    once = sales.walk(T, X, every=10**6)
    recent = sales.walk(T, X, window=548)
    ok = T.last.astype(bool) & np.isfinite(ours) & (T.month > half + 18)
    miss = lambda f: np.abs(T.y - f)[ok].mean()
    assert miss(recent) < miss(F[sales.SPEND]) < miss(once)  # old habits hurt after a change
    rows = assess.retrain(T, F)
    assert len(rows) == 5 and "nan" not in (tmp_path / "retrain.md").read_text()
