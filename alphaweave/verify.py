"""Checks every link that the reader found, with looked-up evidence. This replaces the first yes/no check, which threw away many good links:
"Walmart accounted for 22% of our net sales" was not believed, because the sentence does not say what is sold.
For each pair of companies the evidence is searched, the model answers fast in both orders of the options, and only when it is not nearly certain it may think first.
Any number of workers can run at the same time, one for each GPU. They share the work through files, and a run that was cut off goes on where it was.
"""

import json, os, re, time
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np

from evidence import LETTERS, OPTIONS, SYSTEM, Evidence, ask, judge
from weave import KEEP, best, current

LOW, HIGH, CHUNK, FOLDER = (
    0.05,
    0.995,
    120,
    Path("data/verified"),
)  # outside these two limits the fast answer counts. Chosen on the 150 links of the sheet, see trial.py
TELLS = re.compile(
    r"\bcustomers?\b|\bsuppliers?\b|\bsuppl(?:y|ies|ied)\b|\bpurchas|\baccounted for\b|\brepresented\b|\bsales to\b|\d ?%|\bpercent\b",
    re.I,
)
MONEY = re.compile(r"\b(sales|revenues?|receivables?|purchases)\b", re.I)


# ---------------------------------------------------------------- one company, one id
class Ids:
    """Some companies have several tickers. All of them become the first one, so that Bristol Myers Squibb is one company and not two."""

    def __init__(self, names):
        self.names, first = names, {}
        for t, c in names.cik.items():
            first.setdefault(c, t)
        self.main = {t: first[c] for t, c in names.cik.items() if first[c] != t}

    def tidy(self, edges):
        out = []
        for e in edges:
            e = dict(e)
            for side in ("supplier", "customer"):
                i = self.main.get(e[side])
                if i:
                    e[side], e[side + "_name"] = (
                        i,
                        self.names.symbol.get(i, (e[side + "_name"],))[0],
                    )
            e["filer"] = self.main.get(e["filer"], e["filer"])
            if e["supplier"] != e["customer"]:
                out.append(e)
        return out


def pairs(edges):
    """One question for each pair of companies: the sentence that says most, from the newest report that has one."""
    by = defaultdict(list)
    for e in edges:
        if e["how"] == "model" and e["supplier"] != e["customer"]:
            by[(e["supplier"], e["customer"])].append(e)
    return [
        max(
            by[k],
            key=lambda e: (
                e["filed"][:4],
                round(e["p"], 1) + 0.3 * bool(TELLS.search(e["sentence"])),
                len(e["sentence"]) < 600,
                e["filed"],
            ),
        )
        for k in sorted(by)
    ]


# ---------------------------------------------------------------- the check
def decide(reader, items):
    """[(link, evidence)] -> [(how likely each option is, "fast" or "thought")]"""
    fast = judge(reader, items)
    doubt = [i for i, p in enumerate(fast) if LOW < p[0] < HIGH]
    out = [(p, "fast") for p in fast]
    if doubt:
        q = [ask(*items[i], turned=k % 2 == 1) for k, i in enumerate(doubt)]
        P = reader.choose(SYSTEM, q, LETTERS, thoughts=reader.think(SYSTEM, q))
        for k, (i, p) in enumerate(zip(doubt, P)):
            out[i] = (p[::-1] if k % 2 else p, "thought")
    return out


def turned_round(e):
    return dict(
        e,
        supplier=e["customer"],
        supplier_name=e["customer_name"],
        customer=e["supplier"],
        customer_name=e["supplier_name"],
    )


def check(E, book, reader):
    """One dict for each link: how likely it is right, what the companies are to each other, and the same for the link the other way round when that is the verdict."""
    got = [book.gather(e) for e in E]
    res = decide(reader, list(zip(E, got)))
    back = [i for i, (p, _) in enumerate(res) if p[5] >= 0.5]
    again = (
        dict(zip(back, decide(reader, [(turned_round(E[i]), got[i]) for i in back])))
        if back
        else {}
    )
    return [
        dict(
            supplier=e["supplier"],
            customer=e["customer"],
            p=round(float(p[0]), 3),
            verdict=OPTIONS[int(np.argmax(p))][0],
            way=way,
            back=round(float(again[i][0][0]), 3) if i in again else None,
            accession=e["accession"],
            sentence=e["sentence"][:900],
        )
        for i, (e, (p, way)) in enumerate(zip(E, res))
    ]


def work(edges, sec, names, models, reader, folder=FOLDER, chunk=CHUNK, new=False):
    """A worker: takes the next piece that nobody has, until none is left. new: only pairs that no earlier run has checked, in a folder of today's date."""
    E = pairs(edges)
    if new:
        here = folder / f"new_{date.today().isoformat()}"
        known = {(r["supplier"], r["customer"]) for r in load(folder, here)}
        E, folder = [e for e in E if (e["supplier"], e["customer"]) not in known], here
    folder.mkdir(parents=True, exist_ok=True)
    parts = [E[i : i + chunk] for i in range(0, len(E), chunk)]
    todo = [i for i in range(len(parts)) if not (folder / f"{i}.json").exists()]
    print(
        f"  {len(E):,} pairs of companies in {len(parts)} pieces, {len(todo)} still to check",
        flush=True,
    )
    if not todo:
        return
    book, model, start, done = Evidence(sec, names, models(), keep=400), reader(), time.time(), 0
    for i in todo:
        try:
            os.close(
                os.open(folder / f"{i}.lock", os.O_CREAT | os.O_EXCL)
            )  # somebody else may have it
        except FileExistsError:
            continue
        out = check(sorted(parts[i], key=lambda e: e["accession"]), book, model)
        tmp = folder / f"{i}.tmp"
        tmp.write_text(json.dumps(out))
        tmp.rename(folder / f"{i}.json")
        done += 1
        left = sum(not (folder / f"{j}.json").exists() for j in todo)
        each = (time.time() - start) / done
        print(
            f"  piece {i}: keeps {sum(r['p'] >= KEEP for r in out)} of {len(out)}, thought about {sum(r['way'] == 'thought' for r in out)}. {left} pieces left, about {left * each / 3600:.1f} hours for one GPU",
            flush=True,
        )


def load(folder=FOLDER, but=None):
    """Everything that was checked so far, also in the later runs. but: a folder to leave out."""
    return (
        [
            r
            for f in sorted(folder.glob("**/*.json"))
            if f.parent != but
            for r in json.loads(f.read_text())
        ]
        if folder.exists()
        else []
    )


# ---------------------------------------------------------------- using it
def apply(edges, checked, tagged=None, names=None):
    """The links with the new check in place of the old one. A pair counts in every year in which the reader found it. tagged: {accession: [[kind, company, share]]}, see tags.py:
    a customer that the company itself tags is certain."""
    P = {(r["supplier"], r["customer"]): r for r in checked}
    out = []
    for e in edges:
        r = P.get((e["supplier"], e["customer"])) if e["how"] == "model" else None
        if r is None:  # not checked yet, or found by the keyword rule only
            out.append(e)
            continue
        e = dict(e, p_first=e["p"], p=r["p"])
        e["what"] = "" if MONEY.search(e["what"]) else e["what"]
        out.append(e)
        if (r["back"] or 0) >= KEEP:
            out.append(dict(turned_round(e), p=r["back"]))
    if tagged:
        filing = {e["accession"]: e for e in edges}
        have = {
            (e["supplier"], e["customer"], e["accession"])
            for e in out
            if e["how"] == "model" and e["p"] >= KEEP
        }
        show = lambda i: names.symbol.get(i, (i,))[0]
        for a, L in tagged.items():
            f = filing.get(a)
            for kind, c, share in L if f else []:
                if kind == "customer" and c != f["filer"] and (f["filer"], c, a) not in have:
                    text = (
                        f"{show(f['filer'])} tags {show(c)} as a major customer in this annual report"
                        + (f": {share:.0%}." if share else ".")
                    )
                    out.append(
                        dict(
                            f,
                            supplier=f["filer"],
                            supplier_name=show(f["filer"]),
                            customer=c,
                            customer_name=show(c),
                            what="",
                            share=100 * share if share else None,
                            sole=False,
                            how="model",
                            p=1.0,
                            sentence=text,
                            before="",
                            heading="",
                            written=show(c),
                        )
                    )
    return out


def score(checked, path=None):
    """The check against links that a stronger model has read (graded.json). It graded them without seeing any answer, and none of them were used to build the check, except the set called sheet."""
    G = json.loads((path or Path(__file__).with_name("graded.json")).read_text())
    P = {(r["supplier"], r["customer"]): r["p"] >= KEEP for r in checked}
    out = {}
    for s, name in (
        ("sheet", "150 links that were used to build it"),
        ("shown", "150 random links that the first check had kept"),
        ("dropped", "100 random links that the first check had thrown away"),
    ):
        X = [
            (P[(g["supplier"], g["customer"])], g["right"])
            for g in G
            if g["set"] == s and (g["supplier"], g["customer"]) in P
        ]
        if X:
            k = np.array(X)
            kept, right = k[:, 0], k[:, 1]
            out[s] = dict(
                n=len(X),
                kept=float(kept.mean()),
                precision=float(right[kept].mean()) if kept.any() else None,
                recall=float(kept[right].mean()) if right.any() else None,
            )
            print(
                f"  {name}: {len(X)} found again. It keeps {int(kept.sum())}, and {int((kept & right).sum())} of those are right. It keeps {int((kept & right).sum())} of the {int(right.sum())} right ones"
            )
    return out


def compare(before, after):
    a, b = {(e["supplier"], e["customer"]) for e in best(current(before))}, {
        (e["supplier"], e["customer"]) for e in best(current(after))
    }
    print(
        f"  Links now: {len(b):,}. Before: {len(a):,}. {len(b - a):,} came back or are new, {len(a - b):,} are gone"
    )
