"""Which way of checking a link works best? Every way judges the same links, and every answer is saved, so all of them can be graded afterwards without another run.
With or without looked-up evidence, with or without time to think, and with a larger model."""

import gc, json, random
from pathlib import Path

from evidence import LETTERS, SYSTEM, ask, judge, look_up
from weave import best, current

LARGER = "unsloth/Qwen3-14B-bnb-4bit"


def sample(edges, sheet, n=150, seed=1):
    """The links of the marking sheet, and as many new ones out of those that AlphaWeave shows now."""
    out = [dict(source="sheet", n=r["n"], model=r["model"], link=r["link"]) for r in sheet]
    seen = {(r["link"]["supplier"], r["link"]["customer"]) for r in sheet}
    new = sorted(
        (e for e in best(current(edges)) if (e["supplier"], e["customer"]) not in seen),
        key=lambda e: (e["supplier"], e["customer"]),
    )
    return out + [
        dict(source="new", n=1000 + i, model=True, link=e)
        for i, e in enumerate(random.Random(seed).sample(new, min(n, len(new))))
    ]


def run(S, sec, names, models, reader, path=Path("data/trial.json"), larger=LARGER):
    """reader: a function (model name or None) that loads a language model."""
    E = [r["link"] for r in S]
    got = look_up(E, sec, names, models, path.with_name("trial_notes.json"))
    for r, g in zip(S, got):
        r["evidence"], r["answers"] = g[0], {}
    old = {r["n"]: r for r in json.loads(path.read_text())} if path.exists() else {}
    for r in S:  # a run that was cut off goes on where it was
        if r["n"] in old and old[r["n"]]["link"]["sentence"] == r["link"]["sentence"]:
            r["answers"] = old[r["n"]]["answers"]

    def do(way, model, model_name, evidence, think):
        if all(way in r["answers"] for r in S):
            return
        items = [(e, g[0] if evidence else "") for e, g in zip(E, got)]
        if think:  # one question each, every other one with the options turned round
            q = [ask(e, t, turned=i % 2 == 1) for i, (e, t) in enumerate(items)]
            T = model.think(SYSTEM, q, batch=6 if model_name else 10)
            P = model.choose(SYSTEM, q, LETTERS, thoughts=T)
            P = [p[::-1] if i % 2 else p for i, p in enumerate(P)]
        else:
            P, T = judge(model, items), [""] * len(S)
        for r, p, t in zip(S, P, T):
            r["answers"][way] = dict(p=[round(float(x), 4) for x in p], thought=t[-1500:])
        path.write_text(json.dumps(S))
        print(
            f"  {way}: keeps {sum(r['answers'][way]['p'][0] >= .5 for r in S)} of {len(S)}",
            flush=True,
        )

    plan = [
        (
            "small",
            None,
            (
                ("one sentence", False, False),
                ("evidence", True, False),
                ("one sentence, thinking", False, True),
                ("evidence, thinking", True, True),
            ),
        )
    ]
    plan += (
        [
            (
                "larger",
                larger,
                (
                    ("larger model, evidence", True, False),
                    ("larger model, evidence, thinking", True, True),
                ),
            )
        ]
        if larger
        else []
    )
    for _, name, ways in plan:
        if all(w[0] in r["answers"] for w in ways for r in S):
            continue
        m = reader(name)
        for w in ways:
            do(w[0], m, name, *w[1:])
        del m
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except ImportError:
            pass
    return S
