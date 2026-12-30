"""Is looking up evidence worth it? RAG and the first reader judge the same links. Where they agree, a person's mark cannot say which one is better,
so only the links they disagree on have to be marked. The page does not show who said what."""

import csv, json, random
from collections import Counter
from pathlib import Path

import numpy as np

from research import read_sheet

MOST, EXTRA = (
    40,
    20,
)  # at most so many disputed links to mark, and so many optional ones that all agree on
WAYS = (
    "first",
    "alone",
    "found",
)  # the first reader | the new question without looking anything up | with looked-up evidence
RESULT = 'scp "$(ls -t ~/Downloads/alphaweave_marks*.csv | head -1)" {server}:alphaweave/marks.csv && ssh {server} "cd alphaweave && ../server_runs/env/bin/python alphaweave.py result"'


def sheet_links(edges, path="label_me.csv"):
    """The links of the sheet, with everything the map knows about them: [{n, model, link}]. model: found by the language model, not only by the keyword rule."""
    tidy, where, out, lost = lambda s: " ".join(str(s).split()), {}, [], 0
    for e in edges:
        where.setdefault((tidy(e["sentence"][:900]), e["url"]), []).append(e)
    for r in read_sheet(path).to_dict("records"):
        same = [
            e
            for e in where.get((tidy(r["sentence from the filing"]), r["filing"]), [])
            if tidy(r["claim"]).startswith(
                tidy(f"{e['supplier_name']} supplies {e['customer_name']}")
            )
        ]
        if same:
            out.append(
                dict(
                    n=int(r["n"]),
                    model=any(e["how"] == "model" and e["p"] >= 0.5 for e in same),
                    link=max(
                        same,
                        key=lambda e: (
                            len(e["supplier_name"] + e["customer_name"]),
                            e["how"] == "model",
                        ),
                    ),
                )
            )
        else:
            lost += 1
    if lost:
        print(f"  {lost} links of the sheet are not in the map any more and are left out")
    return out


def says(r):
    """Does each of the three keep this link?"""
    e = r["link"]
    return e["p"] >= 0.5, e["alone"] >= 0.5, e["found"] >= 0.5


def choose(S, seed=0):
    """(links that have to be marked, optional links). Both in random order, so a person who stops early still leaves a fair sample."""
    rng = random.Random(seed)
    S = S[:]
    rng.shuffle(S)
    need = [r for r in S if says(r)[0] != says(r)[2]]
    reason = [r for r in S if says(r)[0] == says(r)[2] != says(r)[1]]
    agree = [r for r in S if len(set(says(r))) == 1]
    more = reason[:EXTRA] + agree[:EXTRA]
    rng.shuffle(more)
    return need[:MOST], more


def write_page(S, path="mark_these.html", server="you@your-server"):
    need, more = choose(S)
    N = len(S)
    d = sum(says(r)[0] != says(r)[2] for r in S)
    v = Counter(r["link"]["verdict"] for r in S if not says(r)[2])
    print(f"\n  RAG and the first reader disagree on {d} of {N} links")
    print(
        f"  RAG keeps {sum(says(r)[2] for r in S)}, the first reader kept {sum(says(r)[0] for r in S)}"
    )
    print("  Why RAG turns links down: " + ", ".join(f"{k} {n}" for k, n in v.most_common()))
    D = [
        dict(
            n=r["n"],
            s=r["link"]["supplier_name"],
            c=r["link"]["customer_name"],
            f="c" if r["link"]["filer"] == r["link"]["customer"] else "s",
            text=r["link"]["sentence"][:900],
            url=r["link"]["url"],
            more=r["link"]["proof"],
        )
        for r in need + more
    ]
    page = Path(__file__).with_name("mark.html").read_text(encoding="utf-8")
    for k, x in (
        ("__DATA__", json.dumps(D, ensure_ascii=False).replace("</", "<\\/")),
        ("__NEED__", str(len(need))),
        ("__COMMAND__", RESULT.format(server=server).replace("&", "&amp;")),
    ):
        page = page.replace(k, x)
    Path(path).write_text(page, encoding="utf-8")
    print(
        f"\n  Open {path} in a browser and mark the first {len(need)}. {len(more)} more are optional."
    )
    return D


def result(S, path="marks.csv", draws=20000):
    """Who was right? Counts on the disputed links, then the accuracy of each way on all links when the optional ones are marked too."""
    from scipy.stats import binomtest

    with open(path, encoding="utf-8-sig", newline="") as f:
        marks = {
            int(r["n"]): r["correct (y/n)"].strip().lower()[:1] == "y"
            for r in csv.DictReader(f)
            if r["correct (y/n)"].strip().lower()[:1] in ("y", "n")
        }
    M = [(says(r), marks[r["n"]], r) for r in S if r["n"] in marks]
    d = [(s, y, r) for s, y, r in M if s[0] != s[2]]
    w = sum(s[2] == y for s, y, _ in d)
    every = sum(says(r)[0] != says(r)[2] for r in S)
    print(
        f"RAG and the first reader disagree on {every} of {len(S)} links. You marked {len(d)} of those."
    )
    if not d:
        return
    print(
        f"  RAG was right on {w}, the first reader on {len(d) - w}. The chance of a split at least this uneven, if both were equally good: {binomtest(w, len(d)).pvalue:.2g}"
    )

    def spread(rows, seen):
        """Accuracy of each way, and the share of right links among those it keeps. The links fall into groups by who keeps them; each group's share of right links
        comes from the marks in that group. The ranges come from drawing the group sizes and the shares again and again.
        """
        rng = np.random.default_rng(0)
        size = Counter(says(r) for r in rows)
        G = sorted(size)
        K = np.array(G, bool)
        yes, n = np.array([sum(y for s, y, _ in seen if s == g) for g in G]), np.array(
            [sum(s == g for s, _, _ in seen) for g in G]
        )
        N = np.array([size[g] for g in G])
        part = np.vstack([N / N.sum(), rng.dirichlet(N, draws)])
        right = np.vstack(
            [yes / np.maximum(n, 1), rng.beta(yes + 0.5, n - yes + 0.5, (draws, len(G)))]
        )
        acc = np.stack([(part * np.where(K[:, m], right, 1 - right)).sum(1) for m in range(3)], 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            kept = np.stack(
                [(part * right * K[:, m]).sum(1) / (part * K[:, m]).sum(1) for m in range(3)], 1
            )
        return acc, kept, dict(zip(G, n)), size

    show = (
        lambda x: f"{x[0]:.0%} ({np.nanquantile(x[1:], .025):.0%} to {np.nanquantile(x[1:], .975):.0%})"
    )
    acc, _, n, size = spread(S, M)
    gain = 100 * (acc[:, 2] - acc[:, 0])
    print(
        f"  So out of 100 links, RAG gets {gain[0]:+.0f} more right (95% range {np.quantile(gain[1:], .025):+.0f} to {np.quantile(gain[1:], .975):+.0f})"
    )
    if any(n[g] == 0 for g in size):
        print(
            "\nMark the optional links too, and this also shows how many links are right overall, and whether the looking up itself is what helps."
        )
    else:
        print(
            f"\nRight answers on all {len(S)} links ({len(M)} marked by hand, the rest estimated from them; 95% range in brackets)"
        )
        for m, name in enumerate(
            (
                "first reader, one sentence",
                "new question, nothing looked up",
                "new question + looked-up evidence (RAG)",
            )
        ):
            print(f"  {name:42s}{show(acc[:, m])}")
        own = [r for r in S if r["model"]]
        _, kept, n, size = spread(own, [x for x in M if x[2]["model"]])
        if all(n[g] for g in size):
            print(
                f"Of the links that AlphaWeave keeps, right now {show(kept[:, 0])} are right. With RAG it would be {show(kept[:, 2])}"
            )
    L = [
        "# Disputed links where RAG was wrong\n",
        "Read these to see what to improve. Leave your marks as they are, and test the next version on new links.\n",
    ]
    for s, y, r in d:
        if s[2] != y:
            e = r["link"]
            L.append(
                f"## {e['supplier_name']} supplies {e['customer_name']}\nYou: {'yes' if y else 'no'}. RAG: {e['verdict']} ({e['found']:.0%} for a supply link).\n\n> {e['sentence'][:900]}\n\n{e['proof']}\n\n{e['url']}\n"
            )
    Path("mistakes.md").write_text("\n".join(L), encoding="utf-8")
    print(
        f"\nThe {len(L) - 2} disputed links that RAG got wrong are in mistakes.md, with what it had read"
    )
