"""Looks up the evidence before a link is believed (retrieval-augmented check, grown out of RAG V4).
One sentence often misleads: a loan can read like a supply deal, and a similar name like the right company. So for every link this
  1. searches the report the sentence came from, and the other company's own report, by keywords and by meaning,
  2. reorders what it found with a cross-encoder and keeps the best few passages,
  3. asks the language model what the two companies really are to each other, with those passages in front of it,
  4. searches again, wider, when the model is not sure."""

import json, math, re
from collections import Counter, defaultdict

import numpy as np

from links import mention_pattern, mentions, sentences

EMBED, RERANK = "BAAI/bge-base-en-v1.5", "BAAI/bge-reranker-base"
SYSTEM = "You check claims about who supplies whom. You use only the text you are given, never outside knowledge."
ASK = """Claim: {supplier} supplies {customer}.
It was read from this sentence in the annual report of {filer} ("we" and "our" mean {filer}):
"{sentence}"
{evidence}
What does the text show?
{options}
Answer with one letter."""
OPTIONS = [
    ("supplies", "{supplier} makes, sells or provides a product or service to {customer}."),
    ("only money", "Only money between them: a loan, a credit line, an investment or shares."),
    (
        "same group",
        "They belong to the same group, or one was bought by or split off from the other.",
    ),
    ("competitor", "They compete, or are only named side by side."),
    (
        "wrong company",
        "The sentence means a different company, person or place with a similar name, not {other}.",
    ),
    ("other way round", "It is the other way round: {customer} supplies {supplier}."),
    ("ended", "The supply has ended, or is only planned or possible."),
    ("not stated", "It does not show any of these."),
]
LETTERS = "ABCDEFGH"
LONGEST = 8500  # letters of evidence for one question, so that the question itself is never cut off


# ---------------------------------------------------------------- one report, cut into passages
def cut(paragraphs, size=90):
    """Passages of about 90 words. Each keeps the heading it stands under, so that a passage makes sense on its own."""
    out, head, buf = [], "", []

    def flush():
        if buf:
            out.append(dict(head=head, text=" ".join(buf)))
            buf.clear()

    for p in paragraphs:
        n = len(p.split())
        if (
            n <= 9
            and " | " not in p
            and not p.endswith((".", ";", ":", ",", " and", " or"))
            and re.match(r"[A-Z0-9(]", p)
            and re.search(r"[A-Za-z]{4}", p)
        ):
            flush()
            head = p[:80]
            continue
        for s in [p] if n <= size else sentences(p):
            if sum(len(b.split()) for b in buf) + len(s.split()) > size:
                flush()
            buf.append(s[:900])
        if n > 40:
            flush()
    flush()
    return out


def words(text):
    return [
        w[:-1] if len(w) > 4 and w.endswith("s") else w
        for w in re.findall(r"[a-z0-9&]+", text.lower())
    ]


class Report:
    """One annual report that can be searched. Keyword ranks (BM25) and meaning ranks (embeddings) are joined by reciprocal rank fusion."""

    def __init__(self, paragraphs, company, models):
        self.cuts, self.models, self.vec = cut(paragraphs), models, {}
        self.shown = [
            f"[{company}: {c['head']}] {c['text']}" if c["head"] else f"[{company}] {c['text']}"
            for c in self.cuts
        ]
        self.bags = [Counter(words(t)) for t in self.shown]
        self.size = np.array([sum(b.values()) for b in self.bags] or [1.0])
        self.seen_in = Counter(w for b in self.bags for w in b)

    def keywords(self, query):
        n, s = len(self.bags), np.zeros(len(self.bags))
        for w in set(words(query)):
            if self.seen_in[w]:
                tf = np.array([b[w] for b in self.bags])
                s += (
                    math.log(1 + (n - self.seen_in[w] + 0.5) / (self.seen_in[w] + 0.5))
                    * tf
                    * 2.5
                    / (tf + 1.5 * (0.25 + 0.75 * self.size / self.size.mean()))
                )
        return s

    def search(self, query, k, among=None, pool=24):
        """The best k passages for a query, optionally only among some of them."""
        ids = list(range(len(self.cuts))) if among is None else list(among)
        if not ids:
            return []
        if len(ids) > pool:
            new = [
                i for i in ids if i not in self.vec
            ]  # only what is searched gets embedded, and only once
            self.vec.update(
                zip(new, self.models.embed([self.shown[i] for i in new]) if new else ())
            )
            rank = defaultdict(float)
            for s in (
                self.keywords(query)[ids],
                np.stack([self.vec[i] for i in ids]) @ self.models.embed([query], query=True)[0],
            ):
                for r, i in enumerate(np.argsort(-s, kind="stable")[:pool]):
                    rank[ids[i]] += 1 / (60 + r)
            ids = sorted(rank, key=lambda i: -rank[i])[:pool]
        out = []
        for i in np.argsort(
            -np.asarray(self.models.rerank(query, [self.shown[i] for i in ids])), kind="stable"
        ):
            if len(out) < k and all(self.alike(ids[i], j) < 0.6 for j in out):
                out.append(ids[i])
        return out

    def alike(self, i, j):
        """Reports repeat themselves. The share of words that two passages have in common, so that none is shown twice."""
        a, b = self.bags[i], self.bags[j]
        return sum((a & b).values()) / max(1, min(sum(a.values()), sum(b.values())))


class Models:
    """The embedding model and the cross-encoder, both small. They leave the GPU before the language model needs it."""

    def __init__(self, embed=EMBED, rerank=RERANK, **kw):
        import torch
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        half = dict(dtype=torch.float16 if self.dev == "cuda" else torch.float32)
        self.te, self.tr = AutoTokenizer.from_pretrained(
            embed, **kw
        ), AutoTokenizer.from_pretrained(rerank, **kw)
        self.e, self.r = (
            AutoModel.from_pretrained(embed, **half, **kw).to(self.dev).eval(),
            AutoModelForSequenceClassification.from_pretrained(rerank, **half, **kw)
            .to(self.dev)
            .eval(),
        )

    def _run(self, tok, model, texts, take, pairs=None, batch=64):
        import torch

        out, order = [None] * len(texts), sorted(range(len(texts)), key=lambda i: -len(texts[i]))
        with torch.inference_mode():
            for b in range(0, len(order), batch):
                ix = order[b : b + batch]
                x = tok(
                    [texts[i] for i in ix],
                    [pairs[i] for i in ix] if pairs else None,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=384,
                ).to(self.dev)
                for i, v in zip(ix, take(model(**x)).float().cpu().numpy()):
                    out[i] = v
        return np.stack(out)

    def embed(self, texts, query=False):
        import torch

        t = [
            ("Represent this sentence for searching relevant passages: " if query else "") + s
            for s in texts
        ]
        return self._run(
            self.te,
            self.e,
            t,
            lambda y: torch.nn.functional.normalize(y.last_hidden_state[:, 0].float(), dim=-1),
        )

    def rerank(self, query, texts):
        return self._run(
            self.tr, self.r, [query] * len(texts), lambda y: y.logits[:, 0], pairs=texts
        )

    def close(self):
        import gc, torch

        self.e = self.r = None
        gc.collect()
        torch.cuda.empty_cache() if self.dev == "cuda" else None


# ---------------------------------------------------------------- the evidence for one link
class Evidence:
    def __init__(self, sec, names, models, keep=60):
        self.sec, self.names, self.models, self.kept, self.keep = sec, names, models, {}, keep

    def report(self, filing, company):
        k = filing["accession"]
        if k not in self.kept:
            if len(self.kept) > self.keep:  # reports are large: keep only the last ones in memory
                self.kept.pop(next(iter(self.kept)))
            self.kept[k] = Report(self.sec.text(filing), company, self.models)
        return self.kept[k]

    def own(self, cid, company):
        """The other company's own newest annual report, when it files one."""
        cik = self.names.cik.get(cid)
        try:
            f = self.sec.annual_reports(cik, 1) if cik else []
            return self.report(f[0], company) if f else None
        except (RuntimeError, OSError):
            return None

    def gather(self, e, wide=False):
        """The passages for one link, as text. wide: the second, broader search."""
        filer, other, oid = sides(e)
        home = self.report(dict(accession=e["accession"], url=e["url"]), filer)
        say, used = [], set()
        key = " ".join(e["sentence"].split())[:60]
        at = next((i for i, c in enumerate(home.cuts) if key in " ".join(c["text"].split())), None)
        if at is not None:  # what stands right around the sentence
            near = [i for i in range(max(0, at - 1), min(len(home.cuts), at + (2 if wide else 1)))]
            used |= set(near)
            say.append((f"Around that sentence, in the report of {filer}", near, home))
        pat, written = mention_pattern(self.names, [oid]), re.compile(
            r"(?<!\w)" + re.escape(e["written"]) + r"(?!\w)"
        )
        about = [
            i
            for i, t in enumerate(home.shown)
            if i not in used and (written.search(t) or mentions(t, pat))
        ]
        say.append(
            (
                f"More about {e['written']}, in the report of {filer}",
                home.search(
                    f"What is {e['written']} to {filer}? A supplier, customer, lender, owner, subsidiary, former parent or competitor? {e['what']}",
                    5 if wide else 3,
                    about,
                ),
                home,
            )
        )
        there = self.own(oid, other)
        if there:
            hits = []
            if e["filer"] in self.names.symbol:
                pat = mention_pattern(self.names, [e["filer"]])
                hits = there.search(
                    f"What is {filer} to {other}?",
                    2 if wide else 1,
                    [i for i, t in enumerate(there.shown) if mentions(t, pat)],
                )
            say.append((f"About {filer}, in {other}'s own report", hits, there))
            front = [
                i
                for i in range(min(len(there.cuts), max(20, len(there.cuts) * 2 // 5)))
                if i not in hits
            ]  # the business is described at the front
            say.append(
                (
                    f"What {other} does, from its own report",
                    there.search(
                        f"Overview of the business: {other} makes or provides {e['what'] or 'products and services'}",
                        2 if wide else 1,
                        front,
                    ),
                    there,
                )
            )
        out, size = [], 0
        for title, ids, where in say:
            lines = []
            for i in ids:
                t = "- " + where.shown[i][:700]
                size += len(t)
                if size <= LONGEST:
                    lines.append(t)
            if lines:
                out.append(f"\n{title}:\n" + "\n".join(lines))
        return "\n".join(out) + "\n"


def sides(e):
    """(the company that filed the report, the other one, the id of the other one)"""
    return (
        (e["supplier_name"], e["customer_name"], e["customer"])
        if e["filer"] == e["supplier"]
        else (e["customer_name"], e["supplier_name"], e["supplier"])
    )


def ask(e, evidence, turned=False):
    filer, other, _ = sides(e)
    who = dict(supplier=e["supplier_name"], customer=e["customer_name"], filer=filer, other=other)
    options = "\n".join(
        f"{c}. {t.format(**who)}"
        for c, (_, t) in zip(LETTERS, OPTIONS[::-1] if turned else OPTIONS)
    )
    return ASK.format(sentence=e["sentence"][:900], evidence=evidence, options=options, **who)


def judge(reader, items):
    """[(link, evidence)] -> how likely each option is. Asked twice, the second time with the options in reverse order, because models lean towards the first letters."""
    a, b = (
        reader.choose(SYSTEM, [ask(e, t, turned) for e, t in items], LETTERS)
        for turned in (False, True)
    )
    return [[(x + y) / 2 for x, y in zip(p, q[::-1])] for p, q in zip(a, b)]


def look_up(edges, sec, names, models, notes=None):
    """The evidence for every link: [(the first search, the second and wider one)]. models: a function that loads the search models; they leave the GPU afterwards.
    notes: a file that keeps what was looked up, for a run that was cut off."""
    key = [f"{e['url']} {e['supplier']} {e['customer']} {e['sentence']}" for e in edges]
    got = json.loads(notes.read_text()) if notes and notes.exists() else {}
    todo = sorted(
        (i for i in range(len(edges)) if key[i] not in got),
        key=lambda i: (edges[i]["accession"], sides(edges[i])[2]),
    )
    if todo:
        m = models()
        book = Evidence(sec, names, m)
        for n, i in enumerate(todo, 1):
            got[key[i]] = book.gather(edges[i]), book.gather(edges[i], wide=True)
            if n % 50 == 0:
                print(f"    looked up {n:,} of {len(todo):,}", flush=True)
        m.close()
        if notes:
            notes.write_text(json.dumps(got))
    return [got[k] for k in key]


def review(edges, sec, names, models, reader, sure=0.6, notes=None):
    """Judges every link with looked-up evidence, and once without it, to see what the looking up is worth. reader: a function that loads the language model.
    Adds to each link: alone and found (how likely it is a supply link, without and with evidence), verdict and proof.
    """
    got = look_up(edges, sec, names, models, notes)
    reader = reader()
    alone, one = judge(reader, [(e, "") for e in edges]), judge(
        reader, [(e, g[0]) for g, e in zip(got, edges)]
    )
    again = [i for i, p in enumerate(one) if max(p) < sure]  # not sure: read more, then judge again
    two = dict(zip(again, judge(reader, [(edges[i], got[i][1]) for i in again]))) if again else {}
    for i, e in enumerate(edges):
        p = two.get(i, one[i])
        e.update(
            alone=round(alone[i][0], 3),
            found=round(p[0], 3),
            verdict=OPTIONS[int(np.argmax(p))][0],
            proof=got[i][1 if i in two else 0].strip(),
            again=i in two,
        )
    print(f"  {len(again)} of {len(edges)} links needed the second, wider search")
    return edges
