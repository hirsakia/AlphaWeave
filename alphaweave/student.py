"""A small model that learns to read from the large one.

The LLM (8 billion weights) read about 5,000 annual reports and checked every link with looked-up evidence. That is accurate, but too slow to read everything.
Here its answers teach a model with 150 million weights one small question: a sentence names a listed company. Is it a customer of the company that wrote the report, its supplier, or neither?

    examples   every sentence about supply, every listed company that it names, and what the LLM and its second check said about the two
    train      five networks for each seed. Each one never sees a fifth of the companies, and later reads only the reports of those
    judge      against a keyword search, a simple text model that learned from the same examples, and the LLM itself, all on the same reports
    use        it also reads the reports that the LLM never read, and the sales forecasts are tested again with that map

Fixed before any result: the settings below, and three main tests.
    1. Finding: the share of the customers that companies tag by name, against the keyword search
    2. Being right: links graded blind, against the keyword search
    3. The signal: how far apart the outer fifths of the suppliers end up, against the keyword search on the same reports
"""

import hashlib, json, math, os, pickle, re, shutil, sqlite3, time
from pathlib import Path

import numpy as np

import links as L

BASE, FOLDS, SEEDS, FOLDER = "answerdotai/ModernBERT-base", 5, 3, Path("data/student")
LONGEST, BATCH, EPOCHS, RATE, MORE, HELD = (
    256,
    64,
    2,
    4e-5,
    3,
    10,
)  # tokens | sentences in a step | rounds | step size | examples of "neither" for each link | one in so many companies of the training part chooses the threshold
NEITHER, CUSTOMER, SUPPLIER, ROOM = (
    0,
    1,
    2,
    15e9,
)  # ROOM: the networks are kept only when the disk has this much space left
WORDS, SIMPLE, SMALL, FIRST, LARGE = (
    "Keyword search",
    "Simple text model (word counts)",
    "**Small model (150 million weights)**",
    "LLM, first version (8 billion weights)",
    "LLM with its second check",
)
_names = _sec = _db = _D = None
_llm = True  # shared with the helpers


def fold(company, n=FOLDS, salt=""):
    return int(hashlib.sha1(f"{salt}{company}".encode()).hexdigest(), 16) % n


# ---------------------------------------------------------------- the examples
def _answer(ask):
    """What the LLM wrote about this sentence, or None when it never read it."""
    global _db
    if _db is None or _db[0] != os.getpid():
        _db = (os.getpid(), sqlite3.connect("file:data/answers.db?mode=ro", uri=True))
    r = (
        _db[1]
        .execute(
            "select v from a where k = ?",
            (hashlib.sha1(f"ask|Qwen/Qwen3-8B|{ask}".encode()).hexdigest(),),
        )
        .fetchone()
    )
    return json.loads(r[0]) if r else None


def _read(job):
    filing, i, name = job
    out = []
    _names.today = filing["filed"]
    for p in L.passages(_sec.text(filing), name, _names):
        a = _answer(L.ASK.format(filer=name, **p)) if _llm else None
        said = (
            None
            if a is None
            else {
                x["id"]: (x["role"], x["written"])
                for x in L.checked(L.parse(a), p, i, _names)
                if x["symbol"]
            }
        )
        rows, seen = [], {i}
        for n in L.names_in(p["sentence"]) + ([w for _, w in said.values()] if said else []):
            cid, show, symbol = _names.resolve(n)
            if symbol and cid not in seen:
                seen.add(cid)
                rows.append(
                    (
                        cid,
                        show,
                        n,
                        (
                            -1
                            if said is None
                            else (
                                NEITHER
                                if cid not in said
                                else CUSTOMER if said[cid][0] == "customer" else SUPPLIER
                            )
                        ),
                    )
                )
        if rows:
            out.append((p["heading"], p["before"], p["sentence"], rows))
    return filing, i, name, out


def collect(jobs, names, sec, llm=True):
    """Every sentence about supply in these reports, every listed company that it names, and what the LLM once said about the two. No language model runs here. jobs: [(report, company, its name)]"""
    import multiprocessing as mp
    from verify import Ids

    global _names, _sec, _llm
    _names, _sec, _llm = names, sec, llm
    main = Ids(names).main
    D = dict(reports=[], texts=[], report=[], text=[], company=[], written=[], said=[], show={})
    with mp.get_context("fork").Pool(min(16, os.cpu_count() or 1)) as pool:
        for filing, i, name, out in pool.imap_unordered(_read, jobs, chunksize=8):
            i = main.get(i, i)
            D["reports"].append(
                dict(
                    filer=i,
                    name=name,
                    accession=filing["accession"],
                    filed=filing["filed"],
                    read=bool(out) and all(r[3] >= 0 for t in out for r in t[3]),
                )
            )
            D["show"][i] = name
            for heading, before, sentence, rows in out:
                D["texts"].append((heading, before, sentence))
                for cid, show, written, said in rows:
                    cid = main.get(cid, cid)
                    if cid != i:
                        D["report"].append(len(D["reports"]) - 1)
                        D["text"].append(len(D["texts"]) - 1)
                        D["company"].append(cid)
                        D["written"].append(written)
                        D["said"].append(said)
                        D["show"][cid] = show
    for k, t in (("report", np.int32), ("text", np.int32), ("said", np.int8)):
        D[k] = np.array(D[k], t)
    return D


def examples(edges, checked, names, sec, since="2018-01-01"):
    """Every annual report of every company in the map, with the LLM's answers."""
    from proof import listing

    D = collect(listing(edges, names, sec, since), names, sec)
    D["label"] = teach(D, checked)
    return D


def teach(D, checked):
    """What the small model should answer: the LLM's answer after its second check. -1: unknown, because nobody checked, or because the link is right but stands elsewhere in the report."""
    right, known = set(), set()
    for r in checked:
        a, b = r["supplier"], r["customer"]
        known.add((a, b))
        right |= {(a, b)} if r["p"] >= 0.5 else {(b, a)} if (r.get("back") or 0) >= 0.5 else set()
    out = np.full(len(D["said"]), -1, np.int8)
    for n, (r, c, s) in enumerate(zip(D["report"], D["company"], D["said"])):
        if s >= 0:
            f = D["reports"][r]["filer"]
            sells, buys = (f, c) in right, (c, f) in right
            pair = (f, c) if s == CUSTOMER else (c, f)
            out[n] = (
                -1
                if s == NEITHER and (sells or buys) or s != NEITHER and pair not in known
                else (
                    NEITHER
                    if s == NEITHER
                    else (
                        s
                        if pair in right
                        else CUSTOMER + SUPPLIER - s if pair[::-1] in right else NEITHER
                    )
                )
            )
    return out


def question(D, n):
    """The two parts that the small model reads. The company in question stands in double brackets. Very long sentences are cut around it."""
    heading, before, s = D["texts"][D["text"][n]]
    w = D["written"][n]
    f = D["reports"][D["report"][n]]["name"]
    k = s.find(w)
    k = max(k, 0)
    left, right = s[:k].split(), s[k + len(w) :].split()
    if len(left) + len(right) > 110:
        left = left if len(left) <= 65 else left[:30] + ["..."] + left[-35:]
        right = right[: max(35, 110 - len(left))]
    return (
        f"Annual report of {f}. Is {D['show'][D['company'][n]]} its customer, its supplier, or neither?",
        f"{heading}. {before[-250:]} {' '.join(left)} [[ {w} ]] {' '.join(right)}",
    )


def prepare(load, names, sec, since="2018-01-01"):
    """The examples, made once and kept on disk."""
    import verify

    f = FOLDER / "examples.pkl"
    FOLDER.mkdir(parents=True, exist_ok=True)
    if not f.exists():
        print("Collecting the examples", flush=True)
        D = examples(
            verify.Ids(names).tidy(load("history") + load("map")), verify.load(), names, sec, since
        )
        t = f.with_suffix(".tmp")
        t.write_bytes(pickle.dumps(D))
        t.replace(f)
    D = pickle.loads(f.read_bytes())
    y = D["label"]
    print(
        f"{len(D['reports']):,} reports, {len(y):,} names of listed companies in sentences about supply. The LLM taught {(y >= 0).sum():,} of them: {(y == CUSTOMER).sum():,} customers, {(y == SUPPLIER).sum():,} suppliers, {(y == NEITHER).sum():,} neither",
        flush=True,
    )
    return D


# ---------------------------------------------------------------- who learns from what
def split(D, k):
    """For network k: (examples to learn from, companies that choose the threshold, companies that it never sees)."""
    F = np.array([r["filer"] for r in D["reports"]])
    part = {f: fold(f) for f in set(F)}
    mine = np.array([part[f] for f in F])[D["report"]]
    held = np.array([fold(f, HELD, "held") == 0 for f in F])[D["report"]]
    y = D["label"]
    return (
        np.flatnonzero((y >= 0) & (mine != k) & ~held),
        np.flatnonzero((y >= 0) & (mine != k) & held),
        np.flatnonzero(mine == k),
    )


def thin(D, rows, rng):
    """All links and three times as many examples of neither."""
    y = D["label"][rows]
    no = rows[y == NEITHER]
    yes = rows[y != NEITHER]
    no = rng.choice(no, min(len(no), MORE * max(len(yes), 1)), replace=False)
    out = np.concatenate([yes, no])
    rng.shuffle(out)
    return out


def together(D, rows, P):
    """{(supplier, customer): the best sentence's (score, example)} from the probabilities of single sentences."""
    out = {}
    for n, p in zip(rows, P):
        f, c = D["reports"][D["report"][n]]["filer"], D["company"][n]
        for role, pair in ((CUSTOMER, (f, c)), (SUPPLIER, (c, f))):
            if pair not in out or p[role] > out[pair][0]:
                out[pair] = (float(p[role]), int(n))
    return out


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def margin(P, cut):
    """How far above its own threshold a network is, on a scale on which networks can be averaged. A link counts from 0 on."""
    return logit(P) - logit(cut)


def threshold(D, rows, P):
    """The score above which a link counts: the one that agrees best (F1) with the LLM on companies that the network did not learn from, halfway to the next lower score."""
    S = together(D, rows, P)
    y = D["label"]
    right = set()
    for n in rows:
        if y[n] > 0:
            f, c = D["reports"][D["report"][n]]["filer"], D["company"][n]
            right.add((f, c) if y[n] == CUSTOMER else (c, f))
    s = sorted(((v[0], k in right) for k, v in S.items()), reverse=True)
    hit = np.cumsum([r for _, r in s])
    f1 = 2 * hit / (np.arange(1, len(s) + 1) + max(len(right), 1))
    v = [x for x, _ in s]
    k = int(np.argmax(f1))
    low = next((x for x in v[k + 1 :] if x < v[k]), 1e-4)
    return float(1 / (1 + np.exp(-(logit(v[k]) + logit(low)) / 2)))


# ---------------------------------------------------------------- the simple text model
def _count(rows):
    """Counts of the words before, near and after the name, alone and in pairs."""
    from sklearn.feature_extraction.text import HashingVectorizer

    def words(n):
        q = question(_D, n)[1].lower()
        a, b = re.findall(r"\w+|%", q.split("[[")[0]), re.findall(r"\w+|%", q.split("]]")[-1])
        return " ".join(
            [f"l_{w}" for w in a]
            + [f"r_{w}" for w in b]
            + [f"n_{w}" for w in a[-6:]]
            + [f"m_{w}" for w in b[:6]]
            + a
            + b
        )

    return HashingVectorizer(
        n_features=2**20,
        ngram_range=(1, 2),
        alternate_sign=False,
        token_pattern=r"\S+",
        dtype=np.float32,
    ).transform(words(n) for n in rows)


def counts(D):
    """The word counts of every example, made by several helpers."""
    import multiprocessing as mp
    from scipy.sparse import vstack

    global _D
    _D = D
    with mp.get_context("fork").Pool(min(16, os.cpu_count() or 1)) as pool:
        return vstack(
            pool.map(
                _count, np.array_split(np.arange(len(D["label"])), max(1, len(D["label"]) // 4000))
            )
        ).tocsr()


def simple(D, k, X):
    """A logistic regression on the word counts."""
    from sklearn.linear_model import SGDClassifier

    learn, held, new = split(D, k)
    learn = thin(D, learn, np.random.default_rng(k))
    m = SGDClassifier(
        loss="log_loss", alpha=1e-6, max_iter=20, tol=None, average=True, random_state=k
    ).fit(X[learn], D["label"][learn])

    def say(rows):
        P = np.zeros((len(rows), 3))
        if len(rows):
            P[:, m.classes_] = m.predict_proba(X[rows])
        return P

    return say(new), threshold(D, held, say(held)), new


# ---------------------------------------------------------------- the small model
def tokens(D, tok, name="tokens"):
    """Every question as numbers, made once."""
    f = FOLDER / f"{name}.npz"
    if not f.exists():
        flat, ends = [], [0]
        for i in range(0, len(D["label"]), 4096):
            a, b = zip(*(question(D, n) for n in range(i, min(i + 4096, len(D["label"])))))
            for x in tok(list(a), list(b), truncation="only_second", max_length=LONGEST)[
                "input_ids"
            ]:
                flat.append(np.array(x, np.int32))
                ends.append(ends[-1] + len(x))
        t = FOLDER / f"{name}_{os.getpid()}.npz"
        np.savez(t, flat=np.concatenate(flat), ends=np.array(ends))
        t.replace(f)
    z = np.load(f)
    return z["flat"], z["ends"]


def batches(rows, ends, size, rng=None):
    """Sentences of similar length together."""
    n = ends[rows + 1] - ends[rows]
    order = np.argsort(n + (rng.uniform(0, 12, len(n)) if rng is not None else 0))
    B = [rows[order[i : i + size]] for i in range(0, len(rows), size)]
    if rng is not None:
        B = [B[i] for i in rng.permutation(len(B))]
    return B


def put(rows, flat, ends, pad, dev):
    """Sentences as one block of numbers on the GPU."""
    import torch

    n = ends[rows + 1] - ends[rows]
    x = np.full((len(rows), n.max()), pad, np.int64)
    a = np.zeros_like(x)
    for r, (i, l) in enumerate(zip(rows, n)):
        x[r, :l], a[r, :l] = flat[ends[i] : ends[i] + l], 1
    return dict(input_ids=torch.from_numpy(x).to(dev), attention_mask=torch.from_numpy(a).to(dev))


def cast(dev):
    import torch

    return torch.autocast("cuda", torch.bfloat16, enabled=str(dev).startswith("cuda"))


def ask(m, rows, flat, ends, pad, dev):
    """What a network says about these names: one line of three probabilities for each."""
    import torch

    P = np.zeros((len(rows), 3), np.float32)
    at = {int(r): i for i, r in enumerate(rows)}
    m.eval()
    with torch.inference_mode(), cast(dev):
        for B in batches(rows, ends, 8 * BATCH):
            P[[at[int(r)] for r in B]] = (
                m(**put(B, flat, ends, pad, dev)).logits.float().softmax(-1).cpu().numpy()
            )
    return P


def train(D, seed, k, base=None, dev=None):
    """One network: learns from four fifths of the companies, and then reads the rest. Returns (probabilities, threshold, examples that it read, seconds of reading)."""
    import torch
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

    base = base or BASE
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(base)
    flat, ends = tokens(D, tok)
    rng = np.random.default_rng(100 * seed + k)
    torch.manual_seed(100 * seed + k)
    c = AutoConfig.from_pretrained(base, num_labels=3)
    if hasattr(
        c, "reference_compile"
    ):  # older versions of the library would compile the model, which needs a compiler
        c.reference_compile = False
    m = AutoModelForSequenceClassification.from_pretrained(base, config=c).to(dev)
    learn, held, new = split(D, k)
    learn = thin(D, learn, rng)
    steps = EPOCHS * math.ceil(len(learn) / BATCH)
    warm = max(1, steps // 10)
    y = D["label"]
    opt = torch.optim.AdamW(m.parameters(), lr=RATE, weight_decay=0.01)
    have = (flat, ends, tok.pad_token_id, dev)
    step, t0 = 0, time.time()
    print(
        f"seed {seed}, network {k}: learns from {len(learn):,} examples, {steps:,} steps",
        flush=True,
    )
    m.train()
    for _ in range(EPOCHS):
        for rows in batches(learn, ends, BATCH, rng):
            for g in opt.param_groups:
                g["lr"] = RATE * min(
                    (step + 1) / warm, max(0.0, (steps - step) / max(1, steps - warm))
                )
            with cast(dev):
                loss = torch.nn.functional.cross_entropy(
                    m(**put(rows, *have)).logits.float(),
                    torch.from_numpy(y[rows].astype(np.int64)).to(dev),
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 500 == 0:
                print(
                    f"    step {step:,}: loss {loss.item():.3f}, about {(time.time() - t0) / step * (steps - step) / 60:.0f} min left",
                    flush=True,
                )
    cut = threshold(D, held, ask(m, held, *have))
    t0 = time.time()
    P = ask(m, new, *have)
    sec = time.time() - t0
    if (
        shutil.disk_usage(FOLDER).free > ROOM
    ):  # kept in half precision (300 MB), so that it can read other reports later
        net = FOLDER / f"net_{seed}_{k}"
        m.to(torch.bfloat16).save_pretrained(net)
        tok.save_pretrained(net)
    return P, cut, new, sec


def work(D, base=None, seeds=SEEDS):
    """A worker: trains the next network that nobody has, until none is left. Each network's answers are kept on disk."""
    for s in range(seeds):
        for k in range(FOLDS):
            f = FOLDER / f"read_{s}_{k}.npz"
            lock = f.with_suffix(".lock")
            if f.exists():
                continue
            try:
                os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
            except FileExistsError:
                continue
            try:
                P, cut, new, sec = train(D, s, k, base)
                t = FOLDER / f"part_{s}_{k}.npz"
                np.savez(t, P=P, cut=cut, new=new, sec=sec)
                t.replace(f)
                print(
                    f"seed {s}, network {k} is done: it read {len(new):,} names in {sec:.0f} seconds",
                    flush=True,
                )
            finally:
                lock.unlink(missing_ok=True)


# ---------------------------------------------------------------- judging on the same reports
def by_words(D, rows):
    """The keyword search on the same sentences: {(supplier, customer): (1, example)}."""
    out = {}
    for n in rows:
        heading, _, s = D["texts"][D["text"][n]]
        f, c = D["reports"][D["report"][n]]["filer"], D["company"][n]
        if "ompetit" not in heading + s:
            sells = re.search(
                r"\b(customers?|accounted for|sold to|sales to|represented)\b", s, re.I
            ) and not re.search(r"\bsuppliers?\b", s, re.I)
            out.setdefault((f, c) if sells else (c, f), (1.0, int(n)))
    return out


def answers(D, seeds):
    """The small model's scores for every name, from the networks that never saw the company that wrote the report: one table for each seed, and the seconds of reading."""
    out, sec = [], []
    for s in range(seeds):
        S = np.zeros((len(D["label"]), 3), np.float32)
        for k in range(FOLDS):
            z = np.load(FOLDER / f"read_{s}_{k}.npz")
            S[z["new"]] = margin(z["P"], float(z["cut"]))
            sec.append(float(z["sec"]))
        out.append(S)
    return out, sum(sec) / seeds


def by_model(D, rows, S):
    return {k: v for k, v in together(D, rows, S[rows]).items() if v[0] >= 0}


def judge(D, first, checked, tags, small, plain, main):
    """Every way of reading on the reports that the LLM read in full. first: the LLM's links with its own first check. Returns ({way: links}, the customers that companies tag by name)."""
    full = {r["accession"]: r["filer"] for r in D["reports"] if r["read"]}
    rows = np.flatnonzero([D["reports"][r]["read"] for r in D["report"]])
    known = set(D["show"])
    mean = np.mean(small, 0)
    one, two = {}, {}
    V = {(r["supplier"], r["customer"]): r for r in checked}
    for e in first:
        k = (e["supplier"], e["customer"])
        if e["how"] == "model" and e["accession"] in full and k[0] in known and k[1] in known:
            if e["p"] >= 0.5:
                one[k] = (e["p"], e)
            r = V.get(k)
            j = k if r and r["p"] >= 0.5 else k[::-1] if r and (r.get("back") or 0) >= 0.5 else None
            if j:
                two[j] = (1.0, e)
    key = {
        (full[a], main.get(c, c))
        for a, T in (tags or {}).items()
        if a in full
        for kind, c, *_ in T
        if kind == "customer"
    }
    key = {k for k in key if k[0] != k[1] and k[1] in known}
    return (
        {
            WORDS: by_words(D, rows),
            SIMPLE: by_model(D, rows, plain),
            SMALL: by_model(D, rows, mean),
            FIRST: one,
            LARGE: two,
        },
        key,
        [by_model(D, rows, S) for S in small],
        len(full),
    )


def found(way, other, key, draws=4000):
    """(share of the tagged customers that a way finds, how much more than another way does, 95% range): companies drawn anew."""
    F = sorted({f for f, _ in key})
    at = {f: i for i, f in enumerate(F)}
    n = np.zeros(len(F))
    d = np.zeros(len(F))
    a = 0
    for k in key:
        n[at[k[0]]] += 1
        d[at[k[0]]] += (k in way) - (k in other)
        a += k in way
    w = np.random.default_rng(0).multinomial(len(F), np.full(len(F), 1 / len(F)), draws)
    x = (w @ d) / np.maximum(w @ n, 1)
    return a / max(len(key), 1), (
        float(d.sum() / max(n.sum(), 1)),
        *(float(v) for v in np.quantile(x, [0.025, 0.975])),
    )


def grading(D, ways, each=60, seed=0, name="grade_me", key="grade_key"):
    """Random links of every way in one shuffled list, without their source, and the list of sources apart."""
    rng = np.random.default_rng(seed)
    L_, show = [], lambda i: D["show"].get(i, i)
    for w, S in ways.items():
        K = sorted(S)
        for j in rng.choice(len(K), min(each, len(K)), replace=False):
            k, v = K[j], S[K[j]][1]
            if isinstance(v, dict):
                f, b, s = v["filer"], v["before"], v["sentence"]
            else:
                f = D["reports"][D["report"][v]]["filer"]
                _, b, s = D["texts"][D["text"][v]]
            L_.append(
                (
                    w,
                    dict(
                        supplier=f"{show(k[0])} ({k[0]})",
                        customer=f"{show(k[1])} ({k[1]})",
                        report_of=f,
                        before=b[-200:],
                        sentence=s[:700],
                    ),
                )
            )
    L_ = [L_[i] for i in rng.permutation(len(L_))]
    (FOLDER / f"{name}.json").write_text(
        json.dumps([dict(n=i + 1, **r) for i, (_, r) in enumerate(L_)], indent=0)
    )
    (FOLDER / f"{key}.json").write_text(json.dumps({i + 1: w for i, (w, _) in enumerate(L_)}))
    return len(L_)


# ---------------------------------------------------------------- using it
def sells(D, S):
    """The links in which the company that wrote the report is the supplier, in the form that the sales forecasts take. S: the small model's scores, or None for the keyword search."""
    out = []
    for n in range(len(D["label"])):
        r = D["reports"][D["report"][n]]
        h, b, s = D["texts"][D["text"][n]]
        if (
            S is not None
            and S[n, CUSTOMER] >= 0
            or S is None
            and "ompetit" not in h + s
            and re.search(r"\b(customers?|accounted for|sold to|sales to|represented)\b", s, re.I)
            and not re.search(r"\bsuppliers?\b", s, re.I)
        ):
            out.append(
                dict(
                    how="model",
                    p=1.0,
                    filer=r["filer"],
                    supplier=r["filer"],
                    customer=D["company"][n],
                    share=None,
                    accession=r["accession"],
                    filed=r["filed"],
                    before=b,
                    sentence=s,
                    read=r["read"],
                )
            )
    return out


def maps(D, small, ours, known):
    """{map: links} for the test of the signal."""
    import sales

    own = lambda E: sales.own_links(E, None, known)
    E = sells(D, np.mean(small, 0))
    return {
        SMALL: own(E),
        "The small model, only the reports that the LLM read": own([e for e in E if e["read"]]),
        "Our present map (the LLM with its second check, and tags)": ours,
        WORDS: own(sells(D, None)),
    }


def report(D, W, key, seeds, n_full, sec, rows, n, k, graded, held):
    from assess import say

    pc = lambda x: f"{x:.0%}"
    rng = lambda x: f"{100 * x[0]:+.0f} points ({100 * x[1]:+.0f} to {100 * x[2]:+.0f})"
    pt = lambda x: f"{x[0]:+.1f} ({x[1]:+.1f} to {x[2]:+.1f})" if x else "too few"
    f = {w: found(S, W[WORDS], key) for w, S in W.items()}
    one = [found(S, W[WORDS], key)[0] for S in seeds]
    big = W[LARGE]
    out = [
        "# A small model that reads like the large one",
        "",
        "| Question | Answer | Numbers (95% range) |",
        "|---|---|---|",
        f"| Does it find more of the tagged customers than the keyword search? | {say(f[SMALL][1])} | {pc(f[SMALL][0])} against {pc(f[WORDS][0])}: {rng(f[SMALL][1])} |",
        f"| Is it right more often? | to be graded | {graded} links in `grade_me.json`, without their source |",
    ]
    if rows:
        out += [
            f"| Does its map give a stronger signal than the keyword search on the same reports? | {say(rows[WORDS]['ours'])} | the outer fifths end up {pt(rows[WORDS]['ours'])} points further apart |"
        ]
    out += [
        "",
        "## 1. Reading the same reports",
        "",
        f"{n_full:,} annual reports that the LLM read in full. The two models that learned read only companies that they never saw in training. {len(key):,} customers are tagged by name in these reports.",
        "",
        "| | Links between listed companies | Finds of the tagged customers | Also in the LLM's checked map |",
        "|---|---|---|---|",
    ]
    out += [
        f"| {w} | {len(S):,} | {pc(f[w][0])}{f' (seeds: {pc(min(one))} to {pc(max(one))})' if w == SMALL else ''} | {'' if w == LARGE else pc(sum(x in big for x in S) / max(len(S), 1))} |"
        for w, S in W.items()
    ]
    out += [
        "",
        f"The small model read {len(D['label']):,} names in {len(D['reports']):,} reports in {sec / 60:.0f} minutes on one GPU ({len(D['label']) / max(sec, 1e-9):,.0f} a second). It learned from {(D['label'] >= 0).sum():,} answers of the LLM, {held} networks in all. The LLM needed about 35 GPU hours for 5,118 reports (12.6 for reading, 23 for the second check, from the logs).",
        "",
    ]
    if rows:
        out += [
            "## 2. Is the map worth more?",
            "",
            f"{n:,} forecasts for {k} suppliers, the same ones for every map. How far apart the outer fifths end up, in points of sales growth.",
            "",
            "| The links come from | Links | Suppliers | Over all forecasts | Only where the map names a customer | The small model on all reports is better by |",
            "|---|---|---|---|---|---|",
        ]
        out += [
            f"| {w} | {r['links']:,} | {r['suppliers']} | {pt(r['all'])} | {pt(r['own'])} | {pt(r['ours']) if r['ours'] else ''} |"
            for w, r in rows.items()
        ]
    return "\n".join(
        out + ["", "The settings and the main tests were fixed before any result was seen.", ""]
    )


def run(
    D,
    first,
    checked,
    tags,
    names,
    seeds=SEEDS,
    data=None,
    industry=None,
    px=None,
    ours=None,
    sec=None,
):
    from verify import Ids

    print("The simple text model learns and reads", flush=True)
    plain, X = np.zeros((len(D["label"]), 3)), counts(D)
    for k in range(FOLDS):
        p, cut, new = simple(D, k, X)
        plain[new] = margin(p, cut)
    small, seconds = answers(D, seeds)
    W, key, each, n_full = judge(D, first, checked, tags, small, plain, Ids(names).main)
    graded = grading(D, W)
    rows = n = k = None
    if px is not None:
        import proof
        from invest import Market, whole_days
        import sales

        M = maps(D, small, ours, set(names.cik))
        ids = sorted({x for L_ in M.values() for l in L_ for x in l[1:3]})
        if data is None:
            print(f"Reading the reported numbers of {len(ids):,} companies", flush=True)
            data = sales.fetch(sec, names, ids)
        px = whole_days(px)
        K = Market(px)
        print("Testing the signal of every map", flush=True)
        rows, n, k = proof.compare(
            M,
            data,
            ids,
            industry(ids) if callable(industry) else industry,
            [px.index[i].toordinal() for i in K.ends] + [px.index[-1].toordinal() + 1],
            main=SMALL,
        )
    text = report(D, W, key, each, n_full, seconds, rows, n, k, graded, seeds * FOLDS)
    Path("student.md").write_text(text, encoding="utf-8")
    print("\n" + text)
    return W, key, rows
