"""Every US company's annual reports, also those of companies that no longer exist, read by the small model.

The first map holds the companies that the LLM had time for, and all of them are still listed today. That leaves two doubts. Does the signal hold for companies that nobody has looked at yet? And is it only there because the companies that died are missing?
Here the small model reads everybody: every company that told the SEC sales of at least 20 million dollars in one year since 2017, except banks, insurers and property companies.

    fetch   the list of all companies from the SEC's own tables, their annual reports and their numbers (a few hours, no GPU)
    read    every sentence about supply that names a company, by the three networks that never saw the company that wrote the report (GPU, minutes)
    test    the sales forecasts again, with everybody

Fixed before any result. Main test: how far apart the outer fifths end up, over the suppliers that the first map did not have. Second: the same against random companies of the customers' industries. Third: only suppliers that have stopped reporting.
"""

import gzip, json, os, pickle, shutil, time
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import sales, student
from names import COMMON, FILLER, LEGAL, Companies, tidy, tokens
from sec import Sec, paragraphs, parallel, store
from student import CUSTOMER, FOLDER, FOLDS, SEEDS, SMALL, WORDS

LEAST, BIG, RATE, SINCE = (
    2e7,
    5e8,
    7.5,
    "2018-01-01",
)  # sales in its best year that a company needs to be read | that a company without a ticker needs to count as somebody's customer | requests a second (the SEC allows 10)
MONEY, QUIET = (
    tuple(str(n) for n in range(60, 68)),
    300,
)  # industries that are left out | days without a report of numbers after which a company has stopped reporting
FRAMES, ABOUT, FACTS = (
    "https://data.sec.gov/api/xbrl/frames/us-gaap/{}/USD/CY{}.json",
    "https://data.sec.gov/submissions/CIK{:010d}.json",
    "https://data.sec.gov/api/xbrl/companyfacts/CIK{:010d}.json",
)


# ---------------------------------------------------------------- who is there?
def universe(sec, years=None):
    """{cik: (name, sales in its best year)}: every company that told the SEC its sales, from one request for each concept and year. Companies that are gone are in these tables as well."""
    years, out = years or range(2017, date.today().year + 1), {}
    for (c, y), d in parallel(
        lambda j: sec.json(f"frame_{j[0]}_{j[1]}", FRAMES.format(*j), days=60),
        [(c, y) for c in sales.TOTAL for y in years],
    ):
        for r in (d or {}).get("data") or []:
            n, v, last = out.get(r["cik"], ("", 0.0, 0))
            out[r["cik"]] = (
                r["entityName"] if y >= last else n,
                max(v, float(r["val"])),
                max(last, y),
            )
    return {k: v[:2] for k, v in out.items() if v[1] >= LEAST}


def about(sec, ciks):
    """{cik: its industry, its earlier names, and the last day on which it reported numbers}."""
    out, ciks = {}, sorted(ciks)

    def one(c):
        d = sec.json(f"sub{c}", ABOUT.format(c)) or {}
        r = (d.get("filings") or {}).get("recent") or {}
        return dict(
            sic=(d.get("sic") or "")[:2],
            former=[
                n["name"] for n in d.get("formerNames") or [] if (n.get("to") or "9")[:4] >= "2016"
            ],
            last=max(
                (
                    f
                    for t, f in zip(r.get("form", []), r.get("filingDate", []))
                    if t.startswith(("10-K", "10-Q"))
                ),
                default="",
            ),
        )

    for i in range(0, len(ciks), 1000):
        out.update((c, a) for c, a in parallel(one, ciks[i : i + 1000]) if a)
        print(f"  {min(i + 1000, len(ciks)):,} of {len(ciks):,} companies looked up", flush=True)
    return out


class Everyone(Companies):
    """All listed companies, and those that have no ticker today: most of them were bought, went private or broke.
    A name that belongs to the buyer today ("Xilinx" is AMD) means the old company in reports from the time before.
    """

    def __init__(self, listed, big, small=(), former=()):
        """big: [(cik, name, last day it reported numbers)] of companies without a ticker that can be somebody's customer. small: the same for those that only write reports. former: [(cik, earlier name)]."""
        super().__init__([*listed, *((c, f"CIK{c}", n) for c, n, _ in big)])
        self.today, self.early = "", {}
        for c, n, _ in small:
            i = f"CIK{c}"
            self.cik[i], self.display[c], self.symbol[i] = c, i, (tidy(n), i)
        for c, n, last in big:
            t, i = tokens(n), f"CIK{c}"
            if i in self.symbol and self.exact.get(t) not in (None, i):
                self.early[t] = (i, last)
        for c, n in former:
            t, i = tokens(n), self.display.get(c)
            if (
                i
                and t
                and t not in self.exact
                and (len(t) > 1 or len(t[0]) >= 5 and t[0] not in COMMON | FILLER | LEGAL)
            ):
                self.exact[t] = i

    def resolve(self, name):
        old = self.early.get(tokens(name)) if self.early else None
        return self._out(old[0]) if old and self.today <= old[1] else super().resolve(name)


def everybody(sec, since=SINCE):
    """Everything that the three steps need to know about the companies, looked up once: the names, the industries, the reports to read, and who has stopped reporting."""
    f = FOLDER / "everybody.pkl"
    FOLDER.mkdir(parents=True, exist_ok=True)
    if not f.exists():
        print("Looking for every company that told the SEC its sales", flush=True)
        listed = sec.companies()
        U = universe(sec)
        A = about(sec, U)
        have = {c for c, _, _ in listed}
        gone = [
            (c, n, A[c]["last"], v) for c, (n, v) in sorted(U.items()) if c not in have and c in A
        ]
        names = Everyone(
            listed,
            [g[:3] for g in gone if g[3] >= BIG],
            [g[:3] for g in gone if g[3] < BIG],
            [(c, n) for c in A if U[c][1] >= BIG for n in A[c]["former"]],
        )
        ours = [c for c in U if c in A and c in names.display]
        quiet = (date.today() - timedelta(QUIET)).isoformat()
        one, jobs = (
            {},
            [],
        )  # a parent and its parts often file one report together. It counts once, for the one with a ticker or with the largest sales
        for c, rs in parallel(
            lambda c: sec.annual_reports(c, 12, since),
            [c for c in ours if A[c]["sic"] not in MONEY],
        ):
            for r in rs or []:
                if r["form"].startswith("10-K") and (
                    r["accession"] not in one or (c in have, U[c][1]) > one[r["accession"]][0]
                ):
                    one[r["accession"]] = ((c in have, U[c][1]), r, names.display[c])
        jobs = [(r, i, names.symbol[i][0]) for _, r, i in one.values()]
        t = f.with_suffix(".tmp")
        t.write_bytes(
            pickle.dumps(
                dict(
                    names=names,
                    jobs=jobs,
                    ids=sorted(names.display[c] for c in ours if A[c]["sic"] not in MONEY),
                    industry={names.display[c]: A[c]["sic"] for c in ours},
                    stopped={names.display[c] for c in ours if A[c]["last"] < quiet},
                )
            )
        )
        t.replace(f)
    E = pickle.loads(f.read_bytes())
    who = {j[1] for j in E["jobs"]}
    print(
        f"{len(E['ids']):,} companies sold for $20 million or more in one year, without banks, insurers and property companies. {len(who):,} of them wrote {len(E['jobs']):,} annual reports since {since[:4]}. {len(who & E['stopped']):,} of these have stopped reporting",
        flush=True,
    )
    return E


# ---------------------------------------------------------------- their reports and numbers
_sec = None


def _begin(contact, cache, helpers):
    global _sec
    _sec = Sec(contact, cache, RATE / helpers)


def _fetch(job):
    """One annual report (its text, the names that the company itself tags as large customers, and their shares of its sales), or one company's numbers."""
    from tags import read_shares, read_tags

    try:
        if isinstance(job, int):
            r = _sec.get(FACTS.format(job))
            store(
                Path("data/facts") / f"{job}.json.gz",
                json.dumps(sales.reduce(r.json()) if r is not None else dict(sales=[], spend=[])),
            )
        else:
            r = _sec.get(job["url"])
            html = r.content if r is not None else b""
            page = html.decode("utf-8", "ignore")
            at = lambda k: _sec.cache / k / f"{job['accession']}.gz"
            store(at("tags"), json.dumps([[k, n, s] for (k, n), s in read_tags(page).items()]))
            store(at("shares"), json.dumps(read_shares(page)))
            if not at("text").exists():
                store(at("text"), "\n".join(paragraphs(html) if html else []))
    except Exception as e:  # one bad filing must not stop a run of thousands
        return f"{job if isinstance(job, int) else job['accession']}: {type(e).__name__}: {str(e)[:100]}"


def fetch(sec, contact, E, helpers=None):
    """Downloads what is not on disk yet, with several helpers that share the SEC's limit. Start it again after a stop: it goes on where it was."""
    import multiprocessing as mp

    old = lambda f: not f.exists() or time.time() - f.stat().st_mtime > 19 * 86400
    for k in ("tags", "shares"):
        (sec.cache / k).mkdir(parents=True, exist_ok=True)
    Path("data/facts").mkdir(parents=True, exist_ok=True)
    helpers = helpers or max(2, min(16, os.cpu_count() or 2))
    cik = E["names"].cik
    have = lambda k, r: (sec.cache / k / f"{r['accession']}.gz").exists()
    R = [r for r, _, _ in E["jobs"]]
    for what, todo in (
        ("annual reports", [r for r in R if not have("text", r)]),
        (
            "reports for their tags, which nobody had kept",
            [r for r in R if have("text", r) and not have("shares", r) and r["filed"] >= "2019-07"],
        ),
        (
            "companies' numbers",
            [cik[i] for i in E["ids"] if old(Path("data/facts") / f"{cik[i]}.json.gz")],
        ),
    ):  # reports carry tags since the middle of 2019
        print(f"{len(todo):,} {what} to download, with {helpers} helpers", flush=True)
        t0, bad = time.time(), []
        if todo:
            with mp.get_context("fork").Pool(
                helpers, _begin, (contact, str(sec.cache), helpers)
            ) as pool:
                for n, e in enumerate(pool.imap_unordered(_fetch, todo, chunksize=2), 1):
                    bad += [e] if e else []
                    if n % 1000 == 0:
                        print(
                            f"  {n:,} of {len(todo):,}, about {(time.time() - t0) / n * (len(todo) - n) / 60:.0f} min left",
                            flush=True,
                        )
        if bad:
            print(f"  {len(bad)} failed, for example {bad[0]}", flush=True)
        if len(bad) > 0.1 * len(todo) + 20:
            raise SystemExit(
                "Too many downloads failed. The SEC may be busy. Please start it again later: it goes on where it was."
            )


# ---------------------------------------------------------------- reading
def sentences(sec, E):
    """Every name of a company in a sentence about supply, from all reports, made once."""
    f = FOLDER / "all.pkl"
    if not f.exists():
        print("Looking for the names of companies in every report", flush=True)
        t0 = time.time()
        D = student.collect(
            [j for j in E["jobs"] if (sec.cache / "text" / f"{j[0]['accession']}.gz").exists()],
            E["names"],
            sec,
            llm=False,
        )
        D["minutes"] = (time.time() - t0) / 60
        t = f.with_suffix(".tmp")
        t.write_bytes(pickle.dumps(D))
        t.replace(f)
    D = pickle.loads(f.read_bytes())
    D["label"] = np.full(len(D["report"]), -1, np.int8)
    print(
        f"{len(D['reports']):,} reports, {len(D['texts']):,} sentences, {len(D['report']):,} names of companies",
        flush=True,
    )
    return D


def part(D):
    """Which networks read which name: those that never saw the company that wrote the report."""
    return np.array([student.fold(r["filer"]) for r in D["reports"]])[D["report"]]


def read(D, dev=None):
    """The three networks of each part read it. Finished networks are kept on disk."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    P = part(D)
    flat = None
    for s in range(SEEDS):
        for k in range(FOLDS):
            f, net = FOLDER / f"all_{s}_{k}.npz", FOLDER / f"net_{s}_{k}"
            if f.exists():
                continue
            tok = AutoTokenizer.from_pretrained(net)
            if flat is None:
                flat, ends = student.tokens(D, tok, "tokens_all")
            m = AutoModelForSequenceClassification.from_pretrained(net).to(dev)
            rows = np.flatnonzero(P == k)
            student.ask(m, rows[:64], flat, ends, tok.pad_token_id, dev)
            t0 = time.time()
            p = student.ask(m, rows, flat, ends, tok.pad_token_id, dev)
            sec = time.time() - t0
            t = FOLDER / f"half_{s}_{k}.npz"
            np.savez(t, P=p, sec=sec)
            t.replace(f)
            print(
                f"seed {s}, network {k}: read {len(rows):,} names in {sec:.0f} seconds", flush=True
            )
            del m


def scores(D):
    """(how far each name is above the thresholds, as customer and as supplier, averaged over the seeds; the seconds that one seed needed)."""
    P, S, sec = part(D), np.zeros((len(D["report"]), 3)), 0.0
    for s in range(SEEDS):
        for k in range(FOLDS):
            z = np.load(FOLDER / f"all_{s}_{k}.npz")
            S[P == k] += (
                student.margin(z["P"], float(np.load(FOLDER / f"read_{s}_{k}.npz")["cut"])) / SEEDS
            )
            sec += float(z["sec"]) / SEEDS
    return S, sec


# ---------------------------------------------------------------- how well does it read companies that nobody taught it?
def tagged(sec, E, first):
    """(reports of companies outside the first map that carry tags, {(supplier, customer)} that they tag by name)."""
    from tags import by_bare

    known, reports, key = by_bare(E["names"]), set(), set()
    for r, i, _ in E["jobs"]:
        f = sec.cache / "tags" / f"{r['accession']}.gz"
        if i not in first and f.exists():
            reports.add(r["accession"])
            key |= {
                (i, known[n])
                for k, n, _ in json.loads(gzip.decompress(f.read_bytes()))
                if k == "customer" and n in known and known[n] != i
            }
    return reports, key


# ---------------------------------------------------------------- the forecasts
def months(first=2017):
    """The last day of every month, and today."""
    out, d = [], date(first, 1, 31)
    while d < date.today():
        out.append(d.toordinal())
        n = d + timedelta(1)
        d = date(n.year + n.month // 12, n.month % 12 + 1, 1) - timedelta(1)
    return out + [date.today().toordinal()]


def line(T, F, who):
    """The forecasts of some suppliers: how far apart the outer fifths end up, how much further than with random customers, and the average miss without and with the customers. None if there are too few."""
    from assess import fifths, wider

    ok = (
        T.last.astype(bool)
        & np.isfinite(F[sales.SPEND])
        & np.isin(T.who, np.flatnonzero([i in who for i in T.ids]))
    )
    y, plain, full = T.y[ok], F[sales.PLAIN][ok], F[sales.SPEND][ok]
    q, s = np.array([sales.quarter(e + 91) for e in T.end[ok]]), T.who[ok]
    more = y - plain
    side = fifths(full - plain, q) if len(q) else np.zeros(0)
    if min((side == 1).sum(), (side == -1).sum()) < 100 or len(np.unique(s)) < 30:
        return None
    for g in np.unique(q):
        more[q == g] -= more[q == g].mean()  # against the average supplier of the quarter
    fake = [fifths(f[ok] - plain, q) for f in F[sales.RANDOM]]
    a, b = np.abs(y - plain), np.abs(y - full)
    return dict(
        suppliers=len(np.unique(s)),
        n=len(y),
        start=min(q),
        end=max(q),
        real=wider(more, [side], (q, s)),
        gap=wider(more, [side], (q, s), fake),
        plain=100 * float(a.mean()),
        full=100 * float(b.mean()),
        miss=tuple(100 * v for v in sales.sure(b - a, (q, s))),
    )


def only(T, F, who):
    """The same forecasts, only for some suppliers."""
    m = np.isin(T.who, np.flatnonzero([i in who for i in T.ids]))
    return SimpleNamespace(
        ids=T.ids, **{k: getattr(T, k)[m] for k in ("last", "y", "end", "who", "has_big")}
    ), {k: [f[m] for f in v] if isinstance(v, list) else v[m] for k, v in F.items()}


def report(D, E, first, S, sec, R, rows, found_, key, n_tag, graded, C, top):
    from assess import say

    pt = lambda x: f"{x[0]:+.1f} ({x[1]:+.1f} to {x[2]:+.1f})"
    m = R["new"]
    no = "| {} | too few | |"
    who = {r["filer"] for r in D["reports"]}
    name = lambda i: E["names"].symbol.get(i, (i,))[0]
    out = [
        "# Every company",
        "",
        "| Question | Answer | Numbers (95% range) |",
        "|---|---|---|",
        (
            f"| **Do suppliers that the first map did not have follow their customers?** | {say(m['real'])} | the outer fifths end up {pt(m['real'])} points of sales growth apart |"
            if m
            else no.format(
                "**Do suppliers that the first map did not have follow their customers?**"
            )
        ),
        (
            f"| More than random companies of the customers' industries? | {say(m['gap'])} | {pt(m['gap'])} points more |"
            if m
            else no.format("More than random companies?")
        ),
        (
            f"| Also the suppliers that have stopped reporting? | {say(R['gone']['real'])} | {pt(R['gone']['real'])} points |"
            if R["gone"]
            else no.format("Also the suppliers that have stopped reporting?")
        ),
        (
            f"| Does the small model find more of the tagged customers than the keyword search, in companies that the LLM never read? | {say(found_[1][1])} | {found_[1][0]:.0%} against {found_[0][0]:.0%}: {100 * found_[1][1][0]:+.0f} points ({100 * found_[1][1][1]:+.0f} to {100 * found_[1][1][2]:+.0f}), {len(key):,} customers tagged in {n_tag:,} reports |"
            if key
            else no.format("Does it find the tagged customers?")
        ),
        f"| Is it right? | to be graded | {graded} links from companies that the LLM never read in `grade_all.json`, without their source |",
        "",
        "## What was read",
        "",
        f"{len(D['reports']):,} annual reports of {len(who):,} companies since {min(r['filed'] for r in D['reports'])[:4]}. {len(who & E['stopped']):,} of the companies have stopped reporting, and {len(who - first):,} were not in the first map. The reports hold {len(D['texts']):,} sentences about supply with {len(D['report']):,} names of companies. One network needs {sec / 60:.0f} minutes for all of them on one GPU ({len(D['report']) / max(sec, 1e-9):,.0f} names a second). Finding the sentences took {D.get('minutes', 0):.0f} minutes.",
        "",
        "## The suppliers",
        "",
        "| Suppliers | Companies | Forecasts | Outer fifths apart, points | More than random companies | Average miss without customers | With customers | Difference |",
        "|---|---|---|---|---|---|---|---|",
    ]
    out += [
        (
            f"| {k} | {r['suppliers']:,} | {r['n']:,} | {pt(r['real'])} | {pt(r['gap'])} | {r['plain']:.2f} | {r['full']:.2f} | {r['miss'][0]:+.3f} ({r['miss'][1]:+.3f} to {r['miss'][2]:+.3f}) |"
            if r
            else f"| {k} | too few | | | | | | |"
        )
        for k, r in (
            ("**Not in the first map**", R["new"]),
            ("Have stopped reporting", R["gone"]),
            ("In the first map", R["old"]),
            ("Everybody", R["all"]),
        )
    ]
    if C:
        out += [
            "",
            "Only suppliers that the first map did not have:",
            "",
            "| | Suppliers | Forecasts | Outer fifths apart, points | More than random companies |",
            "|---|---|---|---|---|",
            *[f"| {a} | {b} | {c:,} | {pt(x)} | {pt(y)} |" for a, b, c, x, y in C],
            "",
            "The ten: " + ", ".join(name(i) for i in top) + ".",
        ]
    if rows:
        out += [
            "",
            "## Against a keyword search on the same reports",
            "",
            "| The links come from | Links | Suppliers | Over all forecasts | Only where the map names a customer | The small model is better by |",
            "|---|---|---|---|---|---|",
            *[
                f"| {w} | {r['links']:,} | {r['suppliers']} | {pt(r['all'])} | {pt(r['own']) if r['own'] else 'too few'} | {pt(r['ours']) if r['ours'] else ''} |"
                for w, r in rows.items()
            ],
        ]
    return "\n".join(
        out
        + [
            "",
            "The rules and the main tests were fixed before any result was seen. Ranges are the wider of two: quarters drawn anew, and suppliers drawn anew. This is a research result, not investment advice.",
            "",
        ]
    )


def test(sec, E, D, S, seconds, first, data=None, days=None, draws=20):
    """first: the companies whose reports taught the small model or were in the first map."""
    import proof
    from assess import carried

    names, known = E["names"], set(E["names"].cik)
    own = lambda L: sales.own_links(L, None, known)
    M = {SMALL: own(student.sells(D, S)), WORDS: own(student.sells(D, None))}
    ids = sorted(set(E["ids"]) | {x for L in M.values() for l in L for x in l[1:3]})
    print(
        "Links: " + ", ".join(f"{k.strip('*')} {len({l[1:3] for l in L}):,}" for k, L in M.items()),
        flush=True,
    )
    if data is None:
        print(f"Reading the reported numbers of {len(ids):,} companies", flush=True)
        data = sales.fetch(sec, names, ids)
    days = days or months()
    print("Making the forecasts", flush=True)
    T = sales.Table(data, M[SMALL], ids, E["industry"], days, draws)
    F = sales.forecasts(T)
    (FOLDER / "forecasts.pkl").write_bytes(
        pickle.dumps(
            (
                SimpleNamespace(ids=T.ids, who=T.who, month=T.month, m=T.m),
                {k: F[k] for k in (sales.PLAIN, sales.SPEND)},
            )
        )
    )
    everyone = set(ids)
    groups = dict(new=everyone - first, gone=set(E["stopped"]), old=first, all=everyone)
    R = {k: line(T, F, w) for k, w in groups.items()}
    C, top = carried(*only(T, F, groups["new"]), E["industry"]) if R["new"] else (None, [])
    print("The same forecasts with the keyword search", flush=True)
    rows, *_ = proof.compare(M, data, ids, E["industry"], days, main=SMALL)
    reports, key = tagged(sec, E, first)
    mine = np.array([r["accession"] in reports for r in D["reports"]])[D["report"]]
    W = {
        WORDS: student.by_words(D, np.flatnonzero(mine)),
        SMALL: student.by_model(D, np.flatnonzero(mine), S),
    }
    F2 = [student.found(W[w], W[WORDS], key) for w in (WORDS, SMALL)] if key else None
    fresh = np.flatnonzero(np.array([r["filer"] not in first for r in D["reports"]])[D["report"]])
    graded = student.grading(
        D,
        {SMALL: student.by_model(D, fresh, S), WORDS: student.by_words(D, fresh)},
        100,
        name="grade_all",
        key="grade_all_key",
    )
    text = report(D, E, first, S, seconds, R, rows, F2, key, len(reports), graded, C, top)
    Path("everyone.md").write_text(text, encoding="utf-8")
    print("\n" + text)
    return R, rows, M


def run(step, sec, contact, since=SINCE):
    E = everybody(sec, since)
    if step == "fetch":
        if shutil.disk_usage(".").free < 10e9:
            raise SystemExit("The disk needs 10 GB of free space for this.")
        return fetch(sec, contact, E)
    D = sentences(sec, E)
    if step == "read":
        return read(D)
    first = {r["filer"] for r in pickle.loads((FOLDER / "examples.pkl").read_bytes())["reports"]}
    S, seconds = scores(D)
    return test(sec, E, D, S, seconds, first)
