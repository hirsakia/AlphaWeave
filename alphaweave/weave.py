"""Builds the supply web: reads filings, keeps links that pass every check, walks upstream from a stock, and ranks what matters."""

import hashlib, json, re, sqlite3
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import links as L
from sec import parallel

KEEP = 0.5  # lowest accepted answer to the model's own yes/no check


class Store:
    """Remembers every answer of the model, so a stopped run goes on where it was, and a sentence repeated each year is read once."""

    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute("create table if not exists a (k text primary key, v text)")

    def fill(self, kind, model, texts, answer, chunk=1536):
        keys = [hashlib.sha1(f"{kind}|{model}|{t}".encode()).hexdigest() for t in texts]
        have = {}
        for i in range(0, len(keys), 500):
            part = keys[i : i + 500]
            have.update(
                self.db.execute(
                    f"select k, v from a where k in ({','.join('?' * len(part))})", part
                ).fetchall()
            )
        todo = list({k: t for k, t in zip(keys, texts) if k not in have}.items())
        for i in range(0, len(todo), chunk):
            part = todo[i : i + chunk]
            new = {k: json.dumps(v) for (k, _), v in zip(part, answer([t for _, t in part]))}
            self.db.executemany("insert or replace into a values (?, ?)", new.items())
            self.db.commit()
            have.update(new)
        return [json.loads(have[k]) for k in keys]


class Weave:
    def __init__(self, sec, companies, reader, folder="data"):
        Path(folder).mkdir(exist_ok=True)
        self.sec, self.names, self.reader, self.store = (
            sec,
            companies,
            reader,
            Store(Path(folder) / "answers.db"),
        )
        self.model, self.shelf = reader.name if reader else "", None

    # ------------------------------------------------------------ from filings to links
    def read(self, jobs, rule=False):
        """jobs: [(filing, filer id, filer name, mention pattern or None)]. Returns one dict per link."""
        got = parallel(lambda j: L.passages(self.sec.text(j[0]), j[2], self.names, j[3]), jobs)
        todo = [(j, p) for j, ps in got for p in ps or []]
        print(f"  {len(jobs)} filings, {len(todo):,} passages to read", flush=True)
        asks = [L.ASK.format(filer=j[2], **p) for j, p in todo]
        answers = self.store.fill("ask", self.model, asks, lambda t: self.reader.write(L.SYSTEM, t))
        out = []
        for (j, p), a in zip(todo, answers):
            found = [(x, "model") for x in L.checked(L.parse(a), p, j[1], self.names)]
            if rule:
                found += [(x, "rule") for x in L.by_rule(p, j[1], self.names)]
            for x, how in found:
                me, other = (j[1], j[2]), (x["id"], x["name"])
                s, c = (other, me) if x["role"] == "supplier" else (me, other)
                out.append(
                    dict(
                        supplier=s[0],
                        supplier_name=s[1],
                        customer=c[0],
                        customer_name=c[1],
                        what=x["what"],
                        share=share(p["sentence"], x["written"]),
                        sole=bool(L.SOLE.search(p["sentence"])),
                        how=how,
                        filer=j[1],
                        filed=j[0]["filed"],
                        period=j[0]["period"],
                        url=j[0]["url"],
                        accession=j[0]["accession"],
                        heading=p["heading"],
                        sentence=p["sentence"],
                        before=p["before"],
                        written=x["written"],
                    )
                )

        # The second look: a plain yes/no question about each link.
        def question(e):
            filer = e["supplier_name"] if e["filer"] == e["supplier"] else e["customer_name"]
            named = dict(
                supplier=e["written"] if e["filer"] != e["supplier"] else filer,
                customer=e["written"] if e["filer"] == e["supplier"] else filer,
            )
            return L.CHECK.format(filer=filer, before=e["before"], sentence=e["sentence"], **named)

        ps = self.store.fill(
            "check",
            self.model,
            [question(e) for e in out],
            lambda t: self.reader.yes_probability(L.SYSTEM, t),
        )
        for e, p in zip(out, ps):
            e["p"] = round(p, 3)
        return out

    def cik(self, cid):
        return self.names.cik.get(cid)

    def own_reports(self, ids, n=1):
        """Reading jobs for the newest n annual reports of each company that files with the SEC."""
        res = parallel(
            lambda i: self.sec.annual_reports(self.cik(i), n), [i for i in ids if self.cik(i)]
        )
        return [(f, i, self.names.symbol.get(i, (i,))[0], None) for i, fs in res for f in fs or []]

    def about(self, cid, field):
        d = (
            self.sec.json(
                f"sub{self.cik(cid)}",
                f"https://data.sec.gov/submissions/CIK{self.cik(cid):010d}.json",
            )
            if self.cik(cid)
            else None
        )
        return (d or {}).get(field) or ""

    def who_names(self, ids, limit=150, months=15):
        """Reading jobs for companies whose annual report names any of these, best matches first, from the SEC's full-text search.
        Banks, insurers and property companies name everybody, so they are left out; so are drug developers, unless the company itself is in health care.
        """
        end, start = date.today(), date.today() - timedelta(days=int(30.4 * months))
        back, out, seen = {}, [], set(ids)
        for t, c in self.names.cik.items():
            back.setdefault(c, t)  # the first ticker of a company is its main one
        for cid in ids:
            sic, hits, score = self.about(cid, "sic"), {}, defaultdict(float)
            health = sic[:2] in ("28", "38", "80") or sic in ("5122", "5047", "5912", "6324")
            for a in self.names.search_names(cid):
                for q in (
                    f'"sales to {a}"',
                    f'"{a}" "10 or more"',
                    f'"{a}" "largest customers"',
                ):  # the search does not accept a percent sign
                    for k, h in enumerate(self.sec.search(q, start.isoformat(), end.isoformat())):
                        if h["sic"].startswith("6") or (
                            not health and h["sic"] in ("2833", "2834", "2835", "2836", "8731")
                        ):
                            continue
                        hits.setdefault(h["cik"], h)
                        score[h["cik"]] += 1 / (10 + k)  # high in several searches is best
            for h in sorted(hits.values(), key=lambda h: -score[h["cik"]])[:limit]:
                i = back.get(h["cik"]) or h["ticker"] or h["name"].lower()
                if i not in seen:
                    seen.add(i)
                    out.append((h, i, self.names.symbol.get(i, (h["name"].title(),))[0]))
        if self.sec.skipped:
            print(f"  {self.sec.skipped} searches got no answer from the SEC and were skipped")
            self.sec.skipped = 0
        return out

    def library(self, tickers):
        """The newest annual report of every company in a list, downloaded once. It is searched here, so it works when the SEC's search does not."""
        if self.shelf is None:
            print(
                f"  Fetching the latest annual reports of {len(tickers)} companies. The first time takes several minutes.",
                flush=True,
            )
            jobs = self.own_reports(tickers)
            got = parallel(lambda j: " ".join(self.sec.text(j[0])), jobs)
            self.shelf = [(j[0], j[1], j[2], t) for j, t in got if t]
        return self.shelf

    def named_by(self, ids, tickers):
        """Reading jobs for every report, from the library or from the search, that names one of these companies."""
        pat = L.mention_pattern(self.names, ids)
        jobs = {
            i: (f, i, n, pat)
            for f, i, n, t in self.library(tickers)
            if i not in ids and L.mentions(t, pat)
        }
        shelf = len(jobs)
        for f, i, n in self.who_names(ids):
            jobs.setdefault(i, (f, i, n, pat))
        print(
            f"  {shelf} large companies and {len(jobs) - shelf} others mention {'it' if len(ids) == 1 else 'one of them'}",
            flush=True,
        )
        return list(jobs.values())

    # ------------------------------------------------------------ from one stock to its supply tree
    def find(self, seed, tickers, hops=2, width=30):
        if not self.cik(seed):
            raise SystemExit(f"{seed} has no annual report at the SEC. Use a US ticker.")
        edges, done, level = [], set(), [seed]
        for hop in range(hops):
            print(
                f"Step {hop + 1}: what {'does ' + seed if hop == 0 else 'do its ' + str(len(level)) + ' suppliers'} depend on?",
                flush=True,
            )
            done |= set(level)
            edges += self.read(
                self.own_reports(level, 2 if hop == 0 else 1) + self.named_by(level, tickers)
            )
            strong = best(current(edges))
            count = defaultdict(int)
            for e in strong:
                count[e["supplier"]] += 1
            direct = {e["supplier"] for e in strong if e["customer"] in level}
            level = sorted((i for i in direct if i not in done), key=lambda i: (-count[i], i))[
                :width
            ]
            print(f"  {len(direct)} suppliers found", flush=True)
            if not level:
                break
        for r in rank(
            edges, seed
        ):  # when no sentence says what a supplier provides, its industry is the next best thing
            if not r["what"]:
                industry = self.about(r["id"], "sicDescription").lower()
                for e in edges:
                    if e["supplier"] == r["id"]:
                        e["industry"] = industry
        return edges


def share(sentence, name):
    """The percentage stated for a company, when the sentence leaves no doubt about which one it belongs to."""
    pct = re.findall(r"(\d{1,3}(?:\.\d+)?)\s?%", sentence)
    return (
        float(pct[0])
        if len(pct) == 1 and len(L.names_in(sentence)) <= 2 and float(pct[0]) <= 100
        else None
    )


def best(edges, keep=KEEP, how="model"):
    """One link per pair of companies: the best-supported sentence, with everything learned about the pair."""
    pair, parts = {}, defaultdict(list)
    for e in edges:
        if e["p"] >= keep and e["how"] == how and e["supplier"] != e["customer"]:
            k = (e["supplier"], e["customer"])
            b = pair.get(k)
            if e["what"] and e["what"].lower() not in [w.lower() for w in parts[k]]:
                parts[k].append(e["what"])
            if b is None:
                pair[k] = dict(e, sources=1)
                continue
            new = dict(e if (bool(e["what"]), e["p"]) > (bool(b["what"]), b["p"]) else b)
            new.update(
                sources=b["sources"] + 1,
                sole=b["sole"] or e["sole"],
                share=b["share"] if b["share"] is not None else e["share"],
            )
            pair[k] = new
    for k, e in pair.items():
        e["what"] = ", ".join(
            ([e["what"]] if e["what"] else [])
            + [w for w in parts[k] if w.lower() != e["what"].lower()][:2]
        )
    return list(pair.values())


def current(edges):
    """Of each company's own reports, only the newest one says how things are now."""
    newest = {}
    for e in edges:
        newest[e["filer"]] = max(newest.get(e["filer"], ""), e["filed"])
    return [e for e in edges if e["filed"] == newest[e["filer"]]]


def rank(edges, seed):
    """What to follow for a stock. Three plain reasons count: the company names it, it is a sole source, and other suppliers stand on it too."""
    E = best(current(edges))
    up = defaultdict(dict)
    for e in E:
        up[e["customer"]][e["supplier"]] = e
    direct = set(up[seed])
    rows = {}
    for x in direct | {s for d in direct for s in up[d]}:
        if x == seed:
            continue
        behind = sorted(d for d in direct if d != x and x in up[d])
        e = up[seed].get(x)
        if (
            not e and len(behind) < 2
        ):  # one step further away and behind a single supplier: leave it out
            continue
        any_e = e or up[behind[0]][x]
        score = (
            (1 if e else 0)
            + (0.5 if e and e["what"] else 0)
            + (1 if e and e["sole"] else 0)
            + 0.5 * len(behind)
        )
        rows[x] = dict(
            id=x,
            name=any_e["supplier_name"],
            named=bool(e),
            sole=bool(e and e["sole"]),
            behind=behind,
            score=score,
            what=(e or max((up[d][x] for d in behind), key=lambda q: q["p"] * bool(q["what"]))).get(
                "what", ""
            ),
            industry=any_e.get("industry", ""),
            edge=any_e,
        )
    return sorted(rows.values(), key=lambda r: (-r["score"], -r["edge"]["sources"], r["name"]))


def changes(weave, edges, seed):
    """Suppliers that appear in only one of the stock's last two reports. A name counts as gone only if it is nowhere in the new text."""
    reports = weave.sec.annual_reports(weave.cik(seed), 2)
    if len(reports) < 2:
        return [], []
    text = [" " + L.squash(" ".join(weave.sec.text(r))) + " " for r in reports]
    new, gone = {}, {}
    for e in edges:
        if e["filer"] == seed and e["customer"] == seed and e["p"] >= KEEP and e["how"] == "model":
            w = f" {L.squash(e['written'])} "
            if e["accession"] == reports[0]["accession"] and w not in text[1]:
                new[e["supplier"]] = e
            if e["accession"] == reports[1]["accession"] and w not in text[0]:
                gone[e["supplier"]] = e
    return list(new.values()), list(gone.values())
