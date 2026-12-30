"""AlphaWeave: give it a stock, and it finds what the company is built from.

python alphaweave.py find NVDA            who supplies it, who stands behind them, and what changed since last year
python alphaweave.py theme "liquid cooling" "data center"    stocks whose reports talk about a theme
python alphaweave.py follow NVDA          only what is unusual in its web right now
python alphaweave.py map                  the whole S&P 500 (about an hour), and a sheet to check the links by hand
python alphaweave.py score                how many links are right, from the sheet you marked
python alphaweave.py check                look up evidence (RAG) for the same links, and make a page with the ones in dispute
python alphaweave.py result               who was right, from your marks on that page
python alphaweave.py history              the same companies back to 2018 (many hours; it can be stopped and started)
python alphaweave.py pipeline             the whole chain: links, sales forecasts, which suppliers to buy, how much of each, and a dated record
python alphaweave.py update               read the annual reports that came out since the last time (month.sh does this and everything after it)
python alphaweave.py retrain              what is retraining worth? once, every year or every month, on all the past or only the last years
python alphaweave.py assess               what holds, and what does not? every claim about the chain, checked once more
python alphaweave.py proof                does the AI matter (tags, keywords, first and second map), and does the market already know (the stock on report days)?
python alphaweave.py student              a small model that learns to read from the LLM (student.sh trains it first)
python alphaweave.py everyone             the small model reads every US company, also those that are gone (everyone.sh does all of it)
python alphaweave.py alpha                do the changes from one annual report to the next earn money? (alpha.sh waits for everyone.sh and then does it)
python alphaweave.py century              the tail-risk sizes on 49 US industries since 1926
python alphaweave.py invest               the first investor, without the sales forecasts: buy the suppliers of the companies that rose
python alphaweave.py tags                 check the big customers against the names that companies tag themselves
python alphaweave.py verify               check every link with looked-up evidence. Start one for each GPU
python alphaweave.py checked              what the new check changed, and how often it is right
python alphaweave.py trial                which way of checking links works best? every way judges the same links
python alphaweave.py test                 does partners' news reach the stock?
"""

import argparse, json, os
from datetime import date, timedelta
from pathlib import Path

from follow import alerts, prices
from names import Companies
from page import write_page
from research import report, score_sheet, write_sheet
from sec import Sec, parallel
from weave import KEEP, Weave, best, changes, rank

DATA = Path("data")


def save(edges, name):
    DATA.mkdir(exist_ok=True)
    (DATA / f"{name}.json").write_text(json.dumps(edges))


def load(name):
    f = DATA / f"{name}.json"
    return json.loads(f.read_text()) if f.exists() else []


def tree(edges, seed, names, fresh, gone):
    show = names.symbol[seed][0]
    R = rank(edges, seed)
    direct, hidden = [r for r in R if r["named"]], [r for r in R if not r["named"]]
    print(f"\n{show} is built from {len(direct)} suppliers:")
    for r in direct[:25]:
        more = (
            [r["what"] or r["industry"] and f"({r['industry']})"] * bool(r["what"] or r["industry"])
            + ["sole or limited source"] * r["sole"]
            + [f"behind {len(r['behind'])} of its other suppliers"] * bool(r["behind"])
        )
        print(f"  {r['name'][:32]:33s}{'; '.join(more)}")
    if hidden:
        print(f"\nHidden behind them (never named by {show} as a supplier):")
        for r in hidden[:12]:
            gives = r["what"] or r["industry"] and f"({r['industry']})"
            print(
                f"  {r['name'][:32]:33s}{gives + ', to ' if gives else 'supplies '}{', '.join(names.symbol.get(b, (b,))[0] for b in r['behind'][:5])}"
            )
    for title, es in (("Named for the first time this year", fresh), ("No longer named", gone)):
        if es:
            print(f"\n{title}: " + ", ".join(e["supplier_name"] for e in es))


def recent(edges, seed, names):
    """Unusual moves in the last ten trading days, for the companies worth following."""
    ids = {r["id"]: names.symbol.get(r["id"], ("", ""))[1] for r in rank(edges, seed)[:25]}
    px = prices(
        [s for s in ids.values() if s] + [names.symbol[seed][1]],
        (date.today() - timedelta(days=900)).isoformat(),
    )
    back, out = {s: i for i, s in ids.items() if s}, {}
    for d, s, move, z in alerts(px[[c for c in px.columns if c in back or c == "SPY"]]):
        out.setdefault(
            back[s],
            f"{move:+.0%} against the market on {d:%b %d}, {abs(z):.0f} times its usual move".replace(
                " 0", " "
            ),
        )
    return out, sum(1 for s in ids.values() if s and s in px.columns and px[s].notna().any())


def all_links(names, tagged=True):
    """Every link that was read, this year and in earlier years, with the new check in place of the old one as far as it has been done, and with the customers that companies tag themselves."""
    import verify

    E = verify.Ids(names).tidy(load("history") + load("map"))
    C = verify.load()
    return verify.apply(E, C, (load("tags_all") or {}) if tagged else None, names) if C else E


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "do",
        choices=[
            "find",
            "theme",
            "follow",
            "map",
            "score",
            "check",
            "result",
            "history",
            "test",
            "invest",
            "tags",
            "trial",
            "verify",
            "checked",
            "pipeline",
            "assess",
            "century",
            "update",
            "retrain",
            "proof",
            "student",
            "everyone",
            "alpha",
            "risk",
        ],
    )
    p.add_argument("words", nargs="*")
    p.add_argument("--hops", type=int, default=2)
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--batch", type=int, default=24)
    p.add_argument(
        "--companies", type=int, default=0, help="map only the first so many companies, for a trial"
    )
    p.add_argument("--since", default="2018-01-01")
    p.add_argument(
        "--step",
        choices=["examples", "train", "judge", "fetch", "read", "test"],
        default="judge",
        help="student and everyone: one part of it",
    )
    p.add_argument(
        "--new", action="store_true", help="verify: only links that no earlier run has checked"
    )
    a = p.parse_args()
    if a.do == "score":
        return score_sheet()
    if a.do == "century":
        import century

        century.run()
        return
    if a.do == "result":
        import marking

        return marking.result(json.loads((DATA / "check.json").read_text()))
    sec = Sec(
        os.environ.get("SEC_CONTACT", ""),
        per_second=(
            2 if a.do in ("check", "trial", "invest", "verify") else 5 if a.do == "tags" else 7
        ),
    )  # the SEC allows 10 a second, and a longer run may be going on
    names = Companies(sec.companies())

    def reader():
        from reader import Reader

        return Weave(sec, names, Reader(a.model, a.batch))

    if a.do == "everyone":
        import everyone

        everyone.run(a.step, sec, os.environ.get("SEC_CONTACT", ""), a.since)
        return

    if a.do == "alpha":
        import alpha

        alpha.main(sec, os.environ.get("SEC_CONTACT", ""), a.since)
        return

    if a.do == "risk":
        import risk

        risk.main(sec, os.environ.get("SEC_CONTACT", ""), a.since)
        return

    if a.do == "student" and a.step != "judge":
        import student

        D = student.prepare(load, names, sec, a.since)
        if a.step == "train":
            student.work(D)
        return

    if a.do == "check":
        import marking
        from evidence import Models, review
        from reader import Reader, leave_room

        leave_room()
        S = marking.sheet_links(load("map"))
        done, notes = DATA / "check.json", DATA / "check_notes.json"
        print(f"RAG checks the {len(S)} links of label_me.csv")
        E = review(
            [dict(r["link"]) for r in S],
            sec,
            names,
            Models,
            lambda: Reader(a.model, a.batch),
            notes=notes,
        )
        for r, e in zip(S, E):
            r["link"] = e
        done.write_text(json.dumps(S))
        marking.write_page(S)
        return

    if a.do == "tags":
        import tags

        E = load("history") + load("map")
        old = load("tags_all") or {}
        new = [e for e in E if e["accession"] not in old]
        print(
            f"Reading the tags of {len({e['accession'] for e in new}):,} annual reports", flush=True
        )
        T = {**old, **tags.collect(new, sec, names)}
        save(T, "tags_all")
        tags.compare(all_links(names, tagged=False), T, names)
        return
    if a.do in ("verify", "checked"):
        import verify

        E = verify.Ids(names).tidy(load("history") + load("map"))
        if a.do == "verify":
            from evidence import Models
            from reader import Reader, leave_room

            leave_room(1.5)
            verify.work(E, sec, names, Models, lambda: Reader(a.model, a.batch), new=a.new)
        else:
            C = verify.load()
            print(
                f"{len(C):,} pairs of companies were checked, {sum(r['way'] == 'thought' for r in C):,} of them with time to think"
            )
            after = all_links(names)
            verify.compare(E, after)
            save(after, "links")
            verify.score(C)
        return
    if a.do == "trial":
        import marking, trial
        from evidence import Models
        from reader import Reader, leave_room

        leave_room()
        S = trial.sample(load("map"), marking.sheet_links(load("map")))
        print(f"Every way of checking judges the same {len(S)} links")
        trial.run(S, sec, names, Models, lambda name: Reader(name or a.model, a.batch))
        return

    if a.do == "theme":
        start = (date.today() - timedelta(days=450)).isoformat()
        hits = {}
        for i, w in enumerate(a.words):
            for rank_, h in enumerate(sec.search(f'"{w}"', start, date.today().isoformat())):
                hits.setdefault(h["cik"], [h, 0])
                hits[h["cik"]][1] += 1 / (rank_ + 10)
        print(f"Annual reports that talk about {', '.join(a.words)}:")
        for h, s in sorted(hits.values(), key=lambda x: -x[1])[:25]:
            print(f"  {h['ticker'] or '-':8s}{h['name'].title()[:44]:46s}filed {h['filed']}")
        return

    tickers = [
        t for t in Path(__file__).with_name("sp500.txt").read_text().split() if t in names.cik
    ]
    tickers = tickers[: a.companies or None]
    if a.do in ("find", "follow"):
        w = None
        for seed in [w.upper() for w in a.words] or ["NVDA"]:
            edges = load(f"web_{seed}")
            if a.do == "find" or not edges:
                w = w or reader()
                edges = w.find(seed, tickers, a.hops)
                save(edges, f"web_{seed}")
                fresh, gone = changes(w, edges, seed)
                save([fresh, gone], f"changes_{seed}")
            fresh, gone = load(f"changes_{seed}") or ([], [])
            try:
                news, watched = recent(edges, seed, names)
            except Exception as e:
                news, watched = {}, 0
                print(
                    f"No prices today ({type(e).__name__}: {str(e)[:80]}). The web itself is not affected."
                )
            show = names.symbol[seed][0]
            if a.do == "find":
                tree(edges, seed, names, fresh, gone)
            print(
                f"\nWatching {watched} companies behind {show}: "
                + (
                    f"{len(news)} did something unusual in the last 10 trading days"
                    if news
                    else "nothing unusual in the last 10 trading days"
                )
            )
            for i, t in news.items():
                print(f"  {names.symbol.get(i, (i,))[0]}: {t}")
            print(
                f"\nPage with the map and every proof: {write_page(edges, seed, show, names.symbol, fresh, gone, news)}"
            )
        return

    if a.do == "update":
        H = load("history")
        old = H + load("map")
        f = DATA / "read.json"
        seen = set(json.loads(f.read_text())) if f.exists() else {e["accession"] for e in old}
        if not old:
            raise SystemExit("Run the map first.")
        known = sorted({e["filer"] for e in old if e["filer"] in names.cik} | set(tickers))
        order = {t: i for i, (_, t, _) in enumerate(sec.companies())}
        big = sorted(tickers, key=lambda t: order.get(t, 1e9))[:100]
        print(
            f"Looking for new annual reports of {len(known):,} companies, and of others that name one of the {len(big)} largest",
            flush=True,
        )
        jobs = {
            r["accession"]: (r, i, names.symbol.get(i, (i,))[0], None)
            for i, rs in parallel(lambda i: sec.annual_reports(names.cik[i], 1, a.since), known)
            for r in rs or []
        }
        for r, i, name in Weave(sec, names, None).who_names(big, months=2):
            jobs.setdefault(r["accession"], (r, i, name, None))
        jobs = [j for k, j in sorted(jobs.items()) if k not in seen]
        print(
            f"{len(jobs):,} reports to read"
            + (f", the newest from {max(j[0]['filed'] for j in jobs)}" if jobs else ""),
            flush=True,
        )
        if jobs:
            w = reader()
        for i in range(0, len(jobs), 100):
            part = jobs[i : i + 100]
            H += w.read(part)
            save(H, "history")
            seen |= {j[0]["accession"] for j in part}
            f.write_text(json.dumps(sorted(seen)))
        return

    if a.do == "map":
        w = reader()
        print(f"Latest annual reports of {len(tickers)} companies")
        edges = w.read(w.own_reports(tickers), rule=True)
        save(edges, "map_own")
        order = {
            t: i for i, (_, t, _) in enumerate(sec.companies())
        }  # smaller suppliers are most likely to name the largest customers
        big = sorted(tickers, key=lambda t: order.get(t, 1e9))[: 100 if not a.companies else 5]
        print(f"Other companies that name one of the {len(big)} largest as a customer")
        own = set(tickers)
        edges += w.read([j for j in w.named_by(big, tickers) if j[1] not in own], rule=True)
        save(edges, "map")
        B = best(edges)
        n = write_sheet(edges)
        print(
            f"\n{len(B):,} supplier links between {len({x for e in B for x in (e['supplier'], e['customer'])}):,} companies"
        )
        top = {}
        for (
            e
        ) in edges:  # only what a company says about itself, not a supplier's own list of customers
            if e["how"] == "model" and e["p"] >= KEEP and e["filer"] == e["customer"]:
                top.setdefault(e["supplier_name"], set()).add(e["customer"])
        print(
            "Suppliers that the most companies say they depend on: "
            + ", ".join(
                f"{k} ({len(v)})" for k, v in sorted(top.items(), key=lambda x: -len(x[1]))[:12]
            )
        )
        print(
            f"\nPlease check {n} links by hand: open label_me.csv, write y or n in the second column, then run: python alphaweave.py score"
        )
    elif a.do == "history":
        now = load("map")
        if not now:
            raise SystemExit("Run the map first.")
        w = reader()
        filers = sorted(
            {
                e["filer"]
                for e in now
                if e["p"] >= KEEP and e["how"] == "model" and w.cik(e["filer"])
            }
        )
        print(f"Earlier annual reports of {len(filers)} companies, back to {a.since}")
        jobs = [
            (f, i, names.symbol.get(i, (i,))[0], None)
            for i, fs in parallel(lambda i: sec.annual_reports(w.cik(i), 12, a.since), filers)
            for f in fs or []
        ]
        edges = []
        for i in range(0, len(jobs), 200):
            print(f"filings {i + 1} to {min(i + 200, len(jobs))} of {len(jobs)}", flush=True)
            edges += w.read(jobs[i : i + 200])
            save(edges, "history")
    elif a.do in ("test", "invest", "pipeline", "assess", "retrain", "proof", "student"):
        import invest

        edges = all_links(names)
        if not edges:
            raise SystemExit("Run the map first, and the history for a test over many years.")
        if a.do == "proof":
            import proof, verify
            from sales import own_links

            first = verify.Ids(names).tidy(load("history") + load("map"))
            W = proof.keyword_links(first, names, sec, a.since)
            M = proof.maps(first, verify.load(), load("tags_all"), names, W)
            ids = {x for L in M.values() for l in L for x in l[1:3]}
            mine = {x for l in M[proof.OURS] for x in l[1:3]}
        if a.do == "student":
            import student, verify

            D = student.prepare(load, names, sec, a.since)
        chain = a.do in ("pipeline", "assess", "retrain", "proof", "student")
        if a.do == "proof":
            pass
        elif chain:
            from sales import own_links

            ids = {x for l in own_links(edges, load("tags_all"), set(names.cik)) for x in l[1:3]}
        else:
            ids = {x for e in best(edges) for x in (e["supplier"], e["customer"])}
        sym = {
            i: names.symbol[i][1]
            for i in ids
            if i in names.symbol and names.symbol[i][1] and "." not in names.symbol[i][1]
        }
        if a.do == "proof":  # prices only for our own links
            sym = {i: s for i, s in sym.items() if i in mine}
        print(f"Loading the prices of {len(sym):,} companies", flush=True)
        px = prices(sorted(set(sym.values())), "2017-01-01", "data/prices_long.csv.gz")
        px = (
            px[
                ["SPY"]
                + [s for s in dict.fromkeys(sym.values()) if s in px and px[s].notna().sum() > 300]
            ]
            .rename(columns={s: i for i, s in sym.items()})
            .loc["2017" if chain else a.since :]
        )
        print("Looking up the industries", flush=True)
        sic = dict(
            parallel(
                lambda i: (
                    sec.json(
                        f"sub{names.cik[i]}",
                        f"https://data.sec.gov/submissions/CIK{names.cik[i]:010d}.json",
                        days=90,
                    )
                    or {}
                ).get("sic", "")[:2],
                [i for i in (sorted(ids) if chain else px.columns) if i in names.cik],
            )
        )
        sic = {k: v or "" for k, v in sic.items()}
        bill = prices(["^IRX"], "2017-01-01", "data/bill.csv.gz").get(
            "^IRX"
        )  # what cash earns, in percent a year
        bill = None if bill is None or bill.notna().sum() < 100 else bill.dropna()
        if a.do == "pipeline":
            import pipeline

            pipeline.run(edges, load("tags_all"), px, sic, names, sec, bill=bill)
            return
        if a.do == "student":
            from sales import own_links

            sector = lambda ids: {
                i: s or ""
                for i, s in parallel(
                    lambda i: (
                        sec.json(
                            f"sub{names.cik[i]}",
                            f"https://data.sec.gov/submissions/CIK{names.cik[i]:010d}.json",
                            days=90,
                        )
                        or {}
                    ).get("sic", "")[:2],
                    [i for i in ids if i in names.cik],
                )
            }
            student.run(
                D,
                verify.Ids(names).tidy(load("history") + load("map")),
                verify.load(),
                load("tags_all"),
                names,
                industry=sector,
                px=px,
                ours=own_links(edges, load("tags_all"), set(names.cik)),
                sec=sec,
            )
            return
        if a.do == "proof":
            proof.run(first, verify.load(), load("tags_all"), names, sec, px, sic, W)
            return
        if a.do == "retrain":
            import assess, pipeline

            _, T, F, *_ = pipeline.predict(edges, load("tags_all"), px, sic, names, sec, draws=1)
            assess.retrain(T, F)
            return
        if a.do == "assess":
            import assess, pipeline

            px, T, F, *_ = pipeline.predict(edges, load("tags_all"), px, sic, names, sec)
            print("Checking every claim (a few minutes)", flush=True)
            assess.run(
                T,
                F,
                px,
                bill,
                prices(["RSP", "IWM"], "2017-01-01", "data/funds.csv.gz"),
                sic,
                names,
            )
            return
        if a.do == "test":
            report(edges, px, sic)
        invest.invest(edges, px, sic, names, bill)


if __name__ == "__main__":
    main()
