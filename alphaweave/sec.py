"""Reads the SEC's public filings: company list, annual reports as plain paragraphs, and full-text search."""

import gzip, json, re, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import lxml.html
import requests

ANNUAL = (
    "10-K",
    "10-KT",
    "20-F",
)  # 20-F is the annual report of foreign companies such as TSMC and ASML
BLOCK = {
    "p",
    "div",
    "li",
    "tr",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "table",
    "ul",
    "ol",
    "br",
    "hr",
    "body",
    "section",
}
SKIP = {"script", "style", "head", "title"}


def paragraphs(html):
    """The visible text of a filing, one string per paragraph. Table rows become one line, cells joined by ' | '."""
    if isinstance(html, str):
        html = html.encode("utf-8", "ignore")
    root = lxml.html.fromstring(html, parser=lxml.html.HTMLParser(huge_tree=True, encoding="utf-8"))
    out, buf = [], []

    def flush():
        s = re.sub(r"\s+", " ", "".join(buf).replace("\u200b", "")).strip(" |")
        buf.clear()
        if s:
            out.append(re.sub(r"(\s*\|\s*)+", " | ", s))

    # An explicit stack, because filings nest deeper than Python's recursion limit.
    stack = [(root, False)]
    while stack:
        node, leaving = stack.pop()
        tag = node.tag.lower() if isinstance(node.tag, str) else ""
        if leaving:
            if tag in BLOCK:
                flush()
            elif tag in ("td", "th"):
                buf.append(" | ")
            if node.tail:
                buf.append(node.tail)
            continue
        hidden = (
            "display:none" in (node.get("style") or "").replace(" ", "").lower() if tag else True
        )
        if not tag or tag in SKIP or tag.endswith("ix:header") or tag == "header" or hidden:
            if node.tail:
                buf.append(node.tail)
            continue
        if tag in BLOCK:
            flush()
        if node.text:
            buf.append(node.text)
        stack.append((node, True))
        stack.extend((c, False) for c in reversed(node))
    flush()
    # A sentence cut by a page break: glue it to its other half, dropping page numbers between them.
    joined = []
    for s in out:
        if re.fullmatch(r"(page )?[\divxl]{1,4}|table of contents", s, re.I):
            continue
        if (
            joined
            and " | " not in s
            and " | " not in joined[-1]
            and re.search(r"[a-z,;]$", joined[-1])
            and re.match(r"[a-z(]", s)
            and len(joined[-1]) > 60
        ):
            joined[-1] += " " + s
        else:
            joined.append(s)
    return joined


def store(path, data):
    """Write to a side file first, so another thread or a stopped run never sees half a file."""
    side = path.with_name(f"{path.name}.{threading.get_ident()}")
    side.write_bytes(gzip.compress(data.encode()))
    side.replace(path)


class Sec:
    def __init__(self, contact, cache="cache", per_second=7):
        if not contact or "@" not in contact:
            raise SystemExit(
                "The SEC asks every program for a contact address. Set SEC_CONTACT=you@example.com and run again."
            )
        self.s = requests.Session()
        self.s.headers.update(
            {
                "User-Agent": f"AlphaWeave student research {contact}",
                "Accept-Encoding": "gzip, deflate",
            }
        )
        self.cache, self.gap, self.lock, self.next = (
            Path(cache),
            1 / per_second,
            threading.Lock(),
            0.0,
        )
        self.skipped = 0
        for d in ("json", "text"):
            (self.cache / d).mkdir(parents=True, exist_ok=True)

    def get(self, url, waits=(0, 2, 10, 60), **params):
        for wait in waits:
            time.sleep(wait)
            with self.lock:  # one shared clock for all threads
                now = time.time()
                self.next = max(self.next, now) + self.gap
                pause = self.next - self.gap - now
            time.sleep(max(0, pause))
            try:
                r = self.s.get(url, params=params or None, timeout=60)
            except requests.RequestException as e:
                err = str(e)[:120]
                continue
            if r.status_code == 404:
                return None
            if r.ok:
                return r
            err = f"HTTP {r.status_code}"
        raise RuntimeError(f"SEC did not answer: {url} ({err})")

    def json(self, name, url, days=7, waits=(0, 2, 10, 60), **params):
        f = self.cache / "json" / f"{name}.json.gz"
        if f.exists() and time.time() - f.stat().st_mtime < days * 86400:
            return json.loads(gzip.decompress(f.read_bytes()))
        r = self.get(url, waits, **params)
        d = r.json() if r is not None else None
        store(f, json.dumps(d))
        return d

    def companies(self):
        """[(cik, ticker, name)] of every company with a US ticker, largest first."""
        d = self.json("company_tickers", "https://www.sec.gov/files/company_tickers.json", days=30)
        return [(int(v["cik_str"]), v["ticker"].upper(), v["title"]) for v in d.values()]

    def annual_reports(self, cik, n=2, since="2000-01-01"):
        """The newest n annual reports: [{cik, accession, form, filed, period, url}], newest first."""
        d = self.json(f"sub{cik}", f"https://data.sec.gov/submissions/CIK{cik:010d}.json")
        if not d:
            return []
        blocks, out, seen = [d["filings"]["recent"]], [], set()
        older = [
            f["name"] for f in d["filings"].get("files") or [] if f.get("filingTo", "9999") >= since
        ]
        while blocks and len(out) < n:
            b = blocks.pop(0)
            for form, acc, filed, period, doc in zip(
                b["form"],
                b["accessionNumber"],
                b["filingDate"],
                b["reportDate"],
                b["primaryDocument"],
            ):
                if (
                    form in ANNUAL
                    and doc
                    and filed >= since
                    and period not in seen
                    and doc.lower().endswith((".htm", ".html", ".txt"))
                ):
                    seen.add(period)
                    out.append(
                        dict(
                            cik=cik,
                            accession=acc,
                            form=form,
                            filed=filed,
                            period=period,
                            url=f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{doc}",
                        )
                    )
            if len(out) < n and older:
                name = older.pop(0)
                blocks.append(
                    self.json(
                        name.removesuffix(".json"),
                        f"https://data.sec.gov/submissions/{name}",
                        days=365,
                    )
                )
        return sorted(out, key=lambda f: f["filed"], reverse=True)[:n]

    def text(self, filing):
        f = self.cache / "text" / f"{filing['accession']}.gz"
        if not f.exists():
            r = self.get(filing["url"])
            store(f, "\n".join(paragraphs(r.content) if r is not None else []))
        return gzip.decompress(f.read_bytes()).decode().split("\n")

    def search(self, query, start, end, forms="10-K,20-F", limit=300):
        """Full-text search. One entry per annual report whose main document matches, best match first. The service fails at times; then the search is skipped."""
        out, seen = [], set()
        for page in range(0, limit, 100):
            key = re.sub(r"\W+", "_", f"fts_{query}_{start}_{end}_{forms}_{page}")[:150]
            try:
                d = self.json(
                    key,
                    "https://efts.sec.gov/LATEST/search-index",
                    waits=(0, 1, 4),
                    q=query,
                    forms=forms,
                    dateRange="custom",
                    startdt=start,
                    enddt=end,
                    **{"from": page},
                )
            except RuntimeError:
                self.skipped += 1
                break
            hits = ((d or {}).get("hits") or {}).get("hits") or []
            for h in hits:
                s, (acc, _, doc) = h["_source"], h["_id"].partition(":")
                who = (s.get("display_names") or ["?"])[0]
                m = re.match(r"(.+?)\s+(?:\(([^()]*)\)\s+)?\(CIK \d+\)", who)
                kind = str(s.get("file_type", ""))
                if (
                    not kind.startswith(("10-K", "20-F", "EX-13"))
                    or kind.endswith("/A")
                    or acc in seen
                ):
                    continue
                seen.add(acc)
                out.append(
                    dict(
                        cik=int(s["ciks"][0]),
                        accession=acc,
                        form=s.get("form", ""),
                        filed=s.get("file_date", ""),
                        period=s.get("period_ending", ""),
                        sic=(s.get("sics") or [""])[0],
                        name=m[1] if m else who,
                        ticker=(m[2] or "").split(",")[0].strip() if m else "",
                        url=f"https://www.sec.gov/Archives/edgar/data/{int(s['ciks'][0])}/{acc.replace('-', '')}/{doc}",
                    )
                )
            if len(hits) < 100:
                break
        return out


def parallel(fn, items, workers=4):
    """Run fn over items in threads. Returns [(item, result or None)], and says how many failed."""

    def safe(x):
        try:
            return x, fn(x), None
        except Exception as e:  # one bad filing must not stop a run of hundreds
            return x, None, f"{type(e).__name__}: {str(e)[:100]}"

    with ThreadPoolExecutor(workers) as p:
        res = list(p.map(safe, items))
    bad = [(x, e) for x, _, e in res if e]
    if bad:
        print(f"  {len(bad)} of {len(res)} failed, for example {str(bad[0][0])[:60]}: {bad[0][1]}")
    return [(x, r) for x, r, _ in res]
