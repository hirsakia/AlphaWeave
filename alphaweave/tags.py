"""An answer key that nobody had to write by hand. Companies mark up their own annual reports for the SEC: big customers, acquired companies and affiliates carry a tag with their name.
So part of what AlphaWeave reads out of the text can be checked against what the company says in its tags.
"""

import json, re
from collections import defaultdict

from names import LEGAL, tokens
from sec import parallel
from weave import best, current

KIND = dict(
    MajorCustomersAxis="customer",
    LineOfCreditFacilityAxis="lender",
    BusinessAcquisitionAxis="same group",
    LegalEntityAxis="same group",
    OwnershipAxis="same group",
    ScheduleOfEquityMethodInvestmentEquityMethodInvesteeNameAxis="same group",
)
TAIL = re.compile(
    r"(anditsaffiliates|andaffiliates|anditssubsidiaries|andsubsidiaries|affiliates|stores|"
    + "|".join(sorted((w for w in LEGAL if len(w) > 1), key=len, reverse=True))
    + r")$"
)


def bare(name):
    """'McKessonCorporationMember' and 'McKesson Corp.' both become 'mckesson'."""
    s = re.sub(r"[^a-z0-9]", "", re.sub(r"Member$", "", name.split(":")[-1]).lower())
    while TAIL.search(s) and len(TAIL.sub("", s)) >= 3:
        s = TAIL.sub("", s)
    return s


def read_tags(html):
    """{(kind, bare name): the largest share of revenue tagged for it, or None}"""
    place, out = defaultdict(list), {}
    for i, body in re.findall(
        r'<(?:xbrli:)?context\b[^>]*\bid="([^"]+)"[^>]*>(.*?)</(?:xbrli:)?context>', html, re.S
    ):
        for axis, member in re.findall(
            r'<xbrldi:explicitMember\b[^>]*\bdimension="(?:[^":]+:)?([^"]+)"[^>]*>\s*([^<\s]+)\s*<',
            body,
        ):
            place[i].append((axis, member))
    share = {}
    for attrs, text in re.findall(r"<ix:nonFraction\b([^>]*)>(.*?)</ix:nonFraction>", html, re.S):
        a = dict(re.findall(r'(\w+)="([^"]*)"', attrs))
        v = re.sub(r"<[^>]*>|[\s,]", "", text)
        if re.search(r":ConcentrationRiskPercentage1?$", a.get("name", "")) and re.fullmatch(
            r"\d+(\.\d+)?", v
        ):
            x = float(v) * 10 ** int(a.get("scale") or 0)
            share[a.get("contextRef")] = max(x, share.get(a.get("contextRef"), 0))
    for i, pairs in place.items():
        supply = any(m.endswith("SupplierConcentrationRiskMember") for _, m in pairs)
        for axis, member in pairs:
            if axis in KIND and not member.startswith(("us-gaap:", "srt:", "dei:")):
                k = (
                    "supplier" if supply and KIND[axis] == "customer" else KIND[axis],
                    bare(member),
                )
                old = out.get(k)
                new = share.get(i)
                out[k] = new if old is None else old if new is None else max(old, new)
    return out


ONLY = {"MajorCustomersAxis", "ConcentrationRiskByBenchmarkAxis", "ConcentrationRiskByTypeAxis"}


def read_shares(html):
    """[[customer, first day, last day, share]]: the large customers' shares of all sales, for every year that the report tags. Also customers that it only calls "Customer A".
    Shares of receivables, of one product or of one part of the company are left out. None for a report without any tags, as before the middle of 2019.
    """
    if "<ix:nonFraction" not in html:
        return None
    place, out = {}, []
    for i, body in re.findall(
        r'<(?:xbrli:)?context\b[^>]*\bid="([^"]+)"[^>]*>(.*?)</(?:xbrli:)?context>', html, re.S
    ):
        axes = dict(
            re.findall(
                r'<xbrldi:explicitMember\b[^>]*\bdimension="(?:[^":]+:)?([^"]+)"[^>]*>\s*([^<\s]+)\s*<',
                body,
            )
        )
        days = re.search(
            r"startDate>\s*(\d{4}-\d\d-\d\d).*?endDate>\s*(\d{4}-\d\d-\d\d)", body, re.S
        )
        of = axes.get("ConcentrationRiskByBenchmarkAxis", "")
        if (
            days
            and "MajorCustomersAxis" in axes
            and set(axes) <= ONLY
            and re.search(r"Revenue|Sales", of)
            and not re.search(r"Segment|ProductLine|Receivable", of)
            and "Supplier" not in axes.get("ConcentrationRiskByTypeAxis", "")
        ):
            place[i] = (bare(axes["MajorCustomersAxis"]), *days.groups())
    for attrs, text in (
        re.findall(r"<ix:nonFraction\b([^>]*)>(.*?)</ix:nonFraction>", html, re.S) if place else []
    ):
        a = dict(re.findall(r'(\w+)="([^"]*)"', attrs))
        v = re.sub(r"<[^>]*>|[\s,]", "", text)
        if (
            a.get("contextRef") in place
            and re.search(r":ConcentrationRiskPercentage1?$", a.get("name", ""))
            and re.fullmatch(r"\d+(\.\d+)?", v)
        ):
            out.append(
                [*place[a["contextRef"]], round(float(v) * 10 ** int(a.get("scale") or 0), 4)]
            )
    return out


def by_bare(names):
    """{bare name: company id}"""
    known = {}
    for i, (display, _) in names.symbol.items():
        known.setdefault(bare(display), i)
        known.setdefault("".join(tokens(display)), i)
    known.pop("", None)
    return known


def collect(edges, sec, names):
    """{accession: [[kind, company id, share]]} for the reports behind the links. Only names that are exactly a listed company count."""
    known = by_bare(names)
    files = {e["accession"]: e["url"] for e in edges}
    out = {}

    def one(a):
        r = sec.get(files[a])
        T = read_tags(r.content.decode("utf-8", "ignore")) if r is not None else {}
        return [[k, known[n], s] for (k, n), s in T.items() if n in known]

    for a, T in parallel(one, sorted(files), workers=3):
        out[a] = T or []
    return out


def compare(edges, T, names):
    """What the tags say about the links that AlphaWeave keeps."""
    now = current(edges)
    have = {(e["supplier"], e["customer"]) for e in best(now)}
    filer = {e["accession"]: e["filer"] for e in now}
    show = lambda i: names.symbol.get(i, (i,))[0]
    big = {
        (filer[a], c): s
        for a, L in T.items()
        if a in filer
        for k, c, s in L
        if k == "customer" and c != filer[a]
    }
    found = [p for p in big if p in have]
    print(
        f"\nBig customers that companies tag by name: {len(big)}. AlphaWeave has {len(found)} of them"
        + (f" ({len(found) / len(big):.0%})" if big else "")
    )
    for s, c in sorted(set(big) - have)[:40]:
        print(
            f"    missing: {show(s)} supplies {show(c)}"
            + (f", {big[s, c]:.0%} of revenue" if big[s, c] else "")
        )
    own = {
        (filer[a], c) for a, L in T.items() if a in filer for k, c, _ in L if k == "same group"
    } - set(big)
    wrong = [
        e
        for e in best(now)
        if (e["filer"], e["customer"] if e["filer"] == e["supplier"] else e["supplier"]) in own
    ]
    print(
        f"Links with a company that the report tags as acquired or as part of the group: {len(wrong)}"
    )
    for e in wrong[:40]:
        print(f"    {e['supplier_name']} supplies {e['customer_name']}: {e['sentence'][:150]}")
