"""Finds supplier links in a filing. Three steps: pick the passages that could hold one, let a language model read them, check every answer against the text."""

import json, re

from names import LEGAL

SUPPLY = re.compile(
    r"\b(suppl(?:y|ies|ier|iers|ied)|manufactur\w+|foundr(?:y|ies)|fabricat\w+|purchas\w+|procur\w+|sourced?|sourcing|vendors?|subcontract\w+|components?|assembl\w+|"
    r"custom(?:er|ers)|accounted for|represented|net sales|revenues?|distribut\w+|rel(?:y|ies|iance) (?:up)?on|depend\w* (?:up)?on|provided by|made by|produced by|"
    r"contract with|agreement with|sold to|sales to|licens\w+|(?:buys?|bought|obtain\w*) (?:[\w-]+ ){0,6}from)\b",
    re.I,
)
SOLE = re.compile(
    r"\b(sole|single|only|exclusive\w*|limited number)\b[^.]{0,40}\b(sourc\w*|suppl\w*|manufactur\w*|vendor\w*|provider\w*)",
    re.I,
)
# Capitalized words that are not companies.
NOISE = re.compile(
    r"\b(common stock|stock purchase plan|share purchase|shares of|incorporated (?:herein )?by reference|exhibit \d|ASC \d|senior notes|tender offer|repurchase|fair value|"
    r"consolidated statements?|consolidated financial|income tax|net operating loss|critical audit|share-based|stock-based|plaintiff|complaint)\b",
    re.I,
)
NOT_NAMES = set(
    """a an and as at but by for from he her his if in is it its many most no not of on or our she since so some such that the their these they this those to we what when where
 which while who with you your also although because both certain during each following further however including less more other overall over per see several under until upon
 january february march april may june july august september october november december monday tuesday wednesday thursday friday saturday sunday q1 q2 q3 q4 fiscal year
 company board directors committee item part note notes table exhibit annual report form section act rule securities exchange commission congress administration department agency
 president chief officer executive vice chairman ceo cfo common stock class series preferred gaap non-gaap sec irs fda epa ftc doj eu esg ai it ip us u.s usa uk nasdaq nyse s&p
 united states america american north south latin central asia pacific asia-pacific europe european middle east africa china chinese taiwan japan japanese korea korean india indian
 mexico mexican canada canadian germany german france french italy italian spain ireland israel singapore malaysia vietnam thailand indonesia philippines brazil australia russia ukraine
 hong kong california texas new york arizona delaware washington oregon puerto rico costa states kingdom union world trade organization government federal state medicare medicaid
 business risk factors management discussion analysis financial statements results operations properties legal proceedings market risks human capital competition customers suppliers
 manufacturing sales marketing products services research development intellectual property seasonality backlog overview general code conduct ethics internet website http www covid-19 pandemic
 consolidated commerce internal international standardization chapter purchase purchases sale sales agreement agreements amended restated employee plan closing date parent purchaser
 gross net total revenue income cash inventory inventories operating segment segments products platform solutions inc corp ltd co llc plc""".split()
)
PLACES = set(
    "american taiwan china japan korea canadian texas united new british french german israel singapore royal nippon delta southern northern western eastern".split()
)
WORD = r"(?:[A-Z][\w'’&.-]*[\w&]|[A-Z])"
NAME = re.compile(rf"\b{WORD}(?:,? (?:(?:of|and|&|de) )?{WORD})*")
ENDS = re.compile(
    r"\b(Inc|Corp|Corporation|Ltd|Limited|Co|Company|LLC|GmbH|AG|S\.A|N\.V|PLC|plc|Group|Technolog(?:y|ies)|Semiconductor|Electronics|Industries|Precision)\b"
)


NEAR = re.compile(
    r"\b(from|by|with|such as|including|like|to|supplier|suppliers|customer|customers|vendor|manufacturer),? (?:the )?$",
    re.I,
)


def sentences(paragraph):
    s = re.sub(
        r"\b(Inc|Corp|Ltd|Co|No|vs|U\.S|e\.g|i\.e|L\.P|N\.V|S\.A|approx|St|Dr|Mr|Ms|Jr)\.",
        lambda m: m[0].replace(".", "\x00"),
        paragraph,
    )
    return [
        x.replace("\x00", ".").strip()
        for x in re.split(r"(?<=[.;!?])\s+(?=[A-Z“\"(•])", s)
        if x.strip()
    ]


SPLIT = re.compile(
    r",\s+(?!(?:Inc|Incorporated|Ltd|Limited|LLC|Corp|Corporation|Co|L\.?P|N\.?V|S\.?A|PLC|plc|AG)\b)(?:and\s+)?|\s+and\s+"
)


def names_in(sentence, own=()):
    """Capitalized names that could be other companies, one by one: "Samsung, TSMC and Micron Technology, Inc." gives three."""
    out, sentence = [], sentence.replace("SK hynix", "SK Hynix")
    for m in NAME.finditer(sentence):
        parts = SPLIT.split(m[0])
        for k, part in enumerate(parts):
            words = re.split(r",? ", part)
            while words and words[0].lower().strip(".,’'") in NOT_NAMES:
                if (
                    words[0].lower() in PLACES
                    and len(words) > 1
                    and words[1].lower().strip(".,’'") not in NOT_NAMES
                ):
                    break  # "Taiwan Semiconductor", "Texas Instruments"
                words.pop(0)
            while (
                words
                and words[-1].lower().strip(".,’'") in NOT_NAMES
                and not ENDS.search(words[-1])
            ):
                words.pop()
            name = re.sub(r"['’]s?$", "", " ".join(words))
            if not words or name.lower() in own or words[0].lower().strip(".") in own:
                continue
            if (
                all(re.sub(r"['’]s?$", "", w.lower().strip(".,")) in NOT_NAMES for w in words)
                or not re.search(r"[a-z]", name)
                and not re.fullmatch(r"[A-Z&]{3,6}", name)
            ):
                continue
            if (
                m.start() == 0 and len(parts) == 1 and len(words) == 1 and not ENDS.search(name)
            ):  # an ordinary word at the start of a sentence
                continue
            out.append(name)
    return out


def mention_pattern(companies, ids):
    """Finds any of these companies by the short names that filings use."""
    names = sorted({n for i in ids for n in companies.search_names(i)}, key=len, reverse=True)
    return re.compile(
        r"\b(" + "|".join(re.escape(n).replace(r"\ ", r"[\s-]+") for n in names) + r")\b", re.I
    )


def mentions(text, pattern):
    return any(
        re.search(r"[A-Z]", m[0]) for m in pattern.finditer(text)
    )  # "Coherent" the company, not "coherent" the word


RIVALS = re.compile(r"\b(competitors?|competition|competes?)\b", re.I)
ITEM = re.compile(r"\s*(?:[•●▪◦‣·*–—-]|\(?(?:\d{1,2}|[a-z]|[ivx]{1,4})[.)]\s)")


def passages(text, filer, companies, mention=None, limit=120):
    """[{heading, before, sentence}] of a filing that talk about supply and name another company. With a mention pattern, only those that match it.
    A list item carries the line that opens its list. Lists of competitors are left out: they often call rivals "suppliers of" something.
    """
    own = {w for w in re.split(r"\W+", filer.lower()) if len(w) > 3}
    out, heading, lead, seen = [], "", "", set()
    for para in text:
        n, item = len(para.split()), bool(ITEM.match(para))
        opening = lead if item or " | " in para else ""
        if para.endswith(":"):
            lead = sentences(para)[-1][-300:]
        elif not item and " | " not in para:
            lead = ""
        if n <= 9 and not para.endswith((".", ";", ":")) and " | " not in para and not item:
            heading = para
            continue
        if RIVALS.search(heading) or RIVALS.search(opening):
            continue
        if n < 6 or not SUPPLY.search(para) or mention and not mentions(para, mention):
            continue
        ss = [para] if " | " in para else sentences(para)
        for i, s in enumerate(ss):
            if (
                len(s.split()) > 160
                or s in seen
                or not SUPPLY.search(s)
                or (NOISE.search(s) and not SOLE.search(s))
            ):
                continue
            found = names_in(s, own)
            known = [x for x in found if companies.resolve(x)[2]]
            if mention:
                if not mentions(s, mention):
                    continue
            elif not (
                known
                or any(ENDS.search(x) for x in found)
                or any(
                    NEAR.search(s[max(0, s.find(x) - 25) : s.find(x)]) and re.search(r"[a-z]{2}", x)
                    for x in found
                )
            ):
                continue
            seen.add(s)
            out.append(
                dict(
                    heading=heading[:80],
                    before=ss[i - 1][:400] if i else opening,
                    sentence=s,
                    known=len(known),
                )
            )
    # Most promising first, in case a long filing has more than the limit.
    strong = re.compile(
        r"\b(supplier|suppliers|foundr\w+|contract manufactur\w+|purchase\w*|sourced?|sole|single|accounted for|% of)\b",
        re.I,
    )
    out.sort(key=lambda p: -(3 * bool(strong.search(p["sentence"])) + min(p["known"], 3)))
    return out[:limit]


# ---------------------------------------------------------------- what the model is asked
SYSTEM = """You read company annual reports and record who supplies whom. You use only what the text says, never outside knowledge.
Example. Sentence in the report of Harbor Motors: "Acme Glass Co. and Northlake Metals make our windshields, we compete with Volt Cars, and Citywide Rentals bought 12% of our vehicles."
Answer: [{"company": "Acme Glass Co.", "role": "supplier", "what": "windshields"}, {"company": "Northlake Metals", "role": "supplier", "what": "windshields"}, {"company": "Volt Cars", "role": "other", "what": ""}, {"company": "Citywide Rentals", "role": "customer", "what": "vehicles"}]"""
ASK = """Annual report of {filer} (the text calls it "we", "us", "our" or "the Company").
Section: {heading}
Context: {before}
Sentence: {sentence}

List each other company that the Sentence names, with its link to {filer}:
[{{"company": "name as written in the Sentence", "role": "supplier" or "customer" or "other", "what": "the product or service, in at most 5 words from the text"}}]
supplier = it makes, sells or provides something to {filer}. customer = it buys or distributes what {filer} sells.
other = competitor, owner, lender, subsidiary or division of {filer}, partner without supply, acquired business, regulator, or a link that has ended or is not stated.
Answer with the JSON list only. If the Sentence names no other company, answer []."""
CHECK = """Annual report of {filer} (the text calls it "we", "us", "our" or "the Company").
Context: {before}
Sentence: {sentence}

Does this text state that {supplier} supplies or provides something to {customer}? Answer yes or no."""


def parse(answer):
    """The JSON list in the model's answer, also when it is cut off or wrapped in other words."""
    m = re.search(r"\[.*\]", answer, re.S)
    try:
        d = json.loads(m[0]) if m else None
    except ValueError:
        d = None
    if d is None:
        d = []
        for part in re.findall(r"\{[^{}]*\}", answer):
            try:
                d.append(json.loads(part))
            except ValueError:
                pass
    return [x for x in d if isinstance(x, dict) and isinstance(x.get("company"), str)]


def squash(s):
    return re.sub(r"[\W_]+", " ", s.lower()).strip()


# Not a product: "net sales", "our products", "total revenue".
VAGUE = re.compile(
    r"(?:(?:net|total|gross|consolidated|annual|our|its|their|the|company|product|service|certain|various|and|or|of) ?)*(?:(?:sales|revenues?|income|receivables?|purchases|business|customers?|products?|services?|suppl(?:y|ies)|goods)(?: and | or |, )?)+",
    re.I,
)


def checked(answer, passage, filer_id, companies):
    """Keeps only what the text supports: the company must be written in the sentence, and so must the product."""
    out, text = [], f" {squash(passage['sentence'])} "
    around = f" {squash(passage['before'])}{text}"
    for x in answer:
        name, role = x["company"].strip(), str(x.get("role", "")).lower().strip()
        if (
            role not in ("supplier", "customer")
            or f" {squash(name)} " not in text
            or not re.search(r"[A-Z]", name)
        ):
            continue
        if all(w in NOT_NAMES or w in LEGAL for w in squash(name).split()) or re.fullmatch(
            r"(direct |indirect )?(customer|supplier|vendor|distributor)s?( [a-z0-9])?",
            squash(name),
        ):
            continue
        cid, show, symbol = companies.resolve(name)
        if cid == filer_id:
            continue
        what = re.sub(r"\s+", " ", str(x.get("what") or "")).strip(" .,;")
        words = [w for w in squash(what).split() if len(w) > 2]
        if (
            not words
            or sum(f" {w}" in around for w in words) < 0.6 * len(words)
            or len(words) > 8
            or VAGUE.fullmatch(what)
        ):
            what = ""
        out.append(dict(id=cid, name=show, symbol=symbol, written=name, role=role, what=what))
    return out


def by_rule(passage, filer_id, companies):
    """The simple baseline: every known company in a sentence that has a supply word, with no language model."""
    s, out = passage["sentence"], []
    if "ompetit" in passage["heading"] + s:
        return out
    role = (
        "customer"
        if re.search(r"\b(customers?|accounted for|sold to|sales to|represented)\b", s, re.I)
        and not re.search(r"\bsuppliers?\b", s, re.I)
        else "supplier"
    )
    for n in names_in(s):
        cid, show, symbol = companies.resolve(n)
        if symbol and cid != filer_id and cid not in {o["id"] for o in out}:
            out.append(dict(id=cid, name=show, symbol=symbol, written=n, role=role, what=""))
    return out
