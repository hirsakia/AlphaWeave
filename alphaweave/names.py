"""Turns company names as written in a filing ("Taiwan Semiconductor Manufacturing Company Limited, or TSMC") into one company."""

import re

LEGAL = {
    "inc",
    "incorporated",
    "corp",
    "corporation",
    "co",
    "company",
    "companies",
    "ltd",
    "limited",
    "llc",
    "lp",
    "llp",
    "plc",
    "nv",
    "sa",
    "ag",
    "se",
    "spa",
    "gmbh",
    "kg",
    "kk",
    "ab",
    "as",
    "asa",
    "oyj",
    "bv",
    "pte",
    "pty",
    "sab",
    "de",
    "cv",
    "holding",
    "holdings",
    "group",
    "the",
    "new",
    "adr",
    "trust",
    "del",
    "sdn",
    "bhd",
}
COMMON = set(
    """advanced american applied atlantic best block capital central champion citizens city coast community core data delta digital direct diversified eagle east edge
 element energy enterprise equity essential federal financial first five focus food forward frontier future general global gold golden great green health home host independent
 industrial information innovative insight integrated interactive international investors iron key liberty life light marine match medical mid modern mr national natural net new
 next north northern ocean old one open option pacific park penn perfect performance pioneer planet power premier prime pro progressive public pure quality range ready real red
 regional reliance republic retail rush science security select service shift silver simply smart solid southern southwest sound south special spirit standard star state sterling
 summit sun superior supply sure target team texas third total trade tri true trust twin two union unique united unity universal upstart us value vector victory vision vital
 water wave west western white wide world""".split()
)

# Words that a short name leaves out: "Micron" is Micron Technology, but "Drive" is not Drive Shack.
FILLER = set(
    """technology technologies tech semiconductor semiconductors pharmaceutical pharmaceuticals pharma therapeutics biotherapeutics biosciences sciences science laboratories labs energy
 industries industrial systems system international worldwide global networks network networking aerospace materials solutions software motors motor foods food brands stores wholesale
 devices electronics electronic instruments financial bancorp resources petroleum oil gas airlines lines air communications communication manufacturing products chemical chemicals
 medical healthcare health services service interactive entertainment media steel metals mining power electric electrical water automotive automation controls control digital data
 computer computers platforms platform research engineering machines machinery equipment tools packaging paper plastics glass optical optics photonics robotics robotech dynamics
 enterprises partners logistics transportation marine shipping railway railroad rail trucking insurance bank capital realty properties restaurants hotels resorts gaming studios
 and of usa america american north us operations operating circuit circuits""".split()
)

# Extra words that a written name may have beyond the registered one: "Broadcom Semiconductor" is Broadcom, but "Graham Packaging" is not Graham Holdings.
NEUTRAL = set(
    """technology technologies tech semiconductor semiconductors systems system international worldwide global electronics software solutions services networks operations operating
 products manufacturing enterprises usa america american north us and of""".split()
)

# A place is not a company: "Georgia" is not Georgia Power, and "New Jersey" is not New Jersey Resources.
PLACES = {
    tuple(p.split())
    for p in """alabama;alaska;arizona;arkansas;california;colorado;connecticut;delaware;florida;georgia;hawaii;idaho;illinois;indiana;iowa;kansas;kentucky;louisiana;
maine;maryland;massachusetts;michigan;minnesota;mississippi;missouri;montana;nebraska;nevada;new hampshire;new jersey;new mexico;new york;north carolina;north dakota;ohio;oklahoma;oregon;
pennsylvania;rhode island;south carolina;south dakota;tennessee;texas;utah;vermont;virginia;washington;west virginia;wisconsin;wyoming;puerto rico;district of columbia;united states;canada;mexico;
brazil;argentina;chile;colombia;peru;united kingdom;england;scotland;ireland;france;germany;spain;italy;portugal;netherlands;belgium;switzerland;austria;sweden;norway;denmark;finland;poland;
czech republic;hungary;romania;greece;turkey;russia;ukraine;israel;saudi arabia;united arab emirates;qatar;kuwait;egypt;south africa;nigeria;kenya;india;pakistan;china;hong kong;taiwan;japan;
korea;south korea;singapore;malaysia;thailand;vietnam;indonesia;philippines;australia;new zealand;europe;asia;africa;north america;south america;latin america;middle east;chicago;boston;houston;
dallas;atlanta;miami;seattle;denver;phoenix;philadelphia;los angeles;san francisco;san diego;san jose;new orleans;las vegas;london;paris;tokyo;beijing;shanghai;shenzhen;toronto""".replace(
        "\n", ""
    ).split(
        ";"
    )
}

# Large companies that have no US ticker, or are usually called something other than their registered name.
# display name | symbol on Yahoo Finance ("" if not listed) | names used in filings
KNOWN = """
Samsung Electronics|005930.KS|samsung;samsung foundry;samsung electronics;samsung semiconductor
SK hynix|000660.KS|sk hynix;hynix;skhynix
Hon Hai (Foxconn)|2317.TW|foxconn;hon hai;hon hai precision;hon hai precision industry;foxconn technology;foxconn industrial internet;ingrasys
TSMC|TSM|tsmc;taiwan semiconductor;taiwan semiconductor manufacturing
Wistron|3231.TW|wistron
Wiwynn|6669.TW|wiwynn
Quanta Computer|2382.TW|quanta;quanta computer;quanta manufacturing
Pegatron|4938.TW|pegatron
Compal|2324.TW|compal;compal electronics
Inventec|2356.TW|inventec
Delta Electronics|2308.TW|delta electronics
MediaTek|2454.TW|mediatek
Unimicron|3037.TW|unimicron;unimicron technology
Powerchip|6770.TW|powerchip;psmc;powerchip semiconductor manufacturing
ASE Technology|ASX|ase;ase technology;advanced semiconductor engineering;siliconware precision industries;spil
UMC|UMC|umc;united microelectronics
SMIC|0981.HK|smic;semiconductor manufacturing international
Ibiden|4062.T|ibiden
Shin-Etsu Chemical|4063.T|shin etsu;shin etsu chemical;shinetsu
SUMCO|3436.T|sumco
Tokyo Electron|8035.T|tokyo electron;tel
Advantest|6857.T|advantest
Murata|6981.T|murata;murata manufacturing
TDK|6762.T|tdk
Kioxia|285A.T|kioxia;toshiba memory
Renesas|6723.T|renesas;renesas electronics
Sony|SONY|sony;sony semiconductor solutions
Panasonic|6752.T|panasonic;panasonic energy
Hitachi|6501.T|hitachi
Mitsubishi Heavy Industries|7011.T|mitsubishi heavy industries
Kawasaki Heavy Industries|7012.T|kawasaki heavy industries
Toray|3402.T|toray;toray industries
Nidec|6594.T|nidec
LG Energy Solution|373220.KS|lg energy solution;lges
LG Display|LPL|lg display
LG Electronics|066570.KS|lg electronics;lg
LG Chem|051910.KS|lg chem
Samsung SDI|006400.KS|samsung sdi
Samsung Biologics|207940.KS|samsung biologics
CATL|300750.SZ|catl;contemporary amperex;contemporary amperex technology
BYD|1211.HK|byd
Luxshare|002475.SZ|luxshare;luxshare precision;luxshare precision industry
Lenovo|0992.HK|lenovo
Huawei||huawei;huawei technologies
ByteDance||bytedance;tiktok
Infineon|IFX.DE|infineon;infineon technologies
Siemens|SIE.DE|siemens
Siemens Energy|ENR.DE|siemens energy;siemens gamesa
Bosch||bosch;robert bosch
Carl Zeiss||carl zeiss;zeiss;carl zeiss smt
BASF|BAS.DE|basf
Bayer|BAYN.DE|bayer
Merck KGaA|MRK.DE|merck kgaa;emd serono;emd
Schneider Electric|SU.PA|schneider;schneider electric
Airbus|AIR.PA|airbus
Safran|SAF.PA|safran
Rolls-Royce|RR.L|rolls royce;rollsroyce
Thales|HO.PA|thales
Leonardo|LDO.MI|leonardo
Embraer|EMBJ|embraer
Bombardier|BBD-B.TO|bombardier
Spirit AeroSystems||spirit aerosystems
Delta Air Lines|DAL|delta;delta air lines
United Airlines|UAL|united airlines;united air lines
American Airlines|AAL|american airlines
Procter & Gamble|PG|p and g;procter and gamble
Eli Lilly|LLY|lilly;eli lilly
Johnson & Johnson|JNJ|j and j;johnson and johnson;janssen
Texas Instruments|TXN|ti;texas instruments
CFM International||cfm;cfm international
Nestle|NESN.SW|nestle
Lonza|LONN.SW|lonza
Roche|ROG.SW|roche;genentech;hoffmann la roche
Volkswagen|VOW3.DE|volkswagen;vw
BMW|BMW.DE|bmw
Mercedes-Benz|MBG.DE|mercedes benz;daimler
Pou Chen|9904.TW|pou chen
Feng Tay|9910.TW|feng tay
Shenzhou International|2313.HK|shenzhou;shenzhou international
OpenAI||openai
Anthropic||anthropic
xAI||xai
SpaceX||spacex;space exploration technologies
Google (Alphabet)|GOOGL|google;google cloud;youtube;waymo;alphabet;gcp;google llc
Amazon|AMZN|amazon;amazon com;aws;amazon web services;whole foods
Meta|META|meta platforms;facebook;meta;instagram;whatsapp
Microsoft|MSFT|microsoft;azure;microsoft azure
RTX|RTX|rtx;raytheon;raytheon technologies;pratt whitney;pratt and whitney;collins aerospace;united technologies;rtx corporation
GE Aerospace|GE|ge;ge aerospace;ge aviation;general electric
GE Vernova|GEV|ge vernova
GE HealthCare|GEHC|ge healthcare
Boeing|BA|boeing
Lockheed Martin|LMT|lockheed;lockheed martin
Walmart|WMT|walmart;wal mart;wal mart stores;sams club;sam s club
Target|TGT|target stores
Cencora|COR|cencora;amerisourcebergen
UnitedHealth|UNH|unitedhealth;unitedhealthcare;optum;optumrx;optum rx
Cigna|CI|cigna;express scripts;evernorth
CVS Health|CVS|cvs;cvs caremark;caremark;cvs health;cvs pharmacy
Hewlett Packard Enterprise|HPE|hpe;hewlett packard enterprise
HP|HPQ|hp;hewlett packard
IBM|IBM|ibm;international business machines
AMD|AMD|amd;advanced micro devices;xilinx
Broadcom|AVGO|broadcom;vmware;avago
Dell|DELL|dell;dell technologies
Super Micro|SMCI|supermicro;super micro;super micro computer
Cisco|CSCO|cisco;cisco systems;splunk
Stellantis|STLA|stellantis;fiat chrysler;fca;chrysler
Ford|F|ford;ford motor
General Motors|GM|gm;general motors
Deere|DE|john deere;deere
UPS|UPS|ups;united parcel service
Goodyear|GT|goodyear;goodyear tire and rubber
Northrop Grumman|NOC|northrop;northrop grumman
Parker Hannifin|PH|parker;parker hannifin
Lam Research|LRCX|lam;lam research
Thermo Fisher|TMO|thermo fisher;thermo fisher scientific
ASML|ASML|asml
GlobalWafers|6488.TWO|globalwafers
Siltronic|WAF.DE|siltronic
AT&T|T|at t;att;at and t
Verizon|VZ|verizon;verizon wireless
T-Mobile|TMUS|t mobile;tmobile;t mobile us
""".strip().splitlines()


def tokens(name):
    name = re.sub(r"\([^)]*\)", " ", name.lower().replace("&", " and ").replace("’", "'")).replace(
        "'s", "s"
    )
    name = re.sub(r"/[a-z]{2,3}/?$", "", name.strip())  # "DOVER CORP /DE/"
    name = re.sub(r"\b([a-z])\.\s?(?=[a-z]\b)", r"\1", name)  # "N.V." -> "nv"
    t = [
        w
        for w in name.replace(".", " ")
        .replace("-", " ")
        .translate({ord(c): " " for c in ",;:'\"/*®™"})
        .split()
        if w
    ]
    while len(t) > 1 and t[-1] in LEGAL:
        t.pop()
    while len(t) > 1 and t[0] == "the":
        t.pop(0)
    return tuple(w for i, w in enumerate(t) if not (w == "and" and i == len(t) - 1))


class Companies:
    """resolve(name) -> (id, display name, symbol). The id is the US ticker when there is one, otherwise the plain name."""

    def __init__(self, listed):
        self.display, self.symbol, self.exact, self.first, self.cik, self.called = (
            {},
            {},
            {},
            {},
            {},
            {},
        )
        for rank, (cik, ticker, title) in enumerate(listed):  # largest company first
            t = tokens(title)
            if not t:
                continue
            self.cik.setdefault(ticker, cik)
            if cik in self.display:  # second share class of the same company
                continue
            self.display[cik] = ticker
            if not (
                len(t) == 1 and t[0] in COMMON and rank > 1500
            ):  # "Target" is Target, but "Delta" is not Delta Corp. Holdings
                self.exact.setdefault(t, ticker)
            self.first.setdefault(t[0], []).append((t, ticker))
            self.symbol[ticker] = (tidy(title), ticker.replace(".", "-"))
        same = {v[1]: k for k, v in self.symbol.items()}
        for line in KNOWN:
            show, sym, names = line.split("|")
            key = same.get(sym) or (sym if sym and "." not in sym and sym in self.cik else show)
            self.symbol[key] = (show, sym)
            for n in names.split(";"):
                self.exact[tokens(n)] = key
            self.called[key] = [
                n
                for n in names.split(";")
                if (len(n) >= 4 or n in ("ibm", "amd", "rtx", "ups", "tdk", "byd"))
                and n not in COMMON
            ][:2]

    def resolve(self, name):
        name = name.strip()
        if name in ("DoW", "DoD"):  # the department, not Dow
            return "us defense department", "US defense department", ""
        if tokens(name) in PLACES:
            return " ".join(tokens(name)), name, ""
        parts = [name, re.sub(r"['’]s?$", "", name)] + re.split(
            r"\s*,?\s+(?:or|aka|formerly|dba)\s+|[()]", name
        )  # "X Limited, or TSMC"
        for p in parts:
            t = tokens(p)
            if t and t in self.exact:
                return self._out(self.exact[t])
        for p in parts:
            t = tokens(p)
            if not t:
                continue
            # "Micron" for "micron technology", or "Broadcom Pte" for "broadcom": same beginning, and not just a common word
            for c, tick in self.first.get(t[0], []):
                k = min(len(c), len(t))
                rest = c[k:] or t[k:]
                if (
                    c[:k] == t[:k]
                    and (k >= 2 or (len(t[0]) >= 4 and t[0] not in COMMON and len(rest) <= 3))
                    and all(w in FILLER or w in LEGAL for w in rest)
                    and (k >= 2 or c[k:] or all(w in NEUTRAL or w in LEGAL for w in rest))
                ):
                    return self._out(tick)
        t = tokens(name) or (name.lower(),)
        return " ".join(t), tidy(re.split(r"\s*,?\s+or\s+|\(", name)[0]), ""

    def search_names(self, cid):
        """The one or two short names that other companies' filings use for this company."""
        if cid in self.called:
            return self.called[cid]
        show = self.symbol.get(cid, (cid,))[0]
        w = show.split()
        while (
            len(w) > 1
            and w[-1].lower() in FILLER | LEGAL
            and not (len(w) == 2 and (w[0].lower() in COMMON or len(w[0]) < 4))
        ):
            w.pop()
        return [" ".join(w)]

    def _out(self, key):
        return (key, *self.symbol[key])


SMALL = {
    "AIR",
    "BUY",
    "GAP",
    "CO",
    "INC",
    "AND",
    "OF",
    "THE",
    "NEW",
    "ONE",
    "OIL",
    "GAS",
    "BIO",
    "KEY",
    "SUN",
    "BIG",
    "FOR",
    "RED",
    "ICE",
    "DR",
    "LTD",
    "BAY",
    "CAR",
    "TWO",
    "NET",
    "PET",
    "FOX",
}


def tidy(title):
    """A readable name: no legal ending, no shouting."""
    title = re.sub(r"\s*[/\\][A-Za-z]{2,3}[/\\]?\s*$", "", title).strip(" ,.")
    while True:
        short = re.sub(
            r"[,\s]+(Inc|Incorporated|Corp|Corporation|Co|Company|Ltd|Limited|LLC|L\.L\.C|PLC|plc|N\.?V|S\.?A|AG|SE|LP|L\.P|&)\.?$",
            "",
            title,
            flags=re.I,
        ).strip(" ,.")
        if short == title or not short:
            break
        title = short
    if any(w.isupper() and len(w) > 3 for w in title.split()) or title in SMALL:
        title = " ".join(w.capitalize() if w in SMALL or len(w) > 3 else w for w in title.split())
    return title
