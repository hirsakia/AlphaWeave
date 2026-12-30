"""A hundred years: do the tail-risk sizes earn more for their risk than equal parts?

The sizing step of the chain needs no suppliers, so it can be tested on any set of stocks. Here: 49 US industries, daily, since 1926, from Kenneth French's data library. It is built from CRSP, so companies that died are in it.
Fixed before any result was seen:
    the rule is the one of step 4: two years of daily returns, at most 5% in one place, new sizes once a month, one day later, 0.1% for every trade
    main test: the Sharpe ratio against equal parts, over the whole period
    second looks: before 2007, which the method was never tried on; against one over the volatility; the bad days; the return against equal parts with cash at the same bad days; four eras
"""

import io, math, zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from assess import calm_sizes, cash_gap, say, sharpe, sharpe_gap, sure
from invest import COST, Market
from pipeline import CAP, DAYS, hold, tail_sizes, worst

HOME = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FILES = dict(
    industries="49_Industry_Portfolios_daily_CSV.zip",
    factors="F-F_Research_Data_Factors_daily_CSV.zip",
)
TAIL, EQUAL, CALM, MARKET = (
    "Tail-risk sizes",
    "Equal parts",
    "One over the volatility",
    "The whole stock market",
)
ERAS, NEW = (
    (1926, 1949),
    (1950, 1974),
    (1975, 1999),
    (2000, 2100),
), "2007"  # the method was built on data from 2007 on


def fetch(name, folder="data/french"):
    """One of the library's files, as text. Remembered on disk."""
    import requests

    f = Path(folder) / FILES[name]
    f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists():
        r = requests.get(
            HOME + FILES[name],
            timeout=120,
            headers={"User-Agent": "Mozilla/5.0 (student research)"},
        )
        r.raise_for_status()
        f.write_bytes(r.content)
    with zipfile.ZipFile(io.BytesIO(f.read_bytes())) as z:
        return z.read(z.namelist()[0]).decode("latin-1")


def table(text, title=None):
    """The first daily table (after a title) as returns, not percent. -99.99 and -999 mean missing."""
    L = text.splitlines()
    i = next((k + 1 for k, l in enumerate(L) if title.lower() in l.lower()), 0) if title else 0
    day = lambda l: l.split(",")[0].strip()
    i = next(k for k in range(i, len(L)) if len(day(L[k])) == 8 and day(L[k]).isdigit())
    head = [c.strip() for c in L[i - 1].split(",")][1:]
    rows = []
    while i < len(L) and len(day(L[i])) == 8 and day(L[i]).isdigit():
        rows.append(L[i].split(","))
        i += 1
    X = pd.DataFrame(
        [[float(v) for v in r[1:] if v.strip()] for r in rows],
        pd.to_datetime([r[0].strip() for r in rows], format="%Y%m%d"),
        head,
    )
    return X.mask(X <= -99) / 100


def portfolios(r, days=DAYS, cap=CAP, cost=COST):
    """{name: daily returns after costs} of the three ways to size, and the share of the money that moves each month."""
    px = (1 + r.fillna(0)).cumprod()
    M = Market(px)
    X = r.values
    first = next(k for k, e in enumerate(M.ends) if e + 1 >= days)
    M.ends, M.buy, M.H, M.dates = M.ends[first:], M.buy[first:], M.H[first:], M.dates[first:]
    W = {k: [] for k in (TAIL, EQUAL, CALM)}
    for n in range(len(M.H)):
        R = X[M.ends[n] - days + 1 : M.ends[n] + 1]
        c = np.flatnonzero(np.isfinite(R).all(0))
        R = R[:, c]
        g = W[TAIL][-1] * (1 + M.H[n - 1]) if n else np.zeros(M.n)
        g = g / g.sum() if n else g
        for k, w in (
            (TAIL, tail_sizes(R, g[c], cap)),
            (EQUAL, np.full(len(c), 1 / len(c))),
            (CALM, calm_sizes(R, cap)),
        ):
            v = np.zeros(M.n)
            v[c] = w
            W[k].append(v)
        if n % 120 == 119:
            print(f"  {M.dates[n].year}", flush=True)
    out = {k: hold(w, M, cost) for k, w in W.items()}
    return (
        pd.DataFrame({k: o[1].pct_change().iloc[1:] for k, o in out.items()}),
        {k: o[2] for k, o in out.items()},
        len(M.H),
    )


def run(industries=None, factors=None):
    r = table(industries or fetch("industries"), "Average Value Weighted Returns -- Daily")
    f = table(factors or fetch("factors"))
    days = r.index.intersection(f.index)
    r, f = r.loc[days], f.loc[days]
    print(
        f"{r.shape[1]} industries, {days[0].date()} to {days[-1].date()}. New sizes for every month (a few minutes)",
        flush=True,
    )
    D, moved, months = portfolios(r)
    cash = f["RF"].reindex(D.index).fillna(0).values
    D[MARKET] = (f["Mkt-RF"] + f["RF"]).reindex(D.index).fillna(0)
    d = {k: D[k].values for k in D}
    sh = lambda x: f"{x[0]:+.2f} ({x[1]:+.2f} to {x[2]:+.2f})"
    drop = lambda x: float((np.cumprod(1 + x) / np.maximum.accumulate(np.cumprod(1 + x)) - 1).min())
    per = len(D) / ((D.index[-1] - D.index[0]).days / 365.25)
    year = lambda x: float((x - cash).mean() * per)
    cut = lambda m, *names: [d[k][m] for k in names] + [cash[m]]
    whole = np.ones(len(D), bool)
    old = D.index < NEW
    rows = [
        (
            f"| {k} | {year(x):+.1%} | {sharpe(x, cash):.2f} | {-worst(x):.2%} | {drop(x):.0%} | {moved[k]:.0%} |"
            if k in moved
            else f"| {k} | {year(x):+.1%} | {sharpe(x, cash):.2f} | {-worst(x):.2%} | {drop(x):.0%} | |"
        )
        for k, x in d.items()
    ]
    ask = []
    main = sure(sharpe_gap, *cut(whole, TAIL, EQUAL))
    ask.append(("**Main test.** A better Sharpe ratio than equal parts?", main, sh(main)))
    if old.sum() > 2520:
        x = sure(sharpe_gap, *cut(old, TAIL, EQUAL))
        ask.append(("Before 2007, which the method was never tried on?", x, sh(x)))
    x = sure(sharpe_gap, *cut(whole, TAIL, CALM))
    ask.append(("A better Sharpe ratio than one over the volatility?", x, sh(x)))
    x = sure(lambda a, b, c: worst(a) - worst(b), *cut(whole, TAIL, EQUAL))
    ask.append(
        (
            "Smaller bad days than equal parts?",
            x,
            f"{-x[0]:+.2%} ({-x[2]:+.2%} to {-x[1]:+.2%}) on the worst 5% of days",
        )
    )
    x = sure(cash_gap, *cut(whole, TAIL, EQUAL))
    share = 1 - (worst(d[TAIL]) - cash.mean()) / (worst(d[EQUAL]) - cash.mean())
    ask.append(
        (
            f"More return than equal parts with {share:.0%} in cash, which has the same bad days?",
            x,
            f"{x[0]:+.1%} a year ({x[1]:+.1%} to {x[2]:+.1%})",
        )
    )
    eras = []
    for a, b in ERAS:
        m = (D.index.year >= a) & (D.index.year <= b)
        if m.sum() > 1260:
            x = sure(sharpe_gap, *cut(m, TAIL, EQUAL))
            eras.append(
                (
                    f"{D.index[m][0].year} to {D.index[m][-1].year}",
                    *(sharpe(d[k][m], cash[m]) for k in (TAIL, EQUAL, CALM)),
                    x,
                )
            )
    text = "\n".join(
        [
            "# The tail-risk sizes over a hundred years",
            "",
            f"{r.shape[1]} US industries, {D.index[0].date()} to {D.index[-1].date()}, {months:,} months, {len(D):,} days. New sizes once a month, after costs of 0.1% for every trade. Data: Kenneth R. French's data library, built from CRSP, so companies that died are in it.",
            "",
            "| Question | Answer | Numbers (95% range) |",
            "|---|---|---|",
            *[f"| {q} | {say(x)} | {t} |" for q, x, t in ask],
            "",
            "| | A year above cash | Sharpe ratio | Average loss on the worst 5% of days (CVaR) | Worst drop | Moved each month |",
            "|---|---|---|---|---|---|",
            *rows,
            "",
            "## Era by era: Sharpe ratio",
            "",
            f"| | {TAIL} | {EQUAL} | {CALM} | {TAIL} against {EQUAL.lower()} (95% range) |",
            "|---|---|---|---|---|",
            *[f"| {n} | {a:.2f} | {b:.2f} | {c:.2f} | {sh(x)} |" for n, a, b, c, x in eras],
            "",
            "The rule and the main test were fixed before any result was seen. Trading cost more than 0.1% in the early decades. This is a research result, not investment advice.",
            "",
        ]
    )
    Path("century.md").write_text(text, encoding="utf-8")
    picture(D, cash, eras)
    print("\n" + text)
    return D, cash, main, eras


def picture(D, cash, eras, path="century.png"):
    """Left: what became of one dollar. Right: the Sharpe ratio in every era."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    look = {TAIL: "#0B5BB0", EQUAL: "#C87800", CALM: "#8A8A8A", MARKET: "#444444"}
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    f, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    for k, c in look.items():
        a.plot((1 + D[k]).cumprod(), color=c, lw=1.4, ls=":" if k == MARKET else "-", label=k)
    a.set_yscale("log")
    a.set_ylabel("Value of 1 dollar, after costs")
    a.set_title("What became of one dollar", loc="left", fontsize=10.5)
    a.legend(frameon=False, fontsize=9)
    names = ["all years"] + [e[0] for e in eras]
    both = [(sharpe(D[k].values, cash) for k in (TAIL, EQUAL, CALM))] + [e[1:4] for e in eras]
    V = np.array([list(v) for v in both])
    x = np.arange(len(names))
    for j, k in enumerate((TAIL, EQUAL, CALM)):
        b.bar(x + (j - 1) * 0.27, V[:, j], 0.25, color=look[k], label=k)
        for p, v in zip(x, V[:, j]):
            b.text(
                p + (j - 1) * 0.27,
                v,
                f"{v:.2f}",
                ha="center",
                va="bottom" if v >= 0 else "top",
                fontsize=8,
            )
    b.set_xticks(x, names, fontsize=9)
    b.set_ylabel("Sharpe ratio")
    b.axhline(0, color="#444", lw=0.8)
    b.set_title("Return for its risk, era by era", loc="left", fontsize=10.5)
    f.savefig(path, dpi=160)
    plt.close(f)


if __name__ == "__main__":
    run()
