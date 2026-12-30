"""Two honest tests. Are the links right? And does news about a company's partners reach its own stock?"""

import csv, math, random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from follow import MARKET, prices, surprises
from weave import KEEP, best


# ---------------------------------------------------------------- 1. are the links right?
def write_sheet(edges, path="label_me.csv", n=150, seed=0):
    """A shuffled sample from both methods, for a person to mark y or n. The method is not shown, so the marking is blind.
    A sheet that already has marks is never replaced."""
    if Path(path).exists():
        try:
            old = read_sheet(path)
            marks = int(old["correct (y/n)"].notna().sum())
        except Exception:
            old, marks = [], 1  # unreadable here, but perhaps somebody's work: leave it alone
        if marks:
            print(
                f"  {path} already has marks in it, so it stays as it is. Rename it to get a new one."
            )
            return len(old)
    rng, pools = random.Random(seed), {"model": {}, "rule": {}}
    for e in edges:
        if e["how"] == "rule" or e["p"] >= KEEP:
            pools[e["how"]].setdefault((e["supplier"], e["customer"], e["sentence"]), e)
    pick = {}
    for how, pool in pools.items():
        for k in rng.sample(sorted(pool), min(n // 2, len(pool))):
            pick[k] = pool[k]
    rows = list(pick.items())
    rng.shuffle(rows)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["n", "correct (y/n)", "claim", "sentence from the filing", "filing"])
        for i, (k, e) in enumerate(rows, 1):
            w.writerow(
                [
                    i,
                    "",
                    f"{e['supplier_name']} supplies {e['customer_name']}"
                    + (f" with {e['what']}" if e["what"] else ""),
                    e["sentence"][:900],
                    e["url"],
                ]
            )
    key = [
        dict(n=i, model=k in pools["model"], rule=k in pools["rule"], p=e["p"])
        for i, (k, e) in enumerate(rows, 1)
    ]
    pd.DataFrame(key).to_csv(path.replace(".csv", "_key.csv"), index=False)
    return len(rows)


def wilson(k, n, z=1.96):
    if not n:
        return float("nan"), 0, 1
    p = k / n
    d = 1 + z * z / n
    m = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, m - h, m + h


def read_sheet(path):
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError:  # some spreadsheet programs save in an older encoding
        return pd.read_csv(path, encoding="latin-1")


def score_sheet(path="label_me.csv"):
    a, key = read_sheet(path), pd.read_csv(path.replace(".csv", "_key.csv"))
    d = a.merge(key, on="n")
    mark = (
        d["correct (y/n)"].fillna("").astype(str).str.strip().str.lower().str[:1]
    )  # an empty cell is no mark (older pandas turns it into "nan")
    d = d[mark.isin(["y", "n"])].assign(ok=mark == "y")
    print(f"{len(d)} of {len(a)} marked")
    for name, m in (
        ("language model", d.model),
        ("keyword rule", d.rule),
        ("language model, very sure (0.9 or more)", d.model & (d.p >= 0.9)),
    ):
        p, lo, hi = wilson(int(d.ok[m].sum()), int(m.sum()))
        print(f"  {name:42s} {p:6.1%} correct (95% CI {lo:.0%} to {hi:.0%}), {int(m.sum())} links")


# ---------------------------------------------------------------- 2. does partners' news reach the stock?
def active(edges, days, life=400):
    """{date: {company: set of partners}} using only filings already public that day, and none older than about 13 months."""
    E = [
        (pd.Timestamp(e["filed"]), e["supplier"], e["customer"])
        for e in edges
        if e["how"] == "model" and e["p"] >= KEEP
    ]
    out = {}
    for d in days:
        up, down = defaultdict(set), defaultdict(set)
        for f, s, c in E:
            if f < d <= f + pd.Timedelta(days=life):
                up[c].add(s)
                down[s].add(c)
        out[d] = (up, down)
    return out


def monthly(edges, px, industry, side, rng):
    """Next month's return on partners' return this month, one regression per month (Fama and MacBeth, 1973).
    The company's own return and its industry's return this month are in the regression, so partners must add something new.
    The placebo swaps every partner for a random company from the partner's own industry."""
    m = np.log(px.resample("ME").last()).diff().iloc[1:]
    m = m[px.resample("ME").count().reindex(m.index) >= 15]
    ab = m.sub(m[MARKET], axis=0).drop(columns=MARKET)
    ind = pd.Series({c: industry.get(c, 0) for c in ab.columns})
    peers = {k: list(v) for k, v in ind.groupby(ind).groups.items()}
    ind_ret = pd.DataFrame(
        {
            c: (
                ab[[p for p in peers[ind[c]] if p != c]].mean(axis=1)
                if len(peers[ind[c]]) > 2
                else ab.mean(axis=1)
            )
            for c in ab.columns
        }
    )
    act, coef, fake, sizes = active(edges, m.index), [], [], []
    for t, nxt in zip(m.index[:-1], m.index[1:]):
        links = act[t][0 if side == "suppliers" else 1]
        rows, placebo = [], []
        for c, ps in links.items():
            real = [p for p in ps if p in ab.columns and p != c and np.isfinite(ab.at[t, p])]
            if (
                c in ab.columns
                and real
                and np.isfinite([ab.at[t, c], ab.at[nxt, c], ind_ret.at[t, c]]).all()
            ):
                base = [1, ab.at[t, c], ind_ret.at[t, c]]
                rows.append((ab.at[nxt, c], base, ab.loc[t, real].mean()))
                swap = [rng.choice(peers[ind[p]]) for p in real]
                placebo.append(
                    np.nanmean([ab.at[t, s] for s in swap] + [np.nan])
                    if np.isfinite(ab.loc[t, swap]).any()
                    else np.nan
                )
        if len(rows) < 20:
            continue
        y = np.array([r[0] for r in rows])
        y = np.clip(y, *np.quantile(y, [0.01, 0.99]))
        X = np.array([r[1] for r in rows])
        for z, into in ((np.array([r[2] for r in rows]), coef), (np.array(placebo), fake)):
            ok = np.isfinite(z)
            z = np.clip(z, *np.nanquantile(z, [0.01, 0.99]))
            into.append(
                np.linalg.lstsq(np.column_stack([X[ok], z[ok]]), y[ok], rcond=None)[0][-1]
                * np.nanstd(z)
            )
        sizes.append(len(rows))
    return np.array(coef), np.array(fake), sizes


def daily(edges, px, side, z_gate=3.0, seed=0):
    """After a partner's big surprise, how does the company's stock move the same day and the next days? Moves are signed by the partner's surprise."""
    own, z = surprises(px)
    act = active(
        edges, [d for d in own.index[own.index.is_month_end | (np.arange(len(own)) % 21 == 0)]]
    )
    keys, rows = sorted(act), []
    for k, end in zip(keys, keys[1:] + [own.index[-1] + pd.Timedelta(days=1)]):
        links = act[k][0 if side == "suppliers" else 1]
        window = own.index[(own.index > k) & (own.index <= end)]
        for c, ps in links.items():
            for p in ps:
                if c in own.columns and p in own.columns:
                    for d in window[(z.loc[window, p].abs() > z_gate).values]:
                        i = own.index.get_loc(d)
                        if i + 5 < len(own):
                            s = np.sign(z.at[d, p])
                            r = own[c].iloc[i : i + 6].values * s
                            if np.isfinite(r).all():
                                rows.append((d, r[0], r[1], r[2:6].sum()))
    if not rows:
        return None
    d = (
        pd.DataFrame(rows, columns=["date", "same day", "next day", "days 2 to 5"])
        .groupby("date")
        .mean()
    )  # one value per date, so linked events on a day count once
    rng = np.random.default_rng(seed)
    boot = np.array([d.values[rng.integers(0, len(d), len(d))].mean(0) for _ in range(2000)])
    return (
        len(rows),
        len(d),
        {
            c: (d[c].mean(), *np.quantile(boot[:, i], [0.025, 0.975]))
            for i, c in enumerate(d.columns)
        },
    )


def report(edges, px, industry, out="results.md"):
    lines = [
        "# Does partners' news reach the stock?",
        "",
        f"{len(best(edges)):,} links, {px.index[0].date()} to {px.index[-1].date()}. US-listed companies only.",
        "",
    ]
    for side, who in (
        ("customers", "supplier after its customers' month"),
        ("suppliers", "customer after its suppliers' month"),
    ):
        a, b, n = monthly(edges, px, industry, side, random.Random(0))
        if len(a) < 12:
            lines.append(f"- {who}: too few months with 20 linked companies")
            continue
        t = lambda x: x.mean() / (x.std(ddof=1) / math.sqrt(len(x)))
        lines += [
            f"## Return of the {who}",
            f"{len(a)} months, {np.mean(n):.0f} companies a month on average. One standard deviation of partners' return goes with:",
            "",
            "| | Next month's return | t |",
            "|---|---|---|",
            f"| Real partners | {a.mean():+.2%} | {t(a):.1f} |",
            f"| Random companies from the partners' industries | {b.mean():+.2%} | {t(b):.1f} |",
            f"| Difference | {(a - b).mean():+.2%} | {t(a - b):.1f} |",
            "",
        ]
        r = daily(edges, px, side)
        if r:
            lines += [
                f"After {r[0]:,} big partner surprises on {r[1]:,} dates, the stock moved in the same direction by:",
                "",
                "| | Move | 95% CI |",
                "|---|---|---|",
            ]
            lines += [
                f"| {k} | {v[0]:+.2%} | {v[1]:+.2%} to {v[2]:+.2%} |" for k, v in r[2].items()
            ] + [""]
    text = "\n".join(lines) + "\n"
    open(out, "w").write(text)
    print(text)
    return text
