"""Watches the companies a stock is built from, and speaks up only when one of them does something unusual by its own standards."""

from pathlib import Path

import numpy as np
import pandas as pd

MARKET = "SPY"


def prices(symbols, start, cache="data/prices.csv.gz", max_age_hours=12):
    """Daily closing prices adjusted for splits and dividends, one column per symbol, from Yahoo Finance."""
    import time

    f = Path(cache)
    have = (
        pd.read_csv(f, index_col=0, parse_dates=True)
        if f.exists() and time.time() - f.stat().st_mtime < max_age_hours * 3600
        else pd.DataFrame()
    )
    need = [s for s in dict.fromkeys([MARKET, *symbols]) if s and s not in have.columns]
    if need:
        import yfinance as yf

        for i in range(0, len(need), 100):
            px = yf.download(need[i : i + 100], start=start, auto_adjust=True, progress=False)[
                "Close"
            ]
            px.index = pd.to_datetime(px.index).tz_localize(None)
            have = px if have.empty else have.join(px, how="outer", rsuffix="_again")
        for s in need:  # a symbol Yahoo does not know is remembered as empty
            if s not in have.columns:
                have[s] = np.nan
        f.parent.mkdir(exist_ok=True)
        have.to_csv(f)
    return have


def surprises(px, market=MARKET, beta_days=250, half_life=60):
    """Each day's move against the market, in units of the company's own usual move. Uses only earlier days as the yardstick."""
    r = np.log(px).diff().replace([np.inf, -np.inf], np.nan)
    m = r[market]
    cov = r.rolling(beta_days, min_periods=120).cov(m)
    beta = cov.div(m.rolling(beta_days, min_periods=120).var(), axis=0).clip(-1, 4).shift(1)
    own = r - beta.mul(m, axis=0)
    usual = own.ewm(halflife=half_life, min_periods=60).std().shift(1)
    return own, own / usual


def gate(z, share=0.05, days=250):
    """The alarm level: the average size of a company's own worst 5% of days over the past year (its conditional value at risk)."""
    a = z.abs()

    def cvar(x):
        x = x[~np.isnan(x)]
        k = max(1, int(np.ceil(share * len(x))))
        return np.sort(x)[-k:].mean() if len(x) >= 60 else np.nan

    return a.rolling(days, min_periods=120).apply(cvar, raw=True).shift(1).clip(lower=2.5)


def alerts(px, last=10, factor=1.25):
    """[(date, symbol, move against the market, times its usual move)] of the last days that pass the gate, newest first."""
    own, z = surprises(px)
    level = gate(z) * factor
    hit = (z.abs() > level).iloc[-last:]
    return sorted(
        (
            (d, s, float(np.expm1(own.at[d, s])), float(z.at[d, s]))
            for s in hit.columns
            if s != MARKET
            for d in hit.index[hit[s]]
        ),
        reverse=True,
    )
