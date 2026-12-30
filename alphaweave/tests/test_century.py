"""The hundred-year test, on invented files in the library's format. Run with: python -m pytest -q"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import century


def files(r, rf=0.01):
    """The two files as the library writes them."""
    line = lambda d, v: f"{d:%Y%m%d}," + ",".join(f"{x:8.2f}" for x in v)
    names = [f"I{i:<4d}" for i in range(r.shape[1])]
    body = "\r\n".join(
        line(d, np.where(np.isnan(v), -99.99, 100 * np.nan_to_num(v)))
        for d, v in zip(r.index, r.values)
    )
    other = "\r\n".join(line(d, 0 * v + 7) for d, v in zip(r.index, r.values))
    a = f"This file was created by CMPT_IND_RETS_DAILY using the 202609 CRSP database.\r\nIt contains value- and equal-weighted returns for 49 industry portfolios.\r\n\r\nMissing data are indicated by -99.99 or -999.\r\n\r\n\r\n  Average Value Weighted Returns -- Daily\r\n,{','.join(names)}\r\n{body}\r\n\r\n\r\n  Average Equal Weighted Returns -- Daily\r\n,{','.join(names)}\r\n{other}\r\n\r\nCopyright 2026 Eugene F. Fama and Kenneth R. French"
    m = 100 * np.nan_to_num(r.values).mean(1)
    b = (
        "This file was created by CMPT_ME_BEME_RETS_DAILY using the 202609 CRSP database.\r\n\r\n\r\n,Mkt-RF,SMB,HML,RF\r\n"
        + "\r\n".join(
            f"{d:%Y%m%d}, {x - rf:7.2f},   0.10,  -0.20,   {rf:.3f}" for d, x in zip(r.index, m)
        )
        + "\r\n\r\nCopyright 2026 Eugene F. Fama and Kenneth R. French"
    )
    return a, b


def invented(calm_pays, years=16, n=30, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("1990-01-01", periods=252 * years)
    m = rng.standard_t(5, len(days)) * 0.006
    vol = np.linspace(0.004, 0.02, n)
    beta = np.linspace(0.4, 1.6, n)
    reward = 0.0004 if calm_pays else 0
    r = pd.DataFrame(
        m[:, None] * beta
        + rng.standard_t(5, (len(days), n)) * vol * 0.77
        + 0.0001
        + reward * (1.6 - beta)
        + (0 if calm_pays else 0.0003 * beta),
        days,
    )
    r.iloc[:1500, 3] = np.nan
    return r


def test_the_files_are_read_right():
    r = invented(True, 1)
    a, b = files(r)
    x = century.table(a, "Average Value Weighted Returns -- Daily")
    f = century.table(b)
    assert (
        x.shape == r.shape and list(x.columns)[:2] == ["I0", "I1"] and np.isnan(x.iloc[:, 3]).all()
    )
    np.testing.assert_allclose(x.iloc[:, 5], r.iloc[:, 5], atol=6e-5)
    assert (
        f["RF"].iloc[0] == pytest.approx(1e-4)
        and list(f.columns) == ["Mkt-RF", "SMB", "HML", "RF"]
        and len(f) == len(r)
    )


def test_a_real_gain_is_found_and_none_is_not(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    import assess

    monkeypatch.setattr(assess, "DRAWS", 300)
    D, cash, main, eras = century.run(*files(invented(True)))
    assert (
        main[1] > 0
        and "| **yes** |" in Path("century.md").read_text()
        and Path("century.png").exists()
        and "nan" not in Path("century.md").read_text()
    )
    D, cash, main, eras = century.run(*files(invented(False)))
    assert not main[1] > 0


def test_costs_and_days():
    r = invented(True, 4)
    free, moved, n = century.portfolios(r, cost=0)
    paid, _, _ = century.portfolios(r)
    assert (paid.sum() <= free.sum() + 1e-9).all() and n >= 20 and moved[century.EQUAL] < 0.05
    M = century.Market((1 + r.fillna(0)).cumprod())
    assert (
        free.index[0]
        == M.px.index[M.buy[next(k for k, e in enumerate(M.ends) if e + 1 >= century.DAYS)] + 1]
    )
