"""The check of the claims, on series whose truth we know. Run with: python -m pytest -q"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import assess, pipeline, sales
from test_pipeline import world

rng = np.random.default_rng(0)
m = rng.standard_t(4, 1900) * 0.007 + 0.0004
c = np.full(1900, 0.0001)


def test_cash_and_market_are_not_taken_for_skill():
    mix = 0.7 * m + 0.3 * c
    assert (
        assess.cash_gap(mix, m, c) == pytest.approx(0, abs=1e-12)
        and assess.sharpe_gap(mix, m, c) == pytest.approx(0, abs=1e-12)
        and pipeline.worst(mix) > pipeline.worst(m)
    )
    assert assess.beyond_market(c + 0.02 / 252 + 1.3 * (m - c), m, c) == pytest.approx(0.02)
    x = assess.sure(assess.cash_gap, mix, m, c)
    assert x[1] <= 1e-9 and x[2] >= -1e-9
    good = m + 0.2 / 252 + rng.normal(0, 0.002, 1900)
    assert assess.sure(assess.sharpe_gap, good, m, c)[1] > 0


def test_luck_is_rarely_called_skill():
    r = np.random.default_rng(5)
    found = 0
    for _ in range(40):
        base = r.standard_t(4, 1900) * 0.007
        found += (
            assess.sure(
                assess.sharpe_gap,
                base + r.normal(0, 0.004, 1900),
                base + r.normal(0, 0.004, 1900),
                c,
            )[1]
            > 0
        )
    assert found <= 3


def test_simple_sizes():
    R = rng.normal(0, 1, (504, 30)) * np.linspace(0.005, 0.04, 30)
    w = assess.calm_sizes(R, 0.05)
    assert w.sum() == pytest.approx(1) and w.max() <= 2 / 30 + 1e-9 and w[2] >= w[15] > w[29]


def test_same_portfolios_as_the_pipeline_and_the_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data, links, ids, ind, _ = world(0.9, n_s=90, n_c=40, years=7)
    r = np.random.default_rng(0)
    days = pd.bdate_range("2016-01-04", "2025-03-20")
    n = len(days)
    market = r.standard_t(4, n) * 0.006
    px = pd.DataFrame(
        100
        * np.exp(
            np.cumsum(
                np.column_stack(
                    [
                        market,
                        *(
                            (0.4 + 1.4 * v) * market + r.standard_t(4, n) * (0.004 + 0.015 * v)
                            for v in r.uniform(0, 1, len(ids))
                        ),
                    ]
                ),
                0,
            )
        ),
        days,
        ["SPY", *ids],
    )
    M = pipeline.Market(px)
    T = sales.Table(
        data,
        links,
        ids,
        ind,
        [px.index[i].toordinal() for i in M.ends] + [px.index[-1].toordinal() + 1],
        3,
    )
    F = sales.forecasts(T)
    B = pipeline.money(T, F, px)
    monkeypatch.setattr(assess, "DRAWS", 200)
    A = assess.run(T, F, px, None, px[["SPY"]].rename(columns={"SPY": "RSP"}), ind)
    assert len(A["M"].H) == B["months"]
    for k, name in (
        ("all", pipeline.ALL),
        ("pick", pipeline.PICK),
        ("full", pipeline.FULL),
        ("spy", pipeline.INDEX),
    ):
        np.testing.assert_allclose(A["D"][k], B["curves"][name].pct_change().values[1:], atol=1e-9)
    name, _, n, real, gap = A["who"][0]
    assert (
        name == "All suppliers"
        and n == A["E"]["n"]
        and real[1] > 0
        and gap[1] > 0
        and abs(real[0] - A["E"]["real"][0]) < 0.3
        and A["who"][1][3][0] < real[0]
    )
    text = (tmp_path / "assess.md").read_text()
    assert (
        A["E"]["real"][1] > 0
        and A["E"]["gap"][1] > 0
        and "Do suppliers follow their real customers? | **yes**" in text
        and "nan" not in text
    )


def test_one_company_cannot_carry_the_result():
    """A single supplier that is always in the top fifth and always does well: drawing quarters anew does not notice, drawing suppliers anew does."""
    r = np.random.default_rng(2)
    q, s = np.repeat(np.arange(30), 100), np.tile(np.arange(100), 30)
    push = r.normal(0, 1, 3000)
    push[s == 7] = 9
    more = r.normal(0, 0.05, 3000)
    more[s == 7] += 2.0
    side = assess.fifths(push, q)
    assert (side == 1).sum() == (side == -1).sum() == 600 and (side[s == 7] == 1).all()
    v, by_q, _ = assess.apart(more, [side], q)
    w, by_s, _ = assess.apart(more, [side], s)
    assert (
        v == pytest.approx(w)
        and v > 8
        and np.quantile(by_q, 0.025) > 8
        and np.quantile(by_s, 0.025) < 1
    )
