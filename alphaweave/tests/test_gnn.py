"""The graph neural network, on invented companies. Run with: python -m pytest -q"""

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import gnn, sales
from test_pipeline import world

CPU = torch.device("cpu")


def test_every_neighbour_knows_the_right_numbers():
    data, links, ids, ind, months = world(0.5, n_s=40, n_c=15, years=4)
    links += [(links[0][0], "S0", "S1", True), (links[0][0], "S1", "S0", False)]
    T = sales.Table(data, links, ids, ind, months, 1)
    G = gnn.Graph(T, ind, 1)
    rng = np.random.default_rng(0)
    n = len(ids)
    assert len(G.row) == sum(
        ((s == w) | (c == w)).sum()
        for w, m in zip(T.who, T.month)
        for s, c, _ in (T.pairs(T.m[m]),)
    )
    for i in rng.choice(len(T.y), 25, replace=False):
        t, me, end = T.m[T.month[i]], T.who[i], T.end[i]
        s, c, big = T.pairs(t)
        (now, e), (spend, e2) = T.sales.look(t), T.spend.look(t)
        new, new2 = T.sales.news(t, end, now, e), T.spend.news(t, end, spend, e2)
        mean = lambda v: np.nanmean(v) if np.isfinite(v).sum() >= 10 else 0
        V = np.column_stack(
            [
                now - np.nanmedian(now),
                new - mean(new),
                spend - (np.nanmedian(spend) if np.isfinite(spend).any() else 0),
                new2 - mean(new2),
            ]
        )
        want = []
        for v, k in [
            *((b, 0 if g else 1) for a, b, g in zip(s, c, big) if a == me),
            *((a, 2) for a, b in zip(s, c) if b == me),
        ]:
            line = [np.nan_to_num(V[v]), np.isfinite(V[v])]
            for near in (
                [b for a, b in zip(s, c) if a == v and b != me],
                [a for a, b in zip(s, c) if b == v and a != me],
            ):  # its customers, its other suppliers
                X = V[near] if near else np.full((1, 4), np.nan)
                has = np.isfinite(X)
                line += [np.nan_to_num(X).sum(0) / np.maximum(has.sum(0), 1), has.any(0)]
            want.append(np.r_[k, np.concatenate(line), np.log1p(has[:, 1].sum())])
        m = G.row == i
        got = np.column_stack([G.kind[m], G.x[m]])
        key = lambda A: np.array(sorted(map(tuple, np.round(A, 5))))
        np.testing.assert_allclose(key(got), key(np.array(want)), atol=2e-5)


def test_it_finds_what_two_steps_show_and_nothing_else():
    rng = np.random.default_rng(3)
    data, links, ids, ind, months = world(0, n_s=150, n_c=30, years=6)
    T = sales.Table(data, links, ids, ind, months, 1)
    G = gnn.Graph(T, ind)
    X = T.x[sales.SPEND]
    base = sales.walk(T, X)
    real = []
    nothing = gnn.walk(T, G, X, 1, every=24, only_last=True, dev=CPU, tell=real)
    assert np.nanmean(np.abs(nothing)) < 0.002 and np.mean(real) < 0.15
    m = G.kind < 2
    two = np.bincount(G.row[m], weights=G.x[m, 16], minlength=len(T.y)) / np.maximum(
        np.bincount(G.row[m], minlength=len(T.y)), 1
    )
    T.y = T.y + 1.5 * two  # what the customers' other suppliers sell moves the supplier
    base = sales.walk(T, X)
    F = base + gnn.walk(T, G, X, 1, every=24, only_last=True, dev=CPU)[0]
    ok = T.last.astype(bool) & np.isfinite(F)
    miss = lambda f: np.abs(T.y - f)[ok].mean()
    alone = base + gnn.walk(T, G, X, 1, every=24, only_last=True, dev=CPU, linked=False)[0]
    assert miss(F) < 0.97 * miss(base) and miss(F) < 0.97 * miss(alone)


def test_nothing_that_was_filed_later_changes_the_network(monkeypatch):
    monkeypatch.setattr(gnn, "SHRINK", False)
    data, links, ids, ind, months = world(0.5, n_s=60, n_c=30, years=6)
    stop = months[45]
    rng = np.random.default_rng(1)
    out = []
    changed = {
        i: {
            k: [
                (e, f, a * rng.uniform(0.5, 2), b) if f > stop else (e, f, a, b) for e, f, a, b in v
            ]
            for k, v in d.items()
        }
        for i, d in data.items()
    }
    links2 = [l if l[0] <= stop else (l[0], l[1], ids[0], True) for l in links]
    for d, l in ((data, links), (changed, links2)):
        T = sales.Table(d, l, ids, ind, months, 1)
        f = gnn.walk(T, gnn.Graph(T, ind), T.x[sales.SPEND], 1, every=15, dev=CPU)[0]
        out.append(f[T.month < 45])
    np.testing.assert_allclose(*out, atol=1e-6)
    assert (out[0] != 0).sum() > 500


def test_forecasts_and_report():
    data, links, ids, ind, months = world(0.6, n_s=80, n_c=30, years=5)
    T = sales.Table(data, links, ids, ind, months, 2)
    F = sales.forecasts(T)
    N, real = gnn.forecasts(T, F, ind, seeds=2, every=20, dev=CPU)
    J = gnn.judge(T, F, N, real)
    assert (
        N[sales.NET].shape == (2, len(T.y))
        and len(J["seeds"]) == 2
        and 0 <= J["real"] <= 1
        and J["gain"][0] == pytest.approx(J["rows"][sales.NET][0] - J["linear"])
        and np.isfinite(N[sales.NET][0]).sum() == np.isfinite(F[sales.SPEND]).sum()
    )
