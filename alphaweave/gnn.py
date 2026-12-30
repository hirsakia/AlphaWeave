"""A graph neural network against the linear forecast (step 2, Predict).

Both get the same links and the same numbers on the same days, and both learn anew at every month end from the outcomes filed by then.
The linear model sees the average of a supplier's customers, one step away. The network walks two steps along the links:
    1. every neighbour (a customer, or a supplier of the supplier) looks at its own numbers and at the averages of its own customers and of its other suppliers
    2. the supplier collects what its neighbours made of that: separately for big customers, other customers and its own suppliers
So it can use what the linear model cannot: other suppliers of the same customer that have already reported, the customers' customers, and effects that are not straight lines.

It starts from the linear forecast and learns only what that one misses. Five networks each leave out another fifth of the past. On the fifth that a network did not learn from, we see how much of its correction is real, and the
correction is shrunk to that. Where nothing holds up, it is zero and the linear forecast stands. Everything is repeated with five seeds.
Fixed on invented data and before the first real result was opened: the settings below, and the main test: average miss (MAE) of the network, averaged over the seeds, against the linear model with the customers.
"""

import math

import numpy as np

import sales

KINDS = 3  # big customers | other customers | own suppliers
FOLDS, WIDTH, STEPS, RATE, DECAY, DROP, SHRINK = (
    5,
    16,
    80,
    0.01,
    0.01,
    0.3,
    True,
)  # networks for each seed | size | training steps | step size, falling to zero | weight decay | dropout | shrink the correction to what holds up on held-out quarters


class Graph:
    """For every row of the table: the supplier's own numbers, and one line for each of its neighbours (row, kind, what the neighbour knows)."""

    def __init__(self, T, industry, draws=0, seed=0):
        from scipy.sparse import csr_matrix

        S, Z, n = T.sales, T.spend, len(T.ids)
        code = np.unique([industry.get(i) or f"alone {i}" for i in T.ids], return_inverse=True)[1]
        rng = np.random.default_rng(seed)
        p = T.x[sales.PLAIN]
        self.own = np.column_stack(
            [p[:, 1] - p[:, 6], p[:, 2], p[:, 3] - p[:, 6], p[:, 4] - p[:, 6], p[:, 5] - p[:, 7]]
        ).astype(np.float32)
        rows, kinds, X, fake = [], [], [], [[] for _ in range(draws)]
        for j in np.unique(T.month):
            t = T.m[j]
            s_, c_, big = T.pairs(t)
            pair = s_ * n + c_
            now, e = S.look(t)
            spend, e2 = Z.look(t)
            all_, all2 = np.nanmedian(now), np.nanmedian(spend) if np.isfinite(spend).any() else 0.0
            A = csr_matrix((np.ones(len(s_)), (s_, c_)), (n, n))
            B = A.T.tocsr()
            there = np.flatnonzero(np.isfinite(now))
            order = there[np.argsort(code[there], kind="stable")]
            first, size = (
                np.searchsorted(code[order], code),
                np.bincount(code[there], minlength=code.max() + 1)[code],
            )
            here = np.flatnonzero(T.month == j)
            for end in np.unique(T.end[here]):
                r = here[T.end[here] == end]
                new, new2 = S.news(t, end, now, e), Z.news(t, end, spend, e2)
                mean_new, mean_new2 = (
                    float(np.nanmean(v)) if np.isfinite(v).sum() >= 10 else 0.0 for v in (new, new2)
                )
                V = np.column_stack([now - all_, new - mean_new, spend - all2, new2 - mean_new2])
                H = np.isfinite(V).astype(float)
                V = np.nan_to_num(V)
                C, Cn, P, Pn = (
                    A @ V,
                    A @ H,
                    B @ V,
                    B @ H,
                )  # sums over every company's customers and over its suppliers
                at = np.full(n, -1)
                at[T.who[r]] = r
                a, b = at[s_] >= 0, at[c_] >= 0
                row, me, v = np.r_[at[s_[a]], at[c_[b]]], np.r_[s_[a], c_[b]], np.r_[c_[a], s_[b]]
                rows.append(row)
                kinds.append(np.r_[np.where(big[a], 0, 1), np.full(b.sum(), 2)])

                def look(v):  # what a neighbour knows, without what it knows from me
                    sells, buys = (
                        np.isin(me * n + v, pair)[:, None],
                        np.isin(v * n + me, pair)[:, None],
                    )
                    c, cn, q, qn = (
                        C[v] - buys * V[me],
                        Cn[v] - buys * H[me],
                        P[v] - sells * V[me],
                        Pn[v] - sells * H[me],
                    )
                    return np.hstack(
                        [
                            V[v],
                            H[v],
                            c / np.maximum(cn, 1),
                            cn > 0,
                            q / np.maximum(qn, 1),
                            qn > 0,
                            np.log1p(qn[:, 1:2]),
                        ]
                    ).astype(np.float32)

                X.append(look(v))
                for d in range(draws):  # a random company of the neighbour's industry in its place
                    fake[d].append(
                        look(
                            np.where(
                                np.isfinite(now[v]),
                                order[
                                    np.minimum(
                                        first[v] + (rng.random(len(v)) * size[v]).astype(int),
                                        len(order) - 1,
                                    )
                                ],
                                v,
                            )
                        )
                    )
        self.row, self.kind, self.x = np.concatenate(rows), np.concatenate(kinds), np.vstack(X)
        self.fake = [np.vstack(f) for f in fake]


def device():
    """The graphics card with the most free memory, or the processor."""
    import torch

    if torch.cuda.is_available():
        free, i = max((torch.cuda.mem_get_info(i)[0], i) for i in range(torch.cuda.device_count()))
        if free > 3e9:
            return torch.device("cuda", i)
    return torch.device("cpu")


def forward(w, own, near, drop=0.0, gen=None):
    """The correction for every row, from every network. own: (rows, numbers). near: for each kind of neighbour (row of each line, lines, 1 / number of neighbours)."""
    import torch

    n = own.shape[0]
    many = w["w"].shape[0]
    keep = lambda h: (
        h * (torch.rand(h.shape, device=h.device, generator=gen) >= drop) / (1 - drop)
        if drop
        else h
    )
    z = [own.expand(many, -1, -1)]
    for k, (i, x, share) in enumerate(near):  # step 1: every neighbour. step 2: their average
        h = keep(torch.relu(torch.matmul(x, w["W"][:, k]) + w["b"][:, k]))
        z.append(torch.zeros(many, n, h.shape[2], device=h.device).index_add_(1, i, h) * share)
    return torch.matmul(keep(torch.relu(torch.matmul(torch.cat(z, 2), w["U"]) + w["c"])), w["w"])[
        ..., 0
    ]


def learn(own, y, group, near, own2, near2, seeds, seed, dev, steps=None, tell=None):
    """Trains FOLDS networks for each seed, for a fixed number of steps. Each leaves out its own fifth of the past, in time order. On those fifths we see how much of the correction is real, and it is shrunk to that (0 = nothing).
    Returns (seeds, rows to forecast): the average of a seed's networks, shrunk."""
    import torch

    gen = torch.Generator(dev).manual_seed(seed)
    many, n = seeds * FOLDS, len(y)
    D0, D = own.shape[1], near[0][1].shape[-1]
    r = lambda *s: torch.randn(*s, device=dev, generator=gen)
    scale = 1.4826 * y.abs().median().clamp_min(1e-6)
    y = y / scale
    out = (torch.arange(n, device=dev) * FOLDS // n)[None] == (
        torch.arange(many, device=dev) % FOLDS
    )[:, None]
    train = ~out / (~out).sum(1, keepdim=True)
    w = dict(
        W=r(many, KINDS, D, WIDTH) * math.sqrt(2 / D),
        b=torch.zeros(many, KINDS, 1, WIDTH, device=dev),
        U=r(many, D0 + KINDS * WIDTH, WIDTH) * math.sqrt(2 / (D0 + KINDS * WIDTH)),
        c=torch.zeros(many, 1, WIDTH, device=dev),
        w=torch.zeros(many, WIDTH, 1, device=dev),
    )
    for v in w.values():
        v.requires_grad_(True)
    opt = torch.optim.AdamW(w.values(), lr=RATE, weight_decay=DECAY)
    steps = steps or STEPS
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = RATE * (1 - step / steps)
        opt.zero_grad(set_to_none=True)
        (
            torch.nn.functional.huber_loss(
                forward(w, own, near, DROP, gen), y.expand(many, -1), reduction="none", delta=1.345
            )
            * train
        ).sum().backward()
        opt.step()
    with torch.no_grad():
        f = (
            (forward(w, own, near) * out).view(seeds, FOLDS, -1).sum(1)
        )  # every past row, from the network that did not learn from it
        k = torch.zeros(seeds, int(group.max()) + 1, device=dev)
        one = torch.bincount(group).clamp_min(1)
        f = f - (k.index_add_(1, group, f) / one)[:, group]
        h = torch.clamp(1.345 / y.abs().clamp_min(1e-9), max=1)
        den = (h * f * f).sum(1).clamp_min(1e-9)
        part = (h * y * f).sum(1) / den
        se = ((h * (y - part[:, None] * f) * f) ** 2).sum(1).sqrt() / den
        real = (
            (part * (1 - (se / part.abs().clamp_min(1e-9)) ** 2).clamp_min(0)).clamp(0, 1)
            if SHRINK
            else torch.ones_like(part)
        )
        if tell is not None:
            tell.append(real.cpu().numpy())
        return (forward(w, own2, near2) * scale).view(seeds, FOLDS, -1).mean(1) * real[:, None]


def walk(
    T,
    G,
    X,
    seeds=5,
    seed=0,
    x=None,
    every=1,
    only_last=False,
    dev=None,
    linked=True,
    first=sales.FIRST,
    tell=None,
):
    """(seeds, rows): what every seed adds to the linear forecast, each time from networks that have only seen outcomes filed by that day. x: other lines for the neighbours, to test random companies. linked=False: the same network without neighbours."""
    import torch

    dev = dev or device()
    out = np.zeros((seeds, len(T.y)))
    use = T.last.astype(bool)
    x = G.x if x is None else x
    q = np.array([sales.quarter(e + 91) for e in T.end])
    months = np.unique(T.month)
    to = lambda a: torch.as_tensor(a, device=dev)

    def part(rows, sd0, sd):
        """What the network gets for some rows."""
        at = np.full(len(T.y), -1)
        at[rows] = np.arange(len(rows))
        near = []
        for k in range(KINDS):
            m = np.flatnonzero((G.kind == k) & (at[G.row] >= 0)) if linked else np.zeros(0, int)
            i = at[G.row[m]]
            near.append(
                (
                    to(i),
                    to(np.clip(x[m] / sd, -5, 5)),
                    to((1 / np.maximum(np.bincount(i, minlength=len(rows)), 1)).astype(np.float32))[
                        None, :, None
                    ],
                )
            )
        return to(np.clip(G.own[rows] / sd0, -5, 5)), near

    for a in range(0, len(months), every):
        j = months[a]
        seen = np.flatnonzero(use & (T.told <= T.m[j]))
        rows = np.flatnonzero(np.isin(T.month, months[a : a + every]) & (use | (not only_last)))
        if len(seen) < first or not len(rows):
            continue
        seen = seen[np.lexsort((T.who[seen], T.end[seen]))]
        c = sales.fit(X[seen], T.y[seen])
        y = T.y[seen] - X[seen] @ c  # what the linear model misses
        for g in np.unique(q[seen]):  # without what hit everybody in that quarter
            i = q[seen] == g
            y[i] -= np.median(y[i])
        sd0, sd = np.maximum(G.own[seen].std(0), 1e-3), np.maximum(
            x[np.isin(G.row, seen)].std(0), 1e-3
        )
        own, near = part(seen, sd0, sd)
        own2, near2 = part(rows, sd0, sd)
        out[:, rows] = (
            learn(
                own,
                to(y.astype(np.float32)),
                to(np.unique(q[seen], return_inverse=True)[1]),
                near,
                own2,
                near2,
                seeds,
                seed + int(j),
                dev,
                tell=tell,
            )
            .cpu()
            .numpy()
        )
    return out


# ---------------------------------------------------------------- forecasts and tests
def forecasts(T, F, industry, seeds=5, every=1, dev=None):
    """{version: (seeds, rows)} and how much of the corrections held up, month by month. Random companies: another set for each seed."""
    dev = dev or device()
    G = Graph(T, industry, seeds)
    X, base = T.x[sales.SPEND], F[sales.SPEND]
    tell = []
    print(
        f"Training the network on {'the graphics card' if dev.type == 'cuda' else 'the processor'}",
        flush=True,
    )
    N = {sales.NET: base + walk(T, G, X, seeds, every=every, dev=dev, tell=tell)}
    print("  1 of 3: with the links", flush=True)
    N[sales.ALONE] = base + walk(T, G, X, seeds, every=every, dev=dev, linked=False, only_last=True)
    print("  2 of 3: without them", flush=True)
    N[sales.SWAPPED] = np.vstack(
        [
            base
            + walk(T, G, X, 1, seed=1000 * d, x=G.fake[d], every=every, dev=dev, only_last=True)
            for d in range(seeds)
        ]
    )
    print("  3 of 3: with random companies", flush=True)
    return N, np.array(tell).mean(1) if tell else np.zeros(1)


def judge(T, F, N, real):
    """The network against the linear model, on the same forecasts. A row's miss is the average over the seeds, so every seed is judged alone."""
    ok = T.last.astype(bool) & np.isfinite(F[sales.SPEND]) & np.isfinite(N[sales.NET][0])
    y, q, s = T.y[ok], np.array([sales.quarter(e + 91) for e in T.end[ok]]), T.who[ok]
    miss = {v: np.abs(y - f[:, ok]) for v, f in N.items()}
    line = np.abs(y - F[sales.SPEND][ok])
    m = {v: x.mean(0) for v, x in miss.items()}
    plain = F[sales.PLAIN][ok]
    spread = lambda f: sales.apart(y - plain, f[ok] - plain, q)
    net = N[sales.NET].mean(0)
    return dict(
        n=int(ok.sum()),
        rows={
            v: (
                float(x.mean()),
                float(np.quantile(x, 0.9)),
                float(np.mean(np.sign(y) == np.sign(N[v][:, ok]))),
            )
            for v, x in m.items()
        },
        seeds=[float(x) for x in miss[sales.NET].mean(1)],
        linear=float(line.mean()),
        gain=sales.sure(m[sales.NET] - line, (q, s)),
        links=sales.sure(m[sales.NET] - m[sales.ALONE], (q, s)),
        true=sales.sure(m[sales.NET] - m[sales.SWAPPED], (q, s)),
        real=float(real.mean()),
        size=float(np.abs(net - F[sales.SPEND])[ok].mean()),
        apart=spread(net),
        apart_linear=spread(F[sales.SPEND]),
    )
