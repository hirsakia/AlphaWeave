"""Draws the supply map: every dot is a company, every line a supply link read from an annual report.

    pip install networkx numpy scipy matplotlib pillow
    python draw_map.py                          # writes map.jpg, and the website's pictures if its folder is beside this one

The groups (colors) come from the links alone (Louvain method). Only their names are given here, by one well-known company in each."""
import json, urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
SITE = HERE.parent / "hirsakia.github.io"
BACK, REST = "#1f1f1f", "#7d7d7d"
plt.rcParams["font.family"] = ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"]; __import__("logging").getLogger("matplotlib.font_manager").setLevel("ERROR")
# group: a company that names it, its color, companies whose names are written on the map
GROUPS = {
    "Chips and computers": ("NVDA", "#7ccfb9", ["TSMC", "Nvidia", "Broadcom", "Samsung Electronics", "Intel"]),
    "Cloud and internet": ("AMZN", "#8ab4f8", ["Amazon", "Google (Alphabet)", "Microsoft", "Apple"]),
    "Drugs and health": ("PFE", "#e79aab", ["Pfizer", "Eli Lilly", "McKesson", "Roche"]),
    "Retail": ("WMT", "#dcc48e", ["Walmart", "Target", "Costco"]),
    "Aircraft and defense": ("BA", "#b7a3e8", ["Boeing", "Airbus", "Lockheed Martin"]),
    "Cars and trucks": ("F", "#a5d18a", ["Ford", "Toyota", "Cummins"]),
    "Oil and gas": ("XOM", "#e8a477", ["ExxonMobil", "Chevron", "Shell"]),
    "Phones and media": ("T", "#86cde6", ["AT&T", "Verizon", "Comcast"]),
}


def read():
    """-> companies [name, ticker], links [supplier, customer, ...]"""
    f = SITE / "alphaweave" / "map.js"
    text = f.read_text() if f.exists() else urllib.request.urlopen("https://hirsakia.github.io/alphaweave/map.js").read().decode()
    M = json.loads(text[text.index("window.MAP =") + 12:].strip().rstrip(";"))
    return M[0]["c"], M[1:]


def network(companies, links):
    """The largest connected part, its groups, and a color for each company."""
    G = nx.Graph(); G.add_edges_from((a, b) for a, b, *_ in links if a != b)
    G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    parts = sorted(nx.community.louvain_communities(G, resolution=.9, seed=4), key=len, reverse=True)
    group = {i: k for k, p in enumerate(parts) for i in p}
    ticker = {t: i for i, (_, t) in enumerate(companies)}
    named = {}
    for name, (t, _, _) in GROUPS.items():
        if t in ticker and ticker[t] in group:
            named.setdefault(group[ticker[t]], name)                  # two names for one group: the first one stays
    return G, group, named


def places(G, group, radius, width, height, edge):
    """-> a place in pixels for each company. Linked companies pull each other together, all others push apart, and dots do not cover each other."""
    for a, b in G.edges:
        G[a][b]["pull"] = 1 if group[a] == group[b] else .06             # links inside a group pull harder
    r, names = np.random.default_rng(1), sorted(set(group.values()))
    Q = nx.Graph(); Q.add_nodes_from(names)
    for a, b in G.edges:
        if group[a] != group[b]:
            w = Q.get_edge_data(group[a], group[b], dict(weight=0))["weight"]; Q.add_edge(group[a], group[b], weight=w + .1)
    first = nx.spring_layout(Q, seed=3, k=1.4)
    P = nx.spring_layout(G, pos={i: first[group[i]] + r.normal(0, .08, 2) for i in G}, weight="pull", k=1.9 / np.sqrt(len(G)), iterations=160, seed=1)
    X, R = np.array([P[i] for i in G]), np.array([radius[i] for i in G])
    if height > width:
        X = X[:, ::-1] * (-1, 1)
    X -= np.median(X, 0); far = np.linalg.norm(X, axis=1); limit = np.quantile(far, .8)
    X *= np.where(far > limit, (limit + (far - limit) * .3) / np.maximum(far, 1e-9), 1)[:, None]                         # brings loose ends closer
    size = np.array([width, height]); low, high = np.quantile(X, .004, 0), np.quantile(X, .996, 0)
    X = edge + (X - low) / (high - low) * (size - 2 * edge)
    for _ in range(400):                                                 # pushes dots apart that cover each other
        pairs = cKDTree(X).query_pairs(2 * R.max() + 2, output_type="ndarray"); d = X[pairs[:, 0]] - X[pairs[:, 1]]
        gap = np.linalg.norm(d, axis=1) + 1e-6; over = R[pairs].sum(1) + 1.2 - gap; hit = over > 0
        if not hit.any():
            break
        push = d[hit] / gap[hit, None] * over[hit, None]; mass = R[pairs[hit]] ** 2; part = mass / mass.sum(1, keepdims=True)
        np.add.at(X, pairs[hit, 0], push * part[:, 1:] * .7); np.add.at(X, pairs[hit, 1], -push * part[:, :1] * .7)
        X = np.clip(X, edge * .35, size - edge * .35)
    return dict(zip(G, X))


def draw(companies, G, group, named, files, width, height, text, dot):
    degree, nodes = dict(G.degree), list(G); radius = {i: dot * (1.4 + 1.75 * np.sqrt(degree[i])) for i in G}; P = places(G, group, radius, width, height, 40 * dot)
    color = {k: GROUPS[n][1] for k, n in named.items()}; ink = [color.get(group[i], REST) for i in nodes]
    fig = plt.figure(figsize=(width / 100, height / 100), dpi=100, facecolor=BACK); ax = fig.add_axes((0, 0, 1, 1)); ax.axis("off"); ax.set_xlim(0, width); ax.set_ylim(0, height)
    for a, b in G.edges:
        same = group[a] == group[b]
        ax.plot(*zip(P[a], P[b]), color=color.get(group[a], REST) if same else REST, lw=.6, alpha=.4 if same else .15, zorder=1)
    ax.scatter(*np.array([P[i] for i in nodes]).T, s=[(2 * radius[i] * .72) ** 2 for i in nodes], c=ink, linewidths=0, zorder=2)
    halo = [pe.withStroke(linewidth=text / 4.5, foreground=BACK)]; fig.canvas.draw(); taken = []

    def write(x, y, words, tries, **look):
        """Puts words at the first free place around a point."""
        for dx, dy, side, up in tries:
            t = ax.annotate(words, (x, y), (dx, dy), textcoords="offset points", ha=side, va=up, path_effects=halo, zorder=4, **look)
            box = t.get_window_extent().expanded(1.04, 1.1)
            if box.x0 > 4 and box.y0 > 4 and box.x1 < width - 4 and box.y1 < height - 4 and not any(box.overlaps(o) for o in taken):
                taken.append(box); return True
            t.remove()

    point = .72; index = {n: i for i, (n, _) in enumerate(companies)}     # points in a pixel
    for k, name in named.items():                                    # group names above or below their dots
        Q = np.array([P[i] for i in nodes if group[i] == k]); x, (low, high) = np.median(Q[:, 0]), np.quantile(Q[:, 1], [.05, .95]); s = text * 1.45
        for y, up in [(high + s * d, "bottom") for d in (0, .8, 1.6)] + [(low - s * d, "top") for d in (0, .8, 1.6)] + [(high + s * d, "bottom") for d in (2.4, 3.2)]:
            if write(x, y, name, [(0, 0, "center", up), (s * 3, 0, "center", up), (-s * 3, 0, "center", up)], fontsize=s * point, fontweight="bold", color=color[k]):
                break
    for k, name in named.items():
        for n in GROUPS[name][2]:
            i = index.get(n)
            if i in P:
                d = (radius[i] + 3) * point
                write(*P[i], n.split(" (")[0].replace(" Electronics", ""), [(d, 0, "left", "center"), (-d, 0, "right", "center"), (0, d, "center", "bottom"), (0, -d, "center", "top")], fontsize=text * point * 1.05, color="white")
    for f in files:
        if f.parent.is_dir():
            fig.savefig(f, dpi=100, facecolor=BACK, pil_kwargs=dict(quality=88)); print("  wrote", f.relative_to(HERE.parent))
    plt.close(fig)


if __name__ == "__main__":
    companies, links = read(); G, group, named = network(companies, links); pictures = SITE / "Images"
    print(f"{len(companies):,} companies, {len(links):,} links. Drawn: the largest connected part, {len(G):,} companies in {len(set(group.values()))} groups")
    for k, n in named.items():
        big = sorted((i for i in G if group[i] == k), key=G.degree, reverse=True)[:6]
        print(f"  {n}: {sum(g == k for g in group.values())} companies, such as {', '.join(companies[i][0] for i in big)}")
    draw(companies, G, group, named, [HERE / "map.jpg", pictures / "supply_map_wide.webp"], 1880, 1000, 19, 1)
    draw(companies, G, group, named, [pictures / "preview.jpg"], 1200, 630, 14, .68)
    draw(companies, G, group, named, [pictures / "supply_map_tall.webp"], 780, 960, 16, .87)
