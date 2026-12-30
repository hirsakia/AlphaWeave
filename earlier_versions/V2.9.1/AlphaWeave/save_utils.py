"""
AlphaWeave V2.9.1 — Run Artifact Saving

Serialises each recommender run to disk:
  • Linkage graph  → runs/{SECTOR}/linkage_graph_{date}.json
  • Recommendations (MMR + cosine + discovery) → runs/{SECTOR}/recommendations_{date}.md
  • Knowledge graph visualisation → runs/{SECTOR}/knowledge_graph_{date}.png
"""

import json
import os
from datetime import datetime

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving PNGs
import matplotlib.pyplot as plt
import pandas as pd

from .visualization import visualize_with_lags


def save_run(recommender, sector):
    """Persist all outputs of a recommender run to disk."""
    out_dir = f"runs/{sector}"
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d")

    # 1. Serialise the linkage graph (tickers, edges, sector)
    graph_data = {
        k: {"tickers": v.get("tickers", []), "edges": v.get("edges", []), "sector": v.get("sector", "")}
        for k, v in recommender.linkage_graph.items()
    }
    with open(f"{out_dir}/linkage_graph_{ts}.json", "w") as f:
        json.dump(graph_data, f, indent=2)

    # 2. Generate recommendations and write as markdown
    recs_mmr = recommender.recommend_multimodal(sector, top_n=15, use_mmr=True, mmr_lambda=0.5)
    recs_cos = recommender.recommend_multimodal(sector, top_n=15, use_mmr=False)
    disc     = recommender.discovery_score(sector)

    def to_list(x):
        if isinstance(x, pd.DataFrame):
            return x.to_dict(orient="records") if not x.empty else []
        return x or []

    with open(f"{out_dir}/recommendations_{ts}.md", "w") as f:
        f.write(f"# Run: {sector} — {ts}")
        f.write("## MMR Recommendations")
        for r in to_list(recs_mmr):
            f.write(f"- {r}")
        f.write("## Cosine Recommendations")
        for r in to_list(recs_cos):
            f.write(f"- {r}")
        f.write("## Discovery Scores")
        for r in to_list(disc):
            f.write(f"- {r}")

    # 3. Save knowledge graph visualisation as PNG
    visualize_with_lags(recommender, sector)
    plt.savefig(f"{out_dir}/knowledge_graph_{ts}.png", dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Saved run → {out_dir}/")
