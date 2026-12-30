"""
AlphaWeave V2.9.1 — Neural Network Models

Three components:

1. SAGE_LinkPredictor  — Return-only, two-layer GraphSAGE encoder with
                         dot-product decoder for link prediction.

2. MultimodalSAGE     — Gated fusion of return features + text embeddings.
                         Learnable per-node gate + residual connection.

3. mmr_rerank         — Maximal Marginal Relevance post-hoc re-ranking.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from sklearn.metrics.pairwise import cosine_similarity


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  SAGE_LinkPredictor
#  Two-layer GraphSAGE encoder with dot-product link-prediction head.
#  Uses ONLY return features (no text).  Serves as the simpler GNN.
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class SAGE_LinkPredictor(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        # Two SAGEConv layers progressively reduce dimensionality:
        #   in_channels → hidden_channels → out_channels
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, out_channels)

    def encode(self, x, edge_index):
        """Message-passing encoder: returns node-level embeddings."""
        h = F.relu(self.conv1(x, edge_index))
        h = F.dropout(h, p=0.3, training=self.training)  # regularise
        return self.conv2(h, edge_index)

    def decode(self, z, edge_label_index):
        """Dot-product score for each candidate edge."""
        src, dst = edge_label_index
        return (z[src] * z[dst]).sum(dim=-1)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  MultimodalSAGE
#  Learnable gated fusion of return features + text embeddings.
#  Key design choices (V2.5+):
#    • gate = sigmoid(Linear(cat(ret, text_proj)))  →  per-node blend
#    • residual skip from fused input to conv1 output
#    • heavier dropout (0.45) since small financial graphs overfit
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class MultimodalSAGE(torch.nn.Module):
    """V2.5: Learnable gated fusion + residual. Pure discovery mode (dimension-safe)."""
    def __init__(self, ret_dim, text_dim, text_out, hidden, out_dim):
        super().__init__()
        # Project high-dim text (e.g. 384d SBERT) down to text_out dims
        self.text_proj = torch.nn.Linear(text_dim, text_out)
        # Gate: learn a scalar importance weight per node
        self.gate = torch.nn.Linear(ret_dim + text_out, 1)
        # Layer-norm stabilises the fused representation
        self.ln = torch.nn.LayerNorm(ret_dim + text_out)
        # Two SAGEConv layers for message-passing
        self.conv1 = SAGEConv(ret_dim + text_out, hidden)
        self.conv2 = SAGEConv(hidden, out_dim)
        # Residual projection to match hidden dim
        self.res = torch.nn.Linear(ret_dim + text_out, hidden)

    def encode(self, ret_x, text_x, edge_index):
        """Fuse modalities → message-pass → return node embeddings."""
        # 1. Project text and concatenate with return features
        t = self.text_proj(text_x)
        x_cat = torch.cat([ret_x, t], dim=1)
        x = self.ln(x_cat)

        # 2. Compute per-node gate (how much text to inject)
        gate = torch.sigmoid(self.gate(x))

        # 3. Return-only baseline padded with zeros in text dimensions
        return_only = torch.cat([ret_x, torch.zeros_like(t)], dim=1)

        # 4. Soft blend: gate=1 → full multimodal, gate=0 → returns only
        fused = gate * x + (1 - gate) * return_only

        # 5. SAGEConv + residual connection + dropout
        h = F.relu(self.conv1(fused, edge_index)) + self.res(fused)
        h = F.dropout(h, p=0.45, training=self.training)
        return self.conv2(h, edge_index)

    def decode(self, z, edge_label_index):
        """Dot-product score for each candidate edge."""
        src, dst = edge_label_index
        return (z[src] * z[dst]).sum(dim=-1)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  MMR Re-ranking (Maximal Marginal Relevance)
#  Balances relevance to the seed ticker vs. diversity among picks.
#  lambda_=1.0  →  pure similarity (old behaviour)
#  lambda_=0.0  →  pure diversity
#  lambda_=0.5  →  good default for cross-sector discovery
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def mmr_rerank(embeddings_dict, seed_ticker, top_n=10, lambda_=0.5):
    """Maximal Marginal Relevance — balances relevance to seed vs diversity."""
    tickers = [t for t in embeddings_dict if t != seed_ticker]
    seed_vec = embeddings_dict[seed_ticker].reshape(1, -1)
    vecs = np.array([embeddings_dict[t] for t in tickers])

    # Relevance: cosine similarity of each candidate to the seed
    rel = cosine_similarity(seed_vec, vecs)[0]
    # Pairwise similarity among all candidates (for diversity penalty)
    sim_mat = cosine_similarity(vecs)

    selected_idx = []
    remaining = list(range(len(tickers)))

    while len(selected_idx) < top_n and remaining:
        if not selected_idx:
            # First pick: highest relevance to seed
            best = max(remaining, key=lambda i: rel[i])
        else:
            # Subsequent picks: MMR = λ·relevance – (1-λ)·max_sim_to_already_selected
            def mmr_score(i):
                max_sim_to_sel = max(sim_mat[i][j] for j in selected_idx)
                return lambda_ * rel[i] - (1 - lambda_) * max_sim_to_sel
            best = max(remaining, key=mmr_score)
        selected_idx.append(best)
        remaining.remove(best)

    return [(tickers[i], float(rel[i])) for i in selected_idx]
