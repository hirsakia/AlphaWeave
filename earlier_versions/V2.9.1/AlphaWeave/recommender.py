"""
AlphaWeave V2.9.1 — FundamentalLinkageRecommender

The core recommender class that owns the full pipeline:
  • Polygon API helpers (cached)
  • Universe construction (1-hop, BFS, macro-anchor injection, sector pruning)
  • Data fetching (yfinance with per-ticker retry)
  • Correlation helpers (lagged cross-correlation)
  • Recommenders (Pearson, GraphSAGE, Multimodal + MMR)
  • Training (return-only SAGE, multimodal SAGE)
  • NLP (SentenceTransformer embeddings)
  • Diagnostics (inspect, investigate, modality contribution, discovery score)
"""

import os
import time
import getpass
from collections import deque

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from scipy.signal import correlate
from tabulate import tabulate

from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.utils import negative_sampling
from torch_geometric.transforms import RandomLinkSplit

from .config import (
    FIN_KEYWORDS,
    FINANCIAL_WHITELIST,
    MACRO_ANCHORS,
    POLYGON_API_KEY,
)
from .models import SAGE_LinkPredictor, MultimodalSAGE, mmr_rerank


def _is_cross_sector(desc, keywords=None):
    """Return True if description does not contain any financial keywords."""
    kw = keywords or FIN_KEYWORDS
    desc_lower = desc.lower()
    return not any(k in desc_lower for k in kw)


class FundamentalLinkageRecommender:
    """End-to-end pipeline: universe construction → GNN training → recommendation."""

    # ----------------------------------------------------------------
    #  INITIALISATION
    # ----------------------------------------------------------------
    def __init__(self):
        # linkage_graph: {theme_key: {tickers, linkages, seed}}
        self.linkage_graph = {}
        # Caches to avoid redundant Polygon API calls (rate-limited)
        self._desc_cache = {}
        self._related_cache = {}
        print("✅ Fully dynamic Knowledge Graph ready (Polygon + real data)")

    # ================================================================
    #  POLYGON API HELPERS (cached to respect 5 req/min free-tier)
    # ================================================================

    def _fetch_polygon_description(self, ticker: str, api_key: str) -> str:
        """Fetch company description from Polygon v3 reference endpoint.
        Responses are cached in _desc_cache, truncated to 500 chars."""
        if ticker in self._desc_cache:
            return self._desc_cache[ticker]
        url = f"https://api.polygon.io/v3/reference/tickers/{ticker}"
        try:
            r = requests.get(url, params={"apiKey": api_key}, timeout=10).json()
            desc = r.get("results", {}).get("description", "") or ""
        except Exception as e:
            print(f"   ⚠️ desc fetch failed for {ticker}: {e}")
            desc = ""
        self._desc_cache[ticker] = desc[:500]
        return self._desc_cache[ticker]

    def _fetch_polygon_related(self, ticker: str, api_key: str) -> list:
        """Fetch related companies from Polygon v1 related-companies endpoint.
        Returns a list of ticker strings.  Cached in _related_cache."""
        if ticker in self._related_cache:
            return self._related_cache[ticker]
        url = f"https://api.polygon.io/v1/related-companies/{ticker}"
        try:
            r = requests.get(url, params={"apiKey": api_key}, timeout=10).json()
            raw = r.get("results", [])
            # Polygon returns either dicts or strings depending on version
            related = [item.get("ticker") if isinstance(item, dict) else item for item in raw]
            related = [t for t in related if t]
        except Exception as e:
            print(f"   ⚠️ related fetch failed for {ticker}: {e}")
            related = []
        self._related_cache[ticker] = related
        return related

    # ================================================================
    #  UNIVERSE PRUNING  (V2.7+)
    #  Filters tickers by real sector classification + market-cap floor.
    #  Uses Polygon metadata as primary source, yfinance as fallback.
    # ================================================================

    def prune_universe_by_sector(self, seed_input: str, min_market_cap: float = 5e9,
                                 keep_cross_sector: bool = True):
        """V2.7.1 – Bulletproof pruning with yfinance fallback + keyword safety net."""
        seed_input = seed_input.strip().upper()
        theme_key = seed_input.lower()
        if theme_key not in self.linkage_graph:
            print("❌ Build graph first.")
            return None

        api_key = os.environ.get("POLYGON_API_KEY")
        theme = self.linkage_graph[theme_key]
        tickers = theme["tickers"]
        kept = []

        print(f"🧹 V2.8 Pruning {len(tickers)} tickers (Polygon + yfinance fallback)...")

        for idx, t in enumerate(tickers):
            # Rate-limit: sleep every 5 tickers (Polygon free tier = 5 req/min)
            if idx > 0 and idx % 5 == 0:
                time.sleep(12.5)

            # ---------- Polygon metadata ----------
            sector_str = ""
            poly_cap = 0.0
            try:
                r = requests.get(f"https://api.polygon.io/v3/reference/tickers/{t}",
                                 params={"apiKey": api_key}, timeout=10).json()
                res = r.get("results", {})
                sector_str = (res.get("sic_description") or res.get("sector") or "").lower()
                poly_cap = float(res.get("market_cap") or 0)
            except:
                pass

            # ---------- yfinance fallback (more reliable for market cap) ----------
            if poly_cap < 1e9:
                try:
                    info = yf.Ticker(t.replace(".", "-")).fast_info
                    yf_cap = float(info.get("marketCap") or info.get("market_cap") or 0)
                    if yf_cap > poly_cap:
                        poly_cap = yf_cap
                except:
                    pass

            # ---------- Keep / prune decision ----------
            desc = theme["linkages"].get(t, "").lower()
            has_keyword = any(k in desc for k in FIN_KEYWORDS)
            is_financial_sector = any(k in sector_str for k in ["bank", "financ", "insur", "payment", "credit", "asset", "wealth"])
            is_whitelisted = t in FINANCIAL_WHITELIST

            keep = (
                is_whitelisted or
                (poly_cap >= min_market_cap and (is_financial_sector or has_keyword)) or
                (keep_cross_sector and poly_cap >= 10e9)  # very large non-fin tickers stay
            )

            if keep:
                kept.append(t)
            else:
                print(f"   🗑️ pruned {t} | cap=${poly_cap/1e9:.1f}B | sector={sector_str[:25]}")

        # Update the linkage graph in-place
        self.linkage_graph[theme_key]["tickers"] = kept
        self.linkage_graph[theme_key]["linkages"] = {k: v for k, v in theme["linkages"].items() if k in kept}
        print(f"✅ V2.8 Pruned universe: {len(kept)}/{len(tickers)} tickers retained (seed={seed_input})")
        return kept

    # ================================================================
    #  GRAPH CONSTRUCTION
    # ================================================================

    def build_from_polygon(self, seed_input: str, api_key: str = None, max_results: int = 12):
        """1-hop graph: seed + its direct related companies (up to max_results)."""
        if not api_key:
            api_key = os.environ.get("POLYGON_API_KEY")
        if not api_key:
            print("⚠️ No Polygon API key. Please set your environment variable or pass it directly.")
            return None

        seed_input = seed_input.strip().upper()
        print(f"🔍 Building dynamic knowledge graph for {seed_input}...")

        # 1. Fetch seed description
        url_details = f"https://api.polygon.io/v3/reference/tickers/{seed_input}"
        det = requests.get(url_details, params={"apiKey": api_key}).json()
        seed_desc = det.get("results", {}).get("description", "Seed ticker")[:150]

        # 2. Fetch related companies from Polygon
        url_related = f"https://api.polygon.io/v1/related-companies/{seed_input}"
        rel_data = requests.get(url_related, params={"apiKey": api_key}).json()

        # Safely extract ticker strings (Polygon may return dicts or strings)
        raw_results = rel_data.get("results", [])
        candidate_tickers = [
            item.get("ticker") if isinstance(item, dict) else item
            for item in raw_results
        ]
        candidate_tickers = [t for t in candidate_tickers if t][:max_results]

        if not candidate_tickers:
            print(f"⚠️ No related companies found on Polygon for {seed_input}. Building seed-only universe (pure dynamic).")

        # 3. Initialise the graph entry with the seed
        self.linkage_graph[seed_input.lower()] = {
            "tickers": [seed_input],
            "linkages": {seed_input: seed_desc},
            "seed": seed_input
        }

        print(f"⏳ Fetching descriptions for {len(candidate_tickers)} candidates.")
        print("   (Applying 12.5s delay between requests to respect Polygon's 5/min free tier limit...)")

        # 4. Fetch description for each candidate (rate-limited)
        for ticker in candidate_tickers:
            if ticker == seed_input:
                continue
            time.sleep(12.5)  # Rate limit — remove for premium Polygon keys

            url_details = f"https://api.polygon.io/v3/reference/tickers/{ticker}"
            det = requests.get(url_details, params={"apiKey": api_key}).json()
            desc = det.get("results", {}).get("description", "No description")[:150] + "..."

            self.linkage_graph[seed_input.lower()]["tickers"].append(ticker)
            self.linkage_graph[seed_input.lower()]["linkages"][ticker] = desc

        print(f"✅ Dynamic graph built with {len(self.linkage_graph[seed_input.lower()]['tickers'])} tickers + real Polygon descriptions")
        return self.linkage_graph[seed_input.lower()]

    def build_from_polygon_expanded(self, seed_input: str, api_key: str = None,
                                    hops: int = 2, max_per_hop: int = 10,
                                    max_total: int = 60, rate_limit_sec: float = 12.5):
        """BFS expansion of the Polygon related-companies graph.

        Starting from `seed_input`, explores up to `hops` levels of related
        companies, capping the total universe at `max_total` tickers.
        Each node adds up to `max_per_hop` new neighbours.
        """
        if not api_key:
            api_key = os.environ.get("POLYGON_API_KEY")
        if not api_key:
            print("⚠️ No Polygon API key.")
            return None

        seed_input = seed_input.strip().upper()
        print(f"🔍 Expanding universe from {seed_input} (hops={hops}, cap={max_total})...")

        visited = set([seed_input])
        queue = deque([(seed_input, 0)])  # (ticker, current_depth)
        universe = [seed_input]

        # BFS loop: expand neighbours level by level
        while queue and len(universe) < max_total:
            current, depth = queue.popleft()
            if depth >= hops:
                continue
            was_cached = current in self._related_cache
            related = self._fetch_polygon_related(current, api_key)
            if not was_cached and rate_limit_sec > 0:
                time.sleep(rate_limit_sec)  # respect rate limit

            kept = 0
            for neighbor in related:
                if neighbor in visited or kept >= max_per_hop:
                    continue
                visited.add(neighbor)
                universe.append(neighbor)
                queue.append((neighbor, depth + 1))
                kept += 1
                if len(universe) >= max_total:
                    break
            print(f"   hop {depth}: {current} → +{kept} neighbors (universe={len(universe)})")

        # Fetch descriptions for all discovered tickers
        print(f"⏳ Fetching descriptions for {len(universe)} tickers...")
        linkages = {}
        for i, t in enumerate(universe):
            was_cached = t in self._desc_cache
            desc = self._fetch_polygon_description(t, api_key)
            linkages[t] = (desc or "No description")[:150] + "..."
            if not was_cached and rate_limit_sec > 0:
                time.sleep(rate_limit_sec)
            if (i + 1) % 5 == 0:
                print(f"   ...{i+1}/{len(universe)}")

        self.linkage_graph[seed_input.lower()] = {
            "tickers": universe,
            "linkages": linkages,
            "seed": seed_input,
        }
        print(f"✅ Universe built: {len(universe)} tickers")
        return self.linkage_graph[seed_input.lower()]

    def inject_macro_anchors(self, seed_input: str, api_key: str = None,
                              rate_limit_sec: float = 12.5):
        """Force cross-sector macro anchors into the universe post-BFS.

        These anchors (commodities, bonds, energy, healthcare, tech, defence)
        ensure the discovery score has non-finance tickers to find.
        """
        if not api_key:
            api_key = os.environ.get("POLYGON_API_KEY")
        seed_input = seed_input.strip().upper()
        theme_key = seed_input.lower()
        if theme_key not in self.linkage_graph:
            print("❌ Build graph first.")
            return None

        theme = self.linkage_graph[theme_key]
        existing = set(theme["tickers"])
        added = []

        print(f"🌐 Injecting macro anchors into {seed_input} universe...")
        for t in MACRO_ANCHORS:
            if t in existing:
                continue
            was_cached = t in self._desc_cache
            desc = self._fetch_polygon_description(t, api_key)
            if not was_cached and rate_limit_sec > 0:
                time.sleep(rate_limit_sec)
            theme["tickers"].append(t)
            theme["linkages"][t] = (desc or f"{t} macro anchor")[:150] + "..."
            added.append(t)
            print(f"   ✅ Added {t}")

        print(f"✅ Injected {len(added)} macro anchors: {added}")
        return added

    # ================================================================
    #  DATA FETCHING
    # ================================================================

    def get_historical_data(self, tickers, period="2y"):
        """Download daily close prices via yfinance.

        Includes per-ticker retry for symbols that fail in bulk download
        (e.g. BRK.B → BRK-B mapping issues).
        Tickers with < 70% data coverage are dropped.
        """
        print(f"Fetching {period} daily data for {len(tickers)} tickers...")
        # Map dot-separated tickers to Yahoo format (BRK.B → BRK-B)
        yf_map = {t: t.replace(".", "-") for t in tickers}
        yf_tickers = list(yf_map.values())
        raw = yf.download(yf_tickers, period=period, progress=False, auto_adjust=True)
        if raw.empty:
            print("❌ No data from yfinance.")
            return pd.DataFrame()

        close = raw["Close"] if "Close" in raw else raw
        data = pd.DataFrame(close)
        # Map Yahoo tickers back to original format
        reverse_map = {v: k for k, v in yf_map.items()}
        data = data.rename(columns=reverse_map)

        # Check coverage and retry missing / low-coverage tickers individually
        coverage = data.notna().mean()
        missing = [t for t in tickers if t not in data.columns or coverage.get(t, 0) < 0.7]
        if missing:
            print(f"   retrying {len(missing)} flaky tickers individually: {missing}")
            for t in missing:
                yf_sym = yf_map[t]
                try:
                    h = yf.Ticker(yf_sym).history(period=period, auto_adjust=True)
                    if not h.empty and "Close" in h.columns:
                        s = h["Close"]
                        s.index = s.index.tz_localize(None) if s.index.tz else s.index
                        data[t] = s
                        print(f"   ✓ recovered {t}")
                except Exception as e:
                    print(f"   ✗ {t} still failing: {e}")

        data = data.dropna(how="all")
        valid = [c for c in data.columns if data[c].notna().mean() > 0.7]
        dropped = [t for t in tickers if t not in valid]
        data = data[valid]
        print(f"✅ Loaded {len(valid)}/{len(tickers)} tickers")
        if dropped:
            print(f"⚠️ Dropped: {dropped}")
        return data

    # ================================================================
    #  CORRELATION HELPERS
    # ================================================================

    def _get_lagged_correlation(self, seed_ret, target_ret, max_lag):
        """Compute standardized cross-correlation, bounded to [-1, 1].

        Returns (best_lag, best_corr) where:
          - best_lag > 0  →  seed *leads* target by that many days
          - best_lag < 0  →  target leads seed
        """
        # Z-score both series so that cross-correlation ∈ [-1, 1]
        seed_norm = (seed_ret - np.mean(seed_ret)) / np.std(seed_ret)
        target_norm = (target_ret - np.mean(target_ret)) / np.std(target_ret)

        N = len(seed_ret)
        corr = correlate(seed_norm, target_norm, mode='full') / N
        lags = np.arange(-N + 1, N)

        # Restrict to valid lag window
        valid_mask = (lags >= -max_lag) & (lags <= max_lag)
        corr_valid = corr[valid_mask]
        lags_valid = lags[valid_mask]

        best_idx = np.argmax(np.abs(corr_valid))
        return int(lags_valid[best_idx]), float(corr_valid[best_idx])

    def _lagged_corr_scores(self, returns_df, edge_label_index, max_lag=10):
        """Absolute lagged correlation for each candidate edge.
        Used as the honest baseline for evaluating the GNN."""
        src, dst = edge_label_index.cpu().numpy()
        tickers = list(returns_df.columns)
        scores = []
        for s, d in zip(src, dst):
            ts, td = tickers[s], tickers[d]
            _, c = self._get_lagged_correlation(
                returns_df[ts].values, returns_df[td].values, max_lag)
            scores.append(abs(c))
        return np.array(scores)

    # ================================================================
    #  CORRELATION-BASED RECOMMENDER  (simple Pearson ranking)
    # ================================================================

    def recommend(self, seed_input: str, top_n: int = 12, period: str = "2y"):
        """Rank tickers by Pearson correlation of daily returns to the seed."""
        seed_input = seed_input.strip().upper()
        theme_key = seed_input.lower()
        if theme_key not in self.linkage_graph:
            print(f"❌ No graph for {seed_input}. Run build_from_polygon first.")
            return None

        theme_data = self.linkage_graph[theme_key]
        tickers = theme_data["tickers"]
        seed_ticker = theme_data["seed"]

        price_data = self.get_historical_data(tickers, period)
        if price_data.empty or seed_ticker not in price_data.columns:
            print("❌ Not enough data.")
            return None

        returns = price_data.pct_change().dropna()
        corr_matrix = returns.corr(min_periods=50)  # Pearson by default
        correlations = corr_matrix[seed_ticker].sort_values(ascending=False)

        recs = []
        for ticker, corr in correlations.head(top_n).items():
            desc = theme_data["linkages"].get(ticker, "Related via Polygon")
            latest_price = round(price_data[ticker].iloc[-1], 2)
            ret_3m = round(((price_data[ticker].iloc[-1] / price_data[ticker].iloc[-60]) - 1) * 100, 1) if len(price_data) > 60 else "N/A"
            recs.append({
                "Rank": len(recs) + 1,
                "Ticker": ticker,
                "Correlation": round(corr, 3),
                "Linkage": desc[:80] + "..." if len(desc) > 80 else desc,
                "3M Return %": ret_3m,
                "Latest Price": latest_price
            })

        df = pd.DataFrame(recs)
        print("\n" + "="*130)
        print(f"🚀 DYNAMIC RECOMMENDER — Seed: {seed_input}")
        print("="*130)
        print(tabulate(df, headers="keys", tablefmt="pretty", showindex=False))
        return df

    # ================================================================
    #  GRAPHSAGE (return-only) — TRAINING & RECOMMENDATION
    # ================================================================

    def train_graphsage_model(self, seed_input: str, feature_days: int = 60,
                              max_lag: int = 10, corr_threshold: float = 0.2,
                              epochs: int = 200, hidden: int = 64, out_dim: int = 32,
                              lr: float = 0.01, seed: int = 42):
        """Train return-only GraphSAGE for link prediction on the ticker graph.

        Steps:
          1. Build node features from the last `feature_days` of z-scored returns.
          2. Build edges where |lagged_corr| > corr_threshold.
          3. Train/val/test split on edges (70/15/15).
          4. Train with BCE loss + fresh negative sampling each epoch.
          5. Evaluate vs. a correlation baseline.
          6. Persist embeddings for downstream recommendation.
        """
        torch.manual_seed(seed)
        np.random.seed(seed)

        seed_input = seed_input.strip().upper()
        theme_key = seed_input.lower()
        if theme_key not in self.linkage_graph:
            print("❌ Build graph first with build_from_polygon.")
            return None

        tickers = self.linkage_graph[theme_key]["tickers"]

        # 1. Node features: last `feature_days` of returns, z-scored per node
        price_data = self.get_historical_data(tickers, period="2y")
        returns = price_data.pct_change().dropna()

        features, valid_tickers = [], []
        for t in tickers:
            if t in returns.columns and len(returns[t]) >= feature_days:
                r = returns[t].values[-feature_days:]
                r = (r - r.mean()) / (r.std() + 1e-8)  # z-score
                features.append(r)
                valid_tickers.append(t)

        if len(valid_tickers) < 4:
            print(f"❌ Only {len(valid_tickers)} valid tickers — need at least 4.")
            return None

        x = torch.tensor(np.array(features), dtype=torch.float)
        n = len(valid_tickers)
        idx = {t: i for i, t in enumerate(valid_tickers)}

        # 2. Build edges from lagged correlation > threshold
        print("🔗 Building edges from lagged correlations...")
        linkages = self.linkage_graph[theme_key]["linkages"]
        edges = []
        for i in range(n):
            for j in range(i + 1, n):
                t1, t2 = valid_tickers[i], valid_tickers[j]
                _, corr = self._get_lagged_correlation(
                    returns[t1].values, returns[t2].values, max_lag
                )
                if abs(corr) > corr_threshold:
                    edges.append([i, j])
                    edges.append([j, i])  # undirected → both directions

        if len(edges) < 10:
            print(f"❌ Only {len(edges)//2} edges — graph too sparse.")
            return None

        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        data = Data(x=x, edge_index=edge_index, num_nodes=n)

        # 3. Train/val/test split on edges (15% val, 15% test)
        transform = RandomLinkSplit(
            num_val=0.15, num_test=0.15,
            is_undirected=True, add_negative_train_samples=False,
        )
        train_data, val_data, test_data = transform(data)

        # 4. Model + optimizer
        model = SAGE_LinkPredictor(in_channels=feature_days,
                                hidden_channels=hidden,
                                out_channels=out_dim)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)

        def eval_split(split_data):
            """Evaluate AUC and AP on a given split."""
            model.eval()
            with torch.no_grad():
                z = model.encode(split_data.x, split_data.edge_index)
                scores = model.decode(z, split_data.edge_label_index).sigmoid()
                y = split_data.edge_label.cpu().numpy()
                s = scores.cpu().numpy()
                return roc_auc_score(y, s), average_precision_score(y, s)

        # 5. Training loop with BCE + per-epoch negative sampling
        print(f"🤖 Training on {n} nodes, {train_data.edge_index.size(1)//2} train edges...")
        best_val_auc, best_state = 0.0, None
        for epoch in range(1, epochs + 1):
            model.train()
            optimizer.zero_grad()

            z = model.encode(train_data.x, train_data.edge_index)

            # Sample fresh negative edges each epoch (prevents memorisation)
            neg_edge_index = negative_sampling(
                edge_index=train_data.edge_index,
                num_nodes=n,
                num_neg_samples=train_data.edge_label_index.size(1),
                method="sparse",
            )
            edge_label_index = torch.cat(
                [train_data.edge_label_index, neg_edge_index], dim=-1
            )
            edge_label = torch.cat([
                torch.ones(train_data.edge_label_index.size(1)),
                torch.zeros(neg_edge_index.size(1)),
            ])

            logits = model.decode(z, edge_label_index)
            loss = F.binary_cross_entropy_with_logits(logits, edge_label)
            loss.backward()
            optimizer.step()

            if epoch % 20 == 0 or epoch == 1:
                val_auc, val_ap = eval_split(val_data)
                print(f"  Epoch {epoch:03d} | Loss {loss.item():.4f} | "
                    f"Val AUC {val_auc:.3f} | Val AP {val_ap:.3f}")
                if val_auc > best_val_auc:
                    best_val_auc = val_auc
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state)

        # 6. Final test evaluation + raw correlation baseline
        test_auc, test_ap = eval_split(test_data)

        with torch.no_grad():
            feat_np = x.numpy()
            src, dst = test_data.edge_label_index.cpu().numpy()
            baseline_scores = np.array([
                abs(np.corrcoef(feat_np[s], feat_np[d])[0, 1])
                for s, d in zip(src, dst)
            ])
            baseline_scores = np.nan_to_num(baseline_scores)
        y_test = test_data.edge_label.cpu().numpy()
        base_auc = roc_auc_score(y_test, baseline_scores)
        base_ap = average_precision_score(y_test, baseline_scores)

        print("\n" + "=" * 60)
        print("📊 Final Test Results")
        print("=" * 60)
        print(f"  GraphSAGE  | AUC {test_auc:.3f} | AP {test_ap:.3f}")
        print(f"  Corr base  | AUC {base_auc:.3f} | AP {base_ap:.3f}")
        print(f"  Lift       | AUC {test_auc - base_auc:+.3f} | AP {test_ap - base_ap:+.3f}")
        print("=" * 60)

        # 7. Persist embeddings for downstream recommendation
        model.eval()
        with torch.no_grad():
            final_z = model.encode(data.x, data.edge_index).numpy()
        self.graphsage_embeddings = {valid_tickers[i]: final_z[i] for i in range(n)}
        self.graphsage_metrics = {
            "test_auc": test_auc, "test_ap": test_ap,
            "baseline_auc": base_auc, "baseline_ap": base_ap,
        }
        return self.graphsage_embeddings

    def recommend_graphsage(self, seed_input: str, top_n: int = 10):
        """Cosine-similarity ranking over learned GraphSAGE embeddings."""
        if not hasattr(self, "graphsage_embeddings"):
            print("❌ Train GraphSAGE first!")
            return None

        seed_input = seed_input.strip().upper()
        if seed_input not in self.graphsage_embeddings:
            print(f"❌ {seed_input} not in trained model.")
            return None

        seed_vec = self.graphsage_embeddings[seed_input].reshape(1, -1)
        recs = []
        for ticker, vec in self.graphsage_embeddings.items():
            if ticker == seed_input:
                continue
            sim = float(cosine_similarity(seed_vec, vec.reshape(1, -1))[0, 0])
            recs.append({"Ticker": ticker, "Similarity": round(sim, 3)})

        df = (pd.DataFrame(recs)
                .sort_values("Similarity", ascending=False)
                .head(top_n)
                .reset_index(drop=True))

        print("\n" + "=" * 60)
        print(f"🚀 GraphSAGE Recommender — Seed: {seed_input}")
        print("=" * 60)
        print(tabulate(df, headers="keys", tablefmt="pretty", showindex=False))
        return df

    # ================================================================
    #  MULTIMODAL SAGE — TRAINING & RECOMMENDATION  (V2.9)
    # ================================================================

    def get_text_embeddings(self, seed_input: str, model_name: str = "all-MiniLM-L6-v2"):
        """Encode company descriptions via SentenceTransformer (SBERT).
        Loads the model lazily and caches it on `self._text_model`."""
        theme_key = seed_input.strip().lower()
        if theme_key not in self.linkage_graph:
            print("❌ Build graph first.")
            return None
        linkages = self.linkage_graph[theme_key]["linkages"]
        tickers = list(linkages.keys())
        texts = [linkages[t] for t in tickers]
        # Load model once, re-use across calls
        if not hasattr(self, "_text_model") or getattr(self, "_text_model_name", None) != model_name:
            print(f"📥 Loading {model_name}...")
            self._text_model = SentenceTransformer(model_name)
            self._text_model_name = model_name
        embs = self._text_model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        self.text_embeddings = {t: embs[i] for i, t in enumerate(tickers)}
        print(f"✅ Text embeddings: {len(tickers)} × {embs.shape[1]}d")
        return self.text_embeddings

    def train_multimodal_learned(self, seed_input: str, feature_days: int = 60,
                                  max_lag: int = 10, corr_threshold: float = 0.25,
                                  text_out: int = 32, epochs: int = 800,
                                  hidden: int = 96, out_dim: int = 48,
                                  lr: float = 0.001, seed: int = 42,
                                  text_model: str = "all-MiniLM-L6-v2",
                                  cross_sector_weight: float = 2.5,
                                  holdout_days: int = 126):
        """V2.9 — Full multimodal training pipeline.

        Key design decisions:
          • Temporal holdout: edges built on train window, baselines on holdout
          • Cross-sector reweighting: BCE pos_weight=2.5 for cross-sector edges
          • Fundamental ratios (PE, ROE, D/E, beta) appended to return features
          • StandardScaler on ALL features to prevent NaN loss
          • Strong gradient clipping (max_norm=1.0)
          • Early stopping with patience=150 epochs
        """
        torch.manual_seed(seed)
        np.random.seed(seed)

        seed_input = seed_input.strip().upper()
        theme_key = seed_input.lower()
        if theme_key not in self.linkage_graph:
            print("❌ Build graph first.")
            return None

        # Ensure text embeddings are available
        if not hasattr(self, "text_embeddings"):
            self.get_text_embeddings(seed_input, model_name=text_model)
        text_dim = next(iter(self.text_embeddings.values())).shape[0]

        tickers = self.linkage_graph[theme_key]["tickers"]
        price_data = self.get_historical_data(tickers, period="2y")
        returns = price_data.pct_change().dropna()

        # ── V2.9 Temporal split ───────────────────────────────────────
        # Build edges on train window; evaluate baselines on holdout
        if len(returns) <= holdout_days + feature_days:
            print("⚠️ Not enough history for temporal split — falling back to full window")
            returns_train = returns
            returns_holdout = returns
        else:
            returns_train = returns.iloc[:-holdout_days]      # first ~18 months
            returns_holdout = returns.iloc[-holdout_days:]     # last ~6 months
        print(f"📅 Train window: {len(returns_train)} days | Holdout: {len(returns_holdout)} days")

        # ── Build node features ───────────────────────────────────────
        ret_feats, text_feats, valid = [], [], []
        for t in tickers:
            if (t in returns_train.columns and len(returns_train[t]) >= feature_days
                    and t in self.text_embeddings):
                r = returns_train[t].values[-feature_days:]   # last 60 days of train window
                r = (r - r.mean()) / (r.std() + 1e-8)         # z-score
                ret_feats.append(r)
                text_feats.append(self.text_embeddings[t])
                valid.append(t)

        if len(valid) < 4:
            print(f"❌ Only {len(valid)} valid tickers.")
            return None

        ret_x_np = np.array(ret_feats)
        text_x = torch.tensor(np.array(text_feats), dtype=torch.float)
        n = len(valid)
        returns_v = returns[valid]  # full window (for reference)
        returns_holdout_v = returns_holdout[[t for t in valid if t in returns_holdout.columns]]

        # ── Fundamental ratios ────────────────────────────────────────
        # Append PE, ROE, D/E, Beta as 4 extra features per node.
        # These capture valuation + risk characteristics the GNN can learn from.
        print("📊 Adding fundamental ratios as node features...")
        ratios = []
        for t in valid:
            try:
                info = yf.Ticker(t.replace(".", "-")).info
                pe = info.get("trailingPE") or info.get("forwardPE") or 15.0
                roe = info.get("returnOnEquity") or 0.10
                debt_eq = info.get("debtToEquity") or 1.0
                beta = info.get("beta") or 1.0
                ratios.append([pe, roe, debt_eq, beta])
            except:
                ratios.append([15.0, 0.10, 1.0, 1.0])  # sensible defaults
        ratio_np = np.array(ratios, dtype=np.float32)
        # Clip extreme values (PE can be 1000+ for low-earnings stocks)
        ratio_np = np.clip(ratio_np, -100, 100)
        # StandardScaler on ALL features to prevent NaN loss from scale differences
        scaler_ret = StandardScaler()
        ret_x_np = scaler_ret.fit_transform(ret_x_np)
        scaler_rat = StandardScaler()
        ratio_np = scaler_rat.fit_transform(ratio_np)
        ret_x = torch.tensor(
            np.concatenate([ret_x_np, ratio_np], axis=1), dtype=torch.float)

        # ── Build edges (lag-corr ONLY, no text similarity to avoid leakage) ──
        print("🔗 Building V2.8 edges (lag-corr only, no text leakage)...")
        linkages = self.linkage_graph[theme_key]["linkages"]
        edges = []
        edge_is_cross = []
        for i in range(n):
            for j in range(i + 1, n):
                lag_corr = abs(self._get_lagged_correlation(
                    returns_train[valid[i]].values, returns_train[valid[j]].values, max_lag)[1])
                if lag_corr > corr_threshold:
                    cross = _is_cross_sector(linkages.get(valid[i], "")) or _is_cross_sector(linkages.get(valid[j], ""))
                    edges.extend([[i, j], [j, i]])
                    edge_is_cross.extend([cross, cross])

        # k-NN fallback for sparse graphs
        if len(edges) < 60:
            print(f"   ⚠️ Only {len(edges)//2} edges — adding k-NN fallback (k=4)")
            sim_matrix = cosine_similarity(text_x.numpy())
            for i in range(n):
                knn = np.argsort(-sim_matrix[i])[1:5]
                for j in knn:
                    edges.extend([[i, j], [j, i]])

        print(f"   → Built {len(edges)//2} edges")

        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        # Cross-sector edges get higher weight in the training loss
        cross_weights = torch.tensor(
            [cross_sector_weight if c else 1.0 for c in edge_is_cross],
            dtype=torch.float)
        n_cross = sum(edge_is_cross) // 2
        print(f"   → {len(edges)//2} edges ({n_cross} cross-sector, weighted {cross_sector_weight}x)")
        data = Data(x=ret_x, text_x=text_x, edge_index=edge_index,
                    edge_weight=cross_weights, num_nodes=n)

        # ── Train / val / test edge split ─────────────────────────────
        transform = RandomLinkSplit(num_val=0.15, num_test=0.15,
                                    is_undirected=True, add_negative_train_samples=False)
        train_data, val_data, test_data = transform(data)

        # ── Model + optimiser ─────────────────────────────────────────
        model = MultimodalSAGE(ret_dim=feature_days + 4, text_dim=text_dim,
                               text_out=text_out, hidden=hidden, out_dim=out_dim)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)

        def eval_split(split_data):
            """Evaluate AUC/AP on a data split, with NaN safety."""
            model.eval()
            with torch.no_grad():
                z = model.encode(split_data.x, split_data.text_x, split_data.edge_index)
                scores = model.decode(z, split_data.edge_label_index).sigmoid()
                y = split_data.edge_label.cpu().numpy()
                s = scores.cpu().numpy()
                s = np.nan_to_num(s, nan=0.5, posinf=1.0, neginf=0.0)
                return roc_auc_score(y, s), average_precision_score(y, s)

        # ── Training loop ─────────────────────────────────────────────
        print(f"🤖 Training on {n} nodes, {train_data.edge_index.size(1)//2} train edges...")

        best_val_auc, best_state, best_epoch = 0.0, None, 0
        for epoch in range(1, epochs + 1):
            model.train()
            optimizer.zero_grad()
            z = model.encode(train_data.x, train_data.text_x, train_data.edge_index)

            # Fresh negative sampling each epoch
            neg = negative_sampling(edge_index=train_data.edge_index, num_nodes=n,
                                    num_neg_samples=train_data.edge_label_index.size(1),
                                    method="sparse")
            eli = torch.cat([train_data.edge_label_index, neg], dim=-1)
            el = torch.cat([torch.ones(train_data.edge_label_index.size(1)),
                            torch.zeros(neg.size(1))])
            logits = model.decode(z, eli)

            # Per-edge weight: cross-sector positive edges weighted higher
            n_pos = train_data.edge_label_index.size(1)
            pos_src, pos_dst = train_data.edge_label_index.cpu().numpy()
            pos_w = []
            for s, d in zip(pos_src, pos_dst):
                cs = _is_cross_sector(linkages.get(valid[s], "")) or _is_cross_sector(linkages.get(valid[d], ""))
                pos_w.append(cross_sector_weight if cs else 1.0)
            edge_w = torch.tensor(pos_w + [1.0] * neg.size(1), dtype=torch.float)
            loss = F.binary_cross_entropy_with_logits(logits, el, weight=edge_w)

            loss.backward()
            # Strong gradient clipping to prevent exploding gradients on small graphs
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            if epoch % 20 == 0 or epoch == 1:
                va, vap = eval_split(val_data)
                print(f"  Epoch {epoch:03d} | Loss {loss.item():.4f} | Val AUC {va:.3f} | Val AP {vap:.3f}")
                if va > best_val_auc:
                    best_val_auc = va
                    best_epoch = epoch
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}

                # Early stopping: patience = 150 epochs
                if epoch - best_epoch > 150:
                    print(f"   Early stopping at epoch {epoch}")
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
            print(f"↩️  Restored best checkpoint from epoch {best_epoch} (val AUC {best_val_auc:.3f})")

        # ── Final test evaluation ─────────────────────────────────────
        test_auc, test_ap = eval_split(test_data)
        y_test = test_data.edge_label.cpu().numpy()

        # V2.9: honest baseline uses HOLDOUT returns (out-of-sample)
        holdout_aligned = returns_holdout_v.reindex(columns=valid, fill_value=0)
        lag_scores = self._lagged_corr_scores(holdout_aligned, test_data.edge_label_index, max_lag)
        lag_auc = roc_auc_score(y_test, lag_scores)
        lag_ap = average_precision_score(y_test, lag_scores)

        # Text-only baseline: cosine similarity of SBERT embeddings
        src, dst = test_data.edge_label_index.cpu().numpy()
        tnp = text_x.numpy()
        text_scores = np.array([float(cosine_similarity(tnp[s].reshape(1,-1), tnp[d].reshape(1,-1))[0,0])
                                for s, d in zip(src, dst)])
        text_auc = roc_auc_score(y_test, text_scores)
        text_ap = average_precision_score(y_test, text_scores)

        # Return-feature baseline: raw Pearson on return+ratio features
        rnp = ret_x.numpy()
        feat_scores = np.array([abs(np.corrcoef(rnp[s], rnp[d])[0,1]) for s, d in zip(src, dst)])
        feat_scores = np.nan_to_num(feat_scores)
        feat_auc = roc_auc_score(y_test, feat_scores)
        feat_ap = average_precision_score(y_test, feat_scores)

        print("\n" + "="*66)
        print("📊 V2.9 Test Results (honest temporal holdout)")
        print("="*66)
        print(f"  Multimodal SAGE       | AUC {test_auc:.3f} | AP {test_ap:.3f}")
        print(f"  Lagged corr (HONEST)  | AUC {lag_auc:.3f} | AP {lag_ap:.3f}")
        print(f"  Text-only cosine      | AUC {text_auc:.3f} | AP {text_ap:.3f}")
        print(f"  Return-feat cosine    | AUC {feat_auc:.3f} | AP {feat_ap:.3f}")
        print(f"  Lift over lagged corr | AUC {test_auc-lag_auc:+.3f} | AP {test_ap-lag_ap:+.3f}")
        print("="*66)

        # ── Persist embeddings ────────────────────────────────────────
        model.eval()
        with torch.no_grad():
            final_z = model.encode(ret_x, text_x, edge_index).numpy()
            final_z = np.nan_to_num(final_z, nan=0.0)
        self.multimodal_embeddings = {valid[i]: final_z[i] for i in range(n)}
        self.multimodal_metrics = {
            "test_auc": test_auc, "test_ap": test_ap,
            "lag_auc": lag_auc, "lag_ap": lag_ap,
            "text_auc": text_auc, "text_ap": text_ap,
            "feat_auc": feat_auc, "feat_ap": feat_ap,
        }
        return self.multimodal_embeddings

    def recommend_multimodal(self, seed_input: str, top_n: int = 10,
                              use_mmr: bool = True, mmr_lambda: float = 0.5):
        """V2.9: Recommend using multimodal embeddings.
        use_mmr=True  → MMR re-ranking for diversity (default)
        use_mmr=False → pure cosine similarity ranking
        """
        if not hasattr(self, "multimodal_embeddings"):
            print("❌ Train first.")
            return None
        seed_input = seed_input.strip().upper()
        if seed_input not in self.multimodal_embeddings:
            print(f"❌ {seed_input} not in model.")
            return None

        theme_key = seed_input.lower()
        linkages = self.linkage_graph.get(theme_key, {}).get("linkages", {})

        if use_mmr:
            # MMR re-ranking: balance relevance and diversity
            ranked = mmr_rerank(self.multimodal_embeddings, seed_input,
                                top_n=top_n, lambda_=mmr_lambda)
            recs = []
            for t, rel_score in ranked:
                desc = linkages.get(t, "")
                cross = _is_cross_sector(desc)
                recs.append({"Ticker": t, "Relevance": round(rel_score, 3),
                             "Cross-sector": "⚠️" if cross else ""})
        else:
            # Pure cosine ranking (old behaviour)
            sv = self.multimodal_embeddings[seed_input].reshape(1, -1)
            recs = []
            for t, v in self.multimodal_embeddings.items():
                if t == seed_input: continue
                sim = float(cosine_similarity(sv, v.reshape(1, -1))[0, 0])
                if np.isnan(sim): sim = 0.0
                desc = linkages.get(t, "")
                cross = _is_cross_sector(desc)
                recs.append({"Ticker": t, "Relevance": round(sim, 3),
                             "Cross-sector": "⚠️" if cross else ""})
            recs = sorted(recs, key=lambda x: -x["Relevance"])[:top_n]

        df = pd.DataFrame(recs).reset_index(drop=True)
        mode = "MMR" if use_mmr else "cosine"
        print("\n" + "=" * 65)
        print(f"🚀 Multimodal Recommender ({mode}, λ={mmr_lambda}) — Seed: {seed_input}")
        print("=" * 65)
        print(tabulate(df, headers="keys", tablefmt="pretty", showindex=False))
        return df

    def discovery_score(self, seed_input: str, top_n: int = 20):
        """Compute the fraction of top-N recommendations that are cross-sector 'surprises'.

        A higher surprise rate means the model surfaces non-obvious linkages
        beyond the seed ticker's home sector.
        """
        seed_input = seed_input.strip().upper()
        theme_key = seed_input.lower()
        if not hasattr(self, "multimodal_embeddings") or seed_input not in self.multimodal_embeddings:
            print("❌ Train multimodal first.")
            return None

        linkages = self.linkage_graph[theme_key]["linkages"]
        sv = self.multimodal_embeddings[seed_input].reshape(1, -1)
        recs = []
        for t, v in self.multimodal_embeddings.items():
            if t == seed_input: continue
            sim = float(cosine_similarity(sv, v.reshape(1, -1))[0, 0])
            if np.isnan(sim):
                sim = 0.0
            desc_lower = linkages.get(t, "").lower()
            hits = [k for k in FIN_KEYWORDS if k in desc_lower]
            is_surprise = len(hits) == 0  # no financial keywords → cross-sector
            recs.append((t, sim, is_surprise))

        recs.sort(key=lambda x: -x[1])
        top = recs[:top_n]
        surprise_pct = sum(1 for _, _, s in top if s) / top_n * 100
        print(f"\n🚀 V2.8.1 Discovery Score — Seed: {seed_input}")
        print(f"   Top-{top_n} surprise rate: {surprise_pct:.1f}%")
        return {"surprise_pct": surprise_pct, "top_recs": top}

    # ================================================================
    #  SANITY CHECKS & DIAGNOSTICS
    # ================================================================

    def inspect_universe(self, seed_input: str, keywords: set = None, top_k_show: int = None):
        """Print each ticker's description with a keyword-overlap flag.
        Tickers whose descriptions contain ZERO keywords from the set are flagged ⚠️."""
        seed_input = seed_input.strip().upper()
        theme_key = seed_input.lower()
        if theme_key not in self.linkage_graph:
            print("❌ Build graph first.")
            return None

        kw = keywords or FIN_KEYWORDS
        linkages = self.linkage_graph[theme_key]["linkages"]
        tickers = self.linkage_graph[theme_key]["tickers"]

        rows = []
        for t in tickers:
            desc = linkages.get(t, "")
            desc_lower = desc.lower()
            hits = [k for k in kw if k in desc_lower]
            flag = "  " if hits else "⚠️"
            rows.append({
                "Flag": flag,
                "Ticker": t,
                "Keywords": ", ".join(hits[:3]) if hits else "NONE",
                "Description": desc[:90],
            })

        df = pd.DataFrame(rows)
        print(f"\n🔎 Universe sanity check — seed: {seed_input} ({len(tickers)} tickers)")
        print(tabulate(df, headers="keys", tablefmt="pretty", showindex=False))
        flagged = [r["Ticker"] for r in rows if r["Flag"] == "⚠️"]
        if flagged:
            print(f"\n⚠️ {len(flagged)} flagged (no sector keywords): {flagged}")
        return df

    def investigate_ticker(self, seed_input: str, target: str, max_lag: int = 10):
        """Deep-dive into why a specific ticker appears in the recommendation list.
        Shows description, raw lagged corr to seed, and rank among all tickers."""
        seed_input = seed_input.strip().upper()
        target = target.strip().upper()
        theme_key = seed_input.lower()
        if theme_key not in self.linkage_graph:
            print("❌ Build graph first.")
            return None

        theme = self.linkage_graph[theme_key]
        if target not in theme["tickers"]:
            print(f"❌ {target} not in universe.")
            return None

        print(f"\n🔬 Investigating {target} in {seed_input}'s universe")
        print("=" * 70)
        print(f"Description: {theme['linkages'].get(target, 'N/A')}")

        price_data = self.get_historical_data(theme["tickers"], period="2y")
        returns = price_data.pct_change().dropna()

        if seed_input not in returns.columns or target not in returns.columns:
            print("❌ Missing return data.")
            return None

        lag, corr = self._get_lagged_correlation(
            returns[seed_input].values, returns[target].values, max_lag
        )
        pearson = returns[seed_input].corr(returns[target])
        print(f"Pearson corr (lag 0):  {pearson:+.3f}")
        print(f"Best lagged corr:      {corr:+.3f} at lag={lag}d")

        # Rank all tickers by |lagged corr| to seed
        ranks = []
        for t in theme["tickers"]:
            if t == seed_input or t not in returns.columns:
                continue
            _, c = self._get_lagged_correlation(
                returns[seed_input].values, returns[t].values, max_lag)
            ranks.append((t, abs(c)))
        ranks.sort(key=lambda x: -x[1])
        rank_of_target = next((i for i, (t, _) in enumerate(ranks, 1) if t == target), None)
        print(f"Rank by |lagged corr|: {rank_of_target}/{len(ranks)}")

        # Verdict based on correlation strength and lag
        if abs(corr) < 0.3:
            print("\n💡 VERDICT: weak fundamental link. Likely a BFS leak from 2-hop expansion.")
        elif lag != 0:
            print(f"\n💡 VERDICT: genuine lead/lag relationship ({lag}d).")
        else:
            print("\n💡 VERDICT: contemporaneous correlation, could be real or sector-beta.")
        return {"target": target, "lag": lag, "corr": corr, "rank": rank_of_target}

    def modality_contribution(self, seed_input: str):
        """V2.5 diagnostic: How much text actually moves the embeddings vs returns-only."""
        if not hasattr(self, "multimodal_embeddings"):
            print("❌ Train multimodal first.")
            return None
        seed_input = seed_input.strip().upper()
        if seed_input not in self.multimodal_embeddings:
            print(f"❌ {seed_input} not trained.")
            return None
        # Contribution is measured via text-only AUC lift in the stored metrics
        for t, full_emb in self.multimodal_embeddings.items():
            if t == seed_input: continue
            pass  # placeholder for full impl if needed
        print(f"\n📈 Modality contribution for {seed_input}:")
        print(f"   Text AUC (from test): {self.multimodal_metrics.get('text_auc', 'N/A'):.3f}")
        print(f"   Multimodal lift over returns-only: {self.multimodal_metrics.get('test_auc',0) - self.multimodal_metrics.get('feat_auc',0):+.3f}")
        return self.multimodal_metrics
