"""
AlphaWeave V2.9.1 — Configuration & Constants

Central place for API keys, financial keyword sets, default hyperparameters,
and macro-anchor ticker lists used throughout the pipeline.
"""

import os

# ====================================================================
#  Polygon.io API key
#  Set via environment variable or override here.
# ====================================================================
POLYGON_API_KEY = os.environ.get("POLYGON_API_KEY", "your Polygon API")
os.environ["POLYGON_API_KEY"] = POLYGON_API_KEY

# ====================================================================
#  Financial keyword set — used to classify tickers as in-sector vs.
#  cross-sector.  A ticker whose Polygon description contains NONE of
#  these keywords is flagged as "cross-sector" for evaluation purposes.
# ====================================================================
FIN_KEYWORDS = {
    "bank", "banking", "financial", "insurance", "credit", "capital",
    "investment", "securities", "asset", "wealth", "lending", "loan",
    "mortgage", "broker", "fintech", "payment", "card", "exchange",
    "holding", "trust", "equity", "fund", "advisor",
}

# Major financial tickers that should never be pruned
FINANCIAL_WHITELIST = {
    "JPM", "C", "WFC", "MS", "BAC", "GS", "AXP", "V", "MA", "SCHW", "PNC",
}

# Curated macro anchors spanning major non-financial sectors
MACRO_ANCHORS = ["GLD", "TLT", "XOM", "UNH", "AMZN", "LMT", "BA", "CAT"]

# ====================================================================
#  Default hyperparameters
# ====================================================================
DEFAULT_HPARAMS = {
    # Universe construction
    "hops": 2,
    "max_per_hop": 10,
    "max_total": 60,
    "rate_limit_sec": 12.5,
    "min_market_cap": 5e9,
    # Training
    "feature_days": 60,
    "max_lag": 10,
    "corr_threshold": 0.25,
    "epochs": 800,
    "hidden": 96,
    "out_dim": 48,
    "text_out": 32,
    "lr": 0.001,
    "seed": 42,
    "cross_sector_weight": 2.5,
    "holdout_days": 126,
    "text_model": "all-MiniLM-L6-v2",
    # Recommendation
    "top_n": 15,
    "mmr_lambda": 0.5,
    "discovery_top_n": 20,
}
