"""
AlphaWeave V2.9.1

A multimodal, graph-neural-network-based financial recommender system
that fuses return-based time-series features with NLP-derived company
descriptions to discover non-obvious cross-sector investment linkages.
"""

from .config import FIN_KEYWORDS, FINANCIAL_WHITELIST, MACRO_ANCHORS, DEFAULT_HPARAMS
from .models import SAGE_LinkPredictor, MultimodalSAGE, mmr_rerank
from .recommender import FundamentalLinkageRecommender
from .visualization import visualize_with_lags, push_to_neo4j
from .save_utils import save_run

__version__ = "2.9.1"

__all__ = [
    "FundamentalLinkageRecommender",
    "SAGE_LinkPredictor",
    "MultimodalSAGE",
    "mmr_rerank",
    "visualize_with_lags",
    "push_to_neo4j",
    "save_run",
    "FIN_KEYWORDS",
    "FINANCIAL_WHITELIST",
    "MACRO_ANCHORS",
    "DEFAULT_HPARAMS",
]
