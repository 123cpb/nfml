"""Model architectures for molecular property prediction and generation."""

from nfml.models.gnn import (
    EnhancedModel,
    GATModel,
    GATPredictor,
    GatedGraphModel,
    GCNModel,
    GINModel,
    TransformerModel,
)
from nfml.models.vae import VAE
from nfml.models.config import GNNConfig, VAEConfig, XGBoostConfig, TrainingConfig
from nfml.models.xgboost import XGBoostModel

__all__ = [
    # Architectures
    "EnhancedModel",
    "GATModel",
    "GATPredictor",
    "GatedGraphModel",
    "GCNModel",
    "GINModel",
    "TransformerModel",
    "VAE",
    # XGBoost
    "XGBoostModel",
    # Config
    "GNNConfig",
    "VAEConfig",
    "XGBoostConfig",
    "TrainingConfig",
]
