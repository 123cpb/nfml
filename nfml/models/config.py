"""Model configuration dataclasses for serialisation and loading.

Replaces filename-based regex parsing with proper JSON config files.
"""
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union


@dataclass
class GNNConfig:
    """Configuration for GNN models.

    Parameters
    ----------
    architecture : str
        Model class name (e.g. ``"GATModel"``, ``"GCNModel"``).
    x_dim : int
        Input node feature dimension.
    h_dim : int
        Hidden layer dimension.
    n_conv_blocks : int
        Number of convolutional blocks.
    dropout : float
        Dropout probability.
    task_type : str
        ``"classification"`` or ``"regression"``.
    extra_kwargs : dict
        Additional keyword arguments for the model constructor
        (e.g. ``heads``, ``edge_dim``, ``pooling_methods``).
    """

    architecture: str = "GATModel"
    x_dim: int = 79
    h_dim: int = 64
    n_conv_blocks: int = 3
    dropout: float = 0.5
    task_type: str = "classification"
    extra_kwargs: Dict[str, Any] = field(default_factory=dict)

    def to_json(self, path: Path) -> None:
        """Save config to a JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = asdict(self)
        data["config_type"] = "gnn"
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def from_json(cls, path: Path) -> "GNNConfig":
        """Load config from a JSON file.

        Raises
        ------
        FileNotFoundError
            If *path* does not exist.
        json.JSONDecodeError
            If the file is not valid JSON.
        """
        path = Path(path)
        with open(path) as f:
            data = json.load(f)
        data.pop("config_type", None)
        return cls(**data)


@dataclass
class VAEConfig:
    """Configuration for VAE models.

    Parameters
    ----------
    x_dim : int
        Flattened input dimension.
    h_dim1 : int
        First hidden layer dimension.
    h_dim2 : int
        Second hidden layer dimension.
    z_dim : int
        Latent space dimension.
    """

    x_dim: int = 0
    h_dim1: int = 512
    h_dim2: int = 256
    z_dim: int = 128

    def __post_init__(self) -> None:
        if self.x_dim <= 0:
            raise ValueError(
                f"VAEConfig.x_dim must be positive, got {self.x_dim}"
            )

    def to_json(self, path: Path) -> None:
        """Save config to a JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = asdict(self)
        data["config_type"] = "vae"
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def from_json(cls, path: Path) -> "VAEConfig":
        """Load config from a JSON file."""
        path = Path(path)
        with open(path) as f:
            data = json.load(f)
        data.pop("config_type", None)
        return cls(**data)


@dataclass
class XGBoostConfig:
    """Configuration for XGBoost models operating on molecular fingerprints.

    Parameters
    ----------
    task_type : str
        ``"classification"`` or ``"regression"``.
    fp_type : str
        Fingerprint type used to generate input features (e.g. ``"ecfp"``).
        Stored for reproducibility and used at inference time.
    fp_size : int
        Fingerprint bit vector length.
    n_estimators : int
        Number of boosting rounds.
    max_depth : int
        Maximum tree depth.
    learning_rate : float
        Boosting learning rate (eta).
    subsample : float
        Row subsampling ratio per tree.
    colsample_bytree : float
        Feature subsampling ratio per tree.
    min_child_weight : int
        Minimum sum of instance weights in a child node.
    gamma : float
        Minimum loss reduction required to make a further partition.
    reg_alpha : float
        L1 regularisation term on weights.
    reg_lambda : float
        L2 regularisation term on weights.
    scale_pos_weight : float
        Balances positive and negative class weights (classification).
    extra_kwargs : dict
        Additional keyword arguments passed to the XGBoost constructor.
    """

    task_type: str = "classification"
    fp_type: str = "ecfp"
    fp_size: int = 2048
    n_estimators: int = 500
    max_depth: int = 6
    learning_rate: float = 0.1
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    min_child_weight: int = 1
    gamma: float = 0.0
    reg_alpha: float = 0.0
    reg_lambda: float = 1.0
    scale_pos_weight: float = 1.0
    extra_kwargs: Dict[str, Any] = field(default_factory=dict)

    def to_json(self, path: Path) -> None:
        """Save config to a JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = asdict(self)
        data["config_type"] = "xgboost"
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def from_json(cls, path: Path) -> "XGBoostConfig":
        """Load config from a JSON file.

        Raises
        ------
        FileNotFoundError
            If *path* does not exist.
        json.JSONDecodeError
            If the file is not valid JSON.
        """
        path = Path(path)
        with open(path) as f:
            data = json.load(f)
        data.pop("config_type", None)
        return cls(**data)


@dataclass
class TrainingConfig:
    """Configuration for a training run.

    Parameters
    ----------
    lr : float
        Learning rate.
    batch_size : int
        Batch size.
    epochs : int
        Number of training epochs.
    n_splits : int
        Number of k-fold splits.
    n_repeats : int
        Number of k-fold repeats.
    split_strategy : str
        Splitting strategy (``"kfold"``, ``"stratified"``, ``"scaffold"``).
    early_stopping_patience : int
        Epochs to wait before early stopping.
    class_weight : str, float, or None
        Strategy for handling class imbalance in classification tasks.
        ``None`` applies no weighting (default).  ``"balanced"``
        auto-computes the positive-class weight as *n_neg / n_pos* from
        the training data.  A ``float`` value is used directly as the
        positive-class weight (e.g. ``3.0`` weights positive samples 3x).
    """

    lr: float = 0.001
    batch_size: int = 32
    epochs: int = 100
    n_splits: int = 5
    n_repeats: int = 1
    split_strategy: str = "kfold"
    early_stopping_patience: int = 10
    class_weight: Optional[Union[str, float]] = None

    def to_json(self, path: Path) -> None:
        """Save config to a JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def from_json(cls, path: Path) -> "TrainingConfig":
        """Load config from a JSON file."""
        path = Path(path)
        with open(path) as f:
            data = json.load(f)
        return cls(**data)
