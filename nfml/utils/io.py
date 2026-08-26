"""
I/O utilities for saving/loading models and experiment tracking.

Deliberately free of any plotting dependency: this module sits on both the
training and inference import paths, so anything imported here is imported
everywhere.
"""

import logging
import os
import pickle
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import torch
from rdkit import Chem
from torch.utils.tensorboard import SummaryWriter

logger = logging.getLogger(__name__)

# Architecture names written by older versions of this codebase, which carried a
# backward-compatible alias layer in ``models/gnn.py``. That layer is gone, but
# ``config.json`` files in existing model bundles still name the aliases — 300 of
# the runs behind the NF paper record a ``*Predictor`` name. Map them onto the
# canonical classes so those bundles stay loadable.
#
# This is safe: the aliases were either plain rebindings or subclasses whose only
# difference was defaulting ``task_type`` to ``"regression"``. ``load_model_bundle``
# always passes ``task_type`` explicitly from the config, so the default never
# applied, and the subclasses added no parameters — state_dict keys are identical.
_LEGACY_ARCHITECTURE_ALIASES = {
    "Classifier": "GATModel",
    "GCNClassifier": "GCNModel",
    "GINClassifier": "GINModel",
    "GatedGraphClassifier": "GatedGraphModel",
    "TransformerClassifier": "TransformerModel",
    "EnhancedClassifier": "EnhancedModel",
    "Predictor": "GATPredictor",
    "GCNPredictor": "GCNModel",
    "GINPredictor": "GINModel",
    "GatedGraphPredictor": "GatedGraphModel",
    "TransformerPredictor": "TransformerModel",
    "EnhancedPredictor": "EnhancedModel",
}


def resolve_model_class(class_name: str) -> type:
    """Resolve a model class name to the actual class from ``nfml.models``.

    Legacy alias names found in older model bundles are mapped onto their
    canonical equivalents — see :data:`_LEGACY_ARCHITECTURE_ALIASES`.

    Parameters
    ----------
    class_name : str
        Name of the model class (e.g., ``"GATModel"``, ``"GCNPredictor"``).

    Returns
    -------
    type
        The model class.

    Raises
    ------
    ValueError
        If the class name is not found in ``nfml.models``.
    """
    import nfml.models as models_module

    resolved = _LEGACY_ARCHITECTURE_ALIASES.get(class_name, class_name)
    cls = getattr(models_module, resolved, None)
    if cls is None:
        available = [n for n in dir(models_module) if not n.startswith("_")]
        raise ValueError(
            f"Unknown model class '{class_name}'. Available: {available}"
        )
    return cls


def save_model(
    model: torch.nn.Module,
    target_dir: str = "models",
    model_name: str = "last_run.pth",
) -> None:
    """
    Save model state dict to disk.

    Parameters
    ----------
    model : torch.nn.Module
        Model to save.
    target_dir : str
        Directory to save into.
    model_name : str
        Filename (must end with .pth or .pt).
    """
    target_dir_path = Path(target_dir)
    target_dir_path.mkdir(parents=True, exist_ok=True)

    if not (model_name.endswith(".pth") or model_name.endswith(".pt")):
        raise ValueError("model_name should end with .pt or .pth")

    model_save_path = target_dir_path / model_name
    torch.save(obj=model.state_dict(), f=model_save_path)


def load_params(
    model: torch.nn.Module,
    target_dir: str = "models",
    model_name: str = "last_run.pth",
) -> torch.nn.Module:
    """
    Load model parameters from disk (for inference only).

    Parameters
    ----------
    model : torch.nn.Module
        Model instance to load weights into.
    target_dir : str
        Directory containing the model file.
    model_name : str
        Model filename.

    Returns
    -------
    torch.nn.Module
        The model with loaded weights.
    """
    target_dir_path = Path(target_dir)

    if not (model_name.endswith(".pth") or model_name.endswith(".pt")):
        raise ValueError("model_name should end with .pt or .pth")

    model_load_path = target_dir_path / model_name
    model.load_state_dict(
        torch.load(model_load_path, weights_only=True, map_location=torch.device("cpu"))
    )
    return model


def save_model_bundle(
    model: Any,
    target_dir: str,
    model_name: str,
    config: Optional[Any] = None,
    scaler: Optional[Any] = None,
    training_smiles: Optional[List[str]] = None,
) -> Path:
    """
    Save model weights, config, and scaler as a bundle.

    Creates a directory containing:
    - ``weights.pth``: model state dict (PyTorch models)
    - ``model.joblib``: serialised model (XGBoost models)
    - ``config.json``: model configuration (if provided)
    - ``scaler.pkl``: fitted scaler (if provided, regression only)
    - ``training_smiles.json``: training set SMILES (if provided, for AD)

    Parameters
    ----------
    model : torch.nn.Module or XGBoostModel
        Trained model.
    target_dir : str
        Parent directory for the bundle.
    model_name : str
        Name of the bundle directory.
    config : optional
        A config object with a ``to_json(path)`` method (e.g. ``GNNConfig``).
    scaler : optional
        A fitted sklearn scaler to save for inference.
    training_smiles : list of str, optional
        SMILES strings of the training set molecules. Saved for
        applicability domain assessment at inference time.

    Returns
    -------
    Path
        Path to the bundle directory.
    """
    bundle_dir = Path(target_dir) / model_name
    bundle_dir.mkdir(parents=True, exist_ok=True)

    # Save weights / model
    if getattr(model, "model_family", None) == "xgboost":
        model.save(bundle_dir / "model.joblib")
    else:
        torch.save(model.state_dict(), bundle_dir / "weights.pth")

    # Save config
    if config is not None:
        config.to_json(bundle_dir / "config.json")

    # Save scaler
    if scaler is not None:
        with open(bundle_dir / "scaler.pkl", "wb") as f:
            pickle.dump(scaler, f)

    # Save training SMILES for applicability domain assessment
    if training_smiles is not None:
        import json as _json_ts

        with open(bundle_dir / "training_smiles.json", "w") as f:
            _json_ts.dump(training_smiles, f)

    return bundle_dir


def load_model_bundle(
    bundle_dir: str,
    model_class: Optional[type] = None,
    device: str = "cpu",
) -> Dict[str, Any]:
    """
    Load a model bundle (weights, config, scaler).

    Parameters
    ----------
    bundle_dir : str
        Path to the bundle directory.
    model_class : type, optional
        Model class to instantiate. If None, only returns weights and metadata.
    device : str
        Device to map weights to.

    Returns
    -------
    dict
        Dictionary with keys:
        - ``weights_path``: Path to weights file
        - ``config``: Loaded config object (or None)
        - ``scaler``: Loaded scaler (or None)
        - ``model``: Instantiated model (if model_class provided, else None)
        - ``training_smiles``: List of training SMILES (or None)
    """
    bundle_path = Path(bundle_dir)
    result: Dict[str, Any] = {
        "weights_path": bundle_path / "weights.pth",
        "config": None,
        "scaler": None,
        "model": None,
        "training_smiles": None,
    }

    # Load config — dispatch on the config_type recorded at save time
    config_path = bundle_path / "config.json"
    if config_path.exists():
        import json as _json

        with open(config_path) as _f:
            _raw = _json.load(_f)
        config_type = _raw.get("config_type", "gnn")

        if config_type == "vae":
            from nfml.models.config import VAEConfig
            result["config"] = VAEConfig.from_json(config_path)
        elif config_type == "xgboost":
            from nfml.models.config import XGBoostConfig
            result["config"] = XGBoostConfig.from_json(config_path)
        else:
            from nfml.models.config import GNNConfig
            result["config"] = GNNConfig.from_json(config_path)

    # Load scaler
    scaler_path = bundle_path / "scaler.pkl"
    if scaler_path.exists():
        with open(scaler_path, "rb") as f:
            result["scaler"] = pickle.load(f)

    # Load training SMILES (for applicability domain assessment)
    training_smiles_path = bundle_path / "training_smiles.json"
    if training_smiles_path.exists():
        import json as _json_ts

        with open(training_smiles_path) as f:
            result["training_smiles"] = _json_ts.load(f)

    # XGBoost models are loaded directly from joblib (no model_class needed)
    from nfml.models.config import VAEConfig, XGBoostConfig
    if isinstance(result["config"], XGBoostConfig):
        model_path = bundle_path / "model.joblib"
        if model_path.exists():
            from nfml.models.xgboost import XGBoostModel
            result["model"] = XGBoostModel.load(model_path)
        return result

    # Auto-resolve model class from config when not explicitly provided.
    # VAEConfig carries no ``architecture`` field — there is only one VAE class.
    if model_class is None and result["config"] is not None:
        if isinstance(result["config"], VAEConfig):
            from nfml.models.vae import VAE
            model_class = VAE
        else:
            arch_name = getattr(result["config"], "architecture", None)
            if arch_name:
                model_class = resolve_model_class(arch_name)

    # Instantiate model if class provided (or auto-resolved)
    if model_class is not None and result["config"] is not None:
        cfg = result["config"]

        if isinstance(cfg, VAEConfig):
            model = model_class(
                x_dim=cfg.x_dim,
                h_dim1=cfg.h_dim1,
                h_dim2=cfg.h_dim2,
                z_dim=cfg.z_dim,
            )
        else:
            model = model_class(
                x_dim=cfg.x_dim,
                h_dim=cfg.h_dim,
                n_conv_blocks=cfg.n_conv_blocks,
                dropout=cfg.dropout,
                task_type=cfg.task_type,
                **cfg.extra_kwargs,
            )

        model.load_state_dict(
            torch.load(
                result["weights_path"],
                weights_only=True,
                map_location=torch.device(device),
            )
        )
        model.eval()
        result["model"] = model

    return result


def create_writer(
    experiment_name: str,
    model_name: str,
    fold: str,
    extra: Optional[str] = None,
) -> SummaryWriter:
    """
    Create a TensorBoard ``SummaryWriter`` for experiment tracking.

    Parameters
    ----------
    experiment_name : str
        Name of the experiment.
    model_name : str
        Name of the model.
    fold : str
        Fold identifier.
    extra : str, optional
        Extra subdirectory.

    Returns
    -------
    SummaryWriter
    """
    time_stamp = datetime.now().strftime("%d-%m-%Y")
    parts = ["runs", time_stamp, experiment_name, model_name, fold]
    if extra:
        parts.append(extra)
    log_dir = os.path.join(*parts)
    return SummaryWriter(log_dir=log_dir)


def save_pickle(results: Any, pickle_file: str = "data/default.pk1") -> None:
    """Save an object to a pickle file.

    Parameters
    ----------
    results : Any
        Object to serialise.
    pickle_file : str
        Output file path.
    """
    path = Path(pickle_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(pickle_file, "wb") as f:
        pickle.dump(results, f)


def load_pickle(pickle_file: str) -> Any:
    """Load an object from a pickle file.

    Parameters
    ----------
    pickle_file : str
        Path to the pickle file.

    Returns
    -------
    Any
        The deserialised object.
    """
    with open(pickle_file, "rb") as f:
        return pickle.load(f)


def remove_dummy_atoms(df: pd.DataFrame) -> pd.DataFrame:
    """Remove molecules containing dummy atoms (atomic number 0).

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with a ``SMILES`` column.

    Returns
    -------
    pd.DataFrame
        Filtered DataFrame with dummy-atom molecules removed.
    """

    def _contains_dummy(smiles: str) -> bool:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return True
        return any(atom.GetAtomicNum() == 0 for atom in mol.GetAtoms())

    return df[~df["SMILES"].apply(_contains_dummy)]


def filter_by_smarts(df: pd.DataFrame, smarts: str) -> pd.DataFrame:
    """Remove molecules matching a SMARTS pattern.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with a ``SMILES`` column.
    smarts : str
        SMARTS pattern to match against.

    Returns
    -------
    pd.DataFrame
        Filtered DataFrame with matching molecules removed.
    """

    pattern = Chem.MolFromSmarts(smarts)
    if pattern is None:
        raise ValueError(f"Invalid SMARTS pattern: {smarts!r}")

    def _has_substructure(smiles: str) -> bool:
        mol = Chem.MolFromSmiles(smiles)
        if not mol:
            return False
        return mol.HasSubstructMatch(pattern)

    return df[~df["SMILES"].apply(_has_substructure)]
