"""
Molecular property prediction using single models and ensembles.

Core inference functions for predicting any scalar molecular property
from SMILES strings: phase classification, transition temperatures,
melting points, birefringence, dielectric anisotropy, etc.

Supports single-model and ensemble prediction for both classification
and regression tasks.
"""

import logging
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

# Internal type alias for the fingerprint cache used by predict_ensemble.
# Maps (fp_type, fp_size) -> (fp_dict, valid_mask_bool)
_FingerprintCache = Dict[Tuple[str, int], Tuple[Dict[str, "np.ndarray"], List[bool]]]

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from rdkit import Chem, RDLogger

from nfml.data import smiles_to_graph_data_list
from nfml.predict.uncertainty import classification_confidence, ensemble_uncertainty

RDLogger.DisableLog("rdApp.*")
logger = logging.getLogger(__name__)


def graph2mol(
    node_labels: np.ndarray,
    adjacency: np.ndarray,
    atom_decoder: Dict[int, int],
    bond_decoder: Dict[int, Any],
    strict: bool = True,
) -> Optional[Chem.Mol]:
    """
    Convert graph representation to RDKit molecule.

    Parameters
    ----------
    node_labels : np.ndarray
        Atom types from latent space samples.
    adjacency : np.ndarray
        Adjacency matrix representing bonds.
    atom_decoder : dict
        Maps indices to atomic numbers.
    bond_decoder : dict
        Maps indices to bond types.
    strict : bool
        If True, sanitise the molecule.

    Returns
    -------
    Chem.Mol or None
        RDKit Mol object, or None if invalid.
    """
    mol = Chem.RWMol()

    for node_label in node_labels:
        mol.AddAtom(Chem.Atom(atom_decoder[node_label]))

    for start, end in zip(*np.nonzero(adjacency)):
        if start < end:
            mol.AddBond(int(start), int(end), bond_decoder[adjacency[start, end]])

    if strict:
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            mol = None

    return mol


def sample_vae_latent_space(
    vae: nn.Module,
    n_samples: int,
    z_dim: int,
    max_size: int,
    atom_labels: List[int],
    row_dim: int,
    col_dim: int,
    atom_decoder: Dict[int, int],
    bond_decoder: Dict[int, Any],
    device: torch.device,
) -> pd.DataFrame:
    """
    Sample molecules from VAE latent space.

    Parameters
    ----------
    vae : nn.Module
        Trained VAE model.
    n_samples : int
        Number of samples to generate.
    z_dim : int
        Latent space dimension.
    max_size : int
        Maximum molecule size.
    atom_labels : list of int
        List of atom labels.
    row_dim : int
        Row dimension for reshaping.
    col_dim : int
        Column dimension for reshaping.
    atom_decoder : dict
        Maps indices to atomic numbers.
    bond_decoder : dict
        Maps indices to bond types.
    device : torch.device
        Torch device.

    Returns
    -------
    pd.DataFrame
        DataFrame with generated SMILES.
    """
    vae.to(device)
    vae.eval()

    with torch.no_grad():
        z = torch.randn(n_samples, z_dim).to(device)
        samples = vae.decoder(z)

    smiles_list = []

    for sample in samples.view(n_samples, 1, row_dim, col_dim).cpu():
        try:
            atom_num = sample[0][:, 0:1].max(dim=0).indices[0].item() + 1
            if atom_num < max_size:
                sample = sample[0][:atom_num, :]
            else:
                sample = sample[0]

            atom_mat = sample[:, 1 : len(atom_labels) + 1]
            nodes_hard_max = torch.max(atom_mat, -1)[1]

            bond_mat = sample[:, len(atom_labels) + 1 : len(atom_labels) + 1 + 5 * atom_num]
            bond_mat = bond_mat.numpy()
            bond_mats = []

            for i in range(0, bond_mat.shape[1], 5):
                B = np.zeros(shape=(atom_num, 5), dtype=np.int32)
                if i + 6 > bond_mat.shape[1]:
                    bm = bond_mat[:, i:]
                else:
                    bm = bond_mat[:, i : i + 5]

                for n in range(bm.shape[0]):
                    b = bm[n]
                    B[n, np.argmax(b, axis=-1)] = 1
                bond_mats.append(B)

            edges_hard = torch.tensor(bond_mats)
            edges_hard_max = torch.max(edges_hard, -1)[1]

            mol = graph2mol(
                nodes_hard_max.numpy(),
                edges_hard_max.numpy(),
                atom_decoder,
                bond_decoder,
                strict=True,
            )

            if mol:
                smi = Chem.MolToSmiles(mol)
                if "." not in smi:
                    smiles_list.append(smi)

        except Exception:
            continue

    return pd.DataFrame({"SMILES": smiles_list})


def predict_single_model(
    model: Any,
    smiles_list: List[str],
    device: torch.device,
    task_type: str = "classification",
    scaler: Optional[Any] = None,
    batch_size: int = 32,
    fp_type: str = "ecfp",
    fp_size: int = 2048,
    _skip_round: bool = False,
    n_jobs: int = 1,
    _fp_cache: Optional[_FingerprintCache] = None,
    conformer_cache_path: Optional[Path] = None,
) -> np.ndarray:
    """Make predictions using a single model.

    Automatically dispatches between GNN (graph input)
    (fingerprint input), and XGBoost (fingerprint input) based on
    ``model.model_family``.

    Parameters
    ----------
    model : nn.Module or XGBoostModel
        Trained model.
    smiles_list : list of str
        List of SMILES strings.
    device : torch.device
        Torch device (ignored for XGBoost).
    task_type : str
        ``"classification"`` or ``"regression"``.
    scaler : optional
        Scaler for regression inverse transform.
    batch_size : int
        Batch size for prediction (ignored for XGBoost).
    fp_type : str
        Fingerprint type for XGBoost models (ignored for GNNs).
    fp_size : int
        Fingerprint bit size for XGBoost models (ignored for GNNs).
    _skip_round : bool
        Internal flag. When True, skip rounding of classification
        predictions so that raw probabilities are preserved.
    n_jobs : int
        Number of parallel jobs for fingerprint computation.
    _fp_cache : dict, optional
        Internal fingerprint cache to avoid redundant computation
        in ensemble prediction.
    conformer_cache_path : Path, optional
        Path to a disk-backed conformer cache file. Passed through
        to ``compute_fingerprints`` for 3D fingerprint types.

    Returns
    -------
    np.ndarray
        Array of predictions.
    """
    model_family = getattr(model, "model_family", "gnn")
    if model_family == "xgboost":
        predictions = _predict_single_xgboost(
            model, smiles_list, task_type, scaler, fp_type, fp_size,
            n_jobs=n_jobs, _fp_cache=_fp_cache,
            conformer_cache_path=conformer_cache_path,
        )
    else:
        predictions = _predict_single_gnn(
            model, smiles_list, device, task_type, scaler, batch_size,
        )

    if task_type == "classification" and not _skip_round:
        predictions = np.round(predictions)

    return predictions


def _predict_single_xgboost(
    model: Any,
    smiles_list: List[str],
    task_type: str,
    scaler: Optional[Any],
    fp_type: str,
    fp_size: int,
    n_jobs: int = 1,
    _fp_cache: Optional[_FingerprintCache] = None,
    conformer_cache_path: Optional[Path] = None,
) -> np.ndarray:
    """XGBoost inference path — SMILES to fingerprint to prediction."""
    from nfml.data.fingerprints import compute_fingerprints

    n = len(smiles_list)
    output = np.full((n, 1), np.nan, dtype=np.float32)

    if not smiles_list:
        return output

    cache_key = (fp_type, fp_size)
    if _fp_cache is not None and cache_key in _fp_cache:
        fp_dict, valid_mask_bool = _fp_cache[cache_key]
    else:
        fp_dict, valid_mask_bool = compute_fingerprints(
            smiles_list, fp_type=fp_type, fp_size=fp_size,
            use_3d=fp_type.endswith("_3d"),
            conformer_cache_path=conformer_cache_path,
            return_valid_mask=True, n_jobs=n_jobs,
        )
        if _fp_cache is not None:
            _fp_cache[cache_key] = (fp_dict, valid_mask_bool)

    valid_indices = [i for i, v in enumerate(valid_mask_bool) if v]

    if not valid_indices:
        return output

    # compute_fingerprints drops a type from the dict entirely when it fails
    # for every molecule — common for 3D types on strained generated
    # structures. Return all-NaN so ensemble aggregation can skip this member
    # rather than the whole prediction dying on a KeyError.
    if fp_type not in fp_dict:
        logger.warning(
            "Fingerprint type '%s' was not produced for any molecule "
            "(computation failed); predictions for this model will be NaN.",
            fp_type,
        )
        return output

    fingerprints = fp_dict[fp_type]
    nan_rows = np.any(np.isnan(fingerprints), axis=1)
    if np.any(nan_rows):
        logger.warning(
            "%d fingerprint(s) contain NaN features; replacing with 0.0. "
            "Predictions for these molecules may be unreliable.",
            int(nan_rows.sum()),
        )
    fingerprints = np.nan_to_num(fingerprints)

    if task_type == "classification":
        preds = model.predict_proba(fingerprints)[:, 1].reshape(-1, 1)
    else:
        preds = model.predict(fingerprints).reshape(-1, 1)
        if scaler is not None:
            preds = scaler.inverse_transform(preds)

    output[valid_indices] = preds.astype(np.float32)
    return output


def _predict_single_gnn(
    model: nn.Module,
    smiles_list: List[str],
    device: torch.device,
    task_type: str,
    scaler: Optional[Any],
    batch_size: int,
) -> np.ndarray:
    """GNN inference path — SMILES to graph to prediction."""
    from torch_geometric.loader import DataLoader

    model.to(device)
    model.eval()

    graphs = smiles_to_graph_data_list(smiles_list)
    for graph in graphs:
        if graph is not None:
            graph.x = graph.x.float()

    # Track which SMILES produced valid graphs vs None
    n = len(smiles_list)
    output = np.full((n, 1), np.nan, dtype=np.float32)

    valid_indices = [i for i, g in enumerate(graphs) if g is not None]

    if not valid_indices:
        return output

    valid_graphs = [graphs[i] for i in valid_indices]

    loader = DataLoader(valid_graphs, batch_size=batch_size, shuffle=False)
    predictions = []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            pred = model(batch.x, batch.edge_index, batch.batch)

            pred = pred.cpu().numpy()
            if task_type == "regression" and scaler is not None:
                pred = scaler.inverse_transform(pred.reshape(-1, 1))

            predictions.append(pred.reshape(-1, 1))

    valid_preds = np.concatenate(predictions, axis=0)
    output[valid_indices] = valid_preds
    return output


def predict_ensemble(
    models: List[Union[nn.Module, Dict[str, Any]]],
    smiles_list: List[str],
    device: torch.device,
    task_type: str = "classification",
    scaler: Optional[Any] = None,
    aggregation: str = "mean",
    positive_value: float = 1.0,
    return_all: bool = False,
    fp_type: str = "ecfp",
    fp_size: int = 2048,
    batch_size: int = 32,
    n_jobs: int = 1,
    conformer_cache_path: Optional[Path] = None,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Make predictions using an ensemble of models.

    Parameters
    ----------
    models : list
        List of models or list of dicts with ``model`` key.
    smiles_list : list of str
        List of SMILES strings.
    device : torch.device
        Torch device.
    task_type : str
        ``"classification"`` or ``"regression"``.
    scaler : optional
        Scaler for regression tasks.
    aggregation : str
        How to aggregate predictions:

        - ``"mean"``: Mean of predictions (default). For classification,
          the mean is rounded to produce binary outputs.
        - ``"median"``: Median of predictions (regression only).
        - ``"voting"``: Count how many models predict ``positive_value``
          per molecule. Returns vote counts instead of predictions.
          Classification only.
    positive_value : float
        Value considered as a positive prediction when using
        ``aggregation="voting"``.
    return_all : bool
        If True, return all per-model predictions along with aggregated.
    fp_type : str
        Default fingerprint type for XGBoost models (ignored for
        GNNs). Overridden per model when the model carries its own
        config with ``fp_type`` (e.g. ``XGBoostModel``).
    fp_size : int
        Default fingerprint bit size for XGBoost models (ignored
        for GNNs). Overridden per model when the model carries its
        own config with ``fp_size``.
    batch_size : int
        Batch size for inference.
    n_jobs : int
        Number of parallel jobs for fingerprint computation.
    conformer_cache_path : Path, optional
        Path to a disk-backed conformer cache file for 3D fingerprints.

    Returns
    -------
    np.ndarray or tuple of np.ndarray
        Aggregated predictions (and optionally all predictions).
    """
    # Pre-compute fingerprints for all fingerprint-based models (
    # XGBoost) in a single pass.  SMILES are parsed once and conformers
    # (if needed) are generated once, regardless of how many different
    # fingerprint types the ensemble members require.
    fp_cache: _FingerprintCache = {}

    if smiles_list:
        from nfml.data.fingerprints import compute_fingerprints

        fp_keys_needed: List[Tuple[str, int]] = []
        for model_item in models:
            m = model_item["model"] if isinstance(model_item, dict) else model_item
            family = getattr(m, "model_family", "gnn")
            if family == "xgboost":
                m_fp_type = getattr(getattr(m, "config", None), "fp_type", fp_type)
                m_fp_size = getattr(getattr(m, "config", None), "fp_size", fp_size)
                fp_keys_needed.append((m_fp_type, m_fp_size))

        # One batched call per distinct bit width. Batching by type alone
        # would hand every member the widest fingerprint requested, and a
        # member trained on a narrower one then fails with a feature shape
        # mismatch. Published ensembles are uniformly 2048 bits, so this
        # stays a single call for them.
        sizes_to_types: Dict[int, List[str]] = {}
        for m_fp_type, m_fp_size in fp_keys_needed:
            types_for_size = sizes_to_types.setdefault(m_fp_size, [])
            if m_fp_type not in types_for_size:
                types_for_size.append(m_fp_type)

        for m_fp_size, types in sizes_to_types.items():
            any_3d = any(t.endswith("_3d") for t in types)
            logger.info(
                "Pre-computing %d fingerprint type(s) %s at %d bits "
                "for %d molecules...",
                len(types), types, m_fp_size, len(smiles_list),
            )
            fp_dict, valid_mask = compute_fingerprints(
                smiles_list, fp_types=types, fp_size=m_fp_size,
                use_3d=any_3d, return_valid_mask=True, n_jobs=n_jobs,
                conformer_cache_path=conformer_cache_path,
            )
            for t in types:
                if t in fp_dict:
                    fp_cache[(t, m_fp_size)] = (fp_dict, valid_mask)

    all_predictions = []

    for model_item in models:
        if isinstance(model_item, dict):
            model = model_item["model"]
            model_scaler = model_item.get("scaler", scaler)
        else:
            model = model_item
            model_scaler = scaler

        # Per-model fingerprint config (supports heterogeneous ensembles,
        # e.g. XGBoost models trained on different fingerprint types)
        model_fp_type = getattr(getattr(model, "config", None), "fp_type", fp_type)
        model_fp_size = getattr(getattr(model, "config", None), "fp_size", fp_size)

        preds = predict_single_model(
            model, smiles_list, device, task_type, model_scaler,
            fp_type=model_fp_type, fp_size=model_fp_size, batch_size=batch_size,
            _skip_round=True, n_jobs=n_jobs, _fp_cache=fp_cache,
            conformer_cache_path=conformer_cache_path,
        )
        all_predictions.append(preds)

    all_predictions = np.array(all_predictions)

    if aggregation == "voting":
        if task_type != "classification":
            raise ValueError("Voting aggregation is only valid for classification tasks.")
        if np.any(np.isnan(all_predictions)):
            logger.warning(
                "NaN values detected in ensemble predictions; "
                "affected votes will be counted as non-positive."
            )
        rounded = np.round(np.nan_to_num(all_predictions, nan=0.0))
        votes = np.sum(rounded == positive_value, axis=0)
        if return_all:
            return votes, all_predictions
        return votes
    elif aggregation == "mean":
        if np.any(np.isnan(all_predictions)):
            logger.warning(
                "NaN values detected in ensemble predictions; "
                "ignoring NaN values in mean/median aggregation."
            )
        if task_type == "classification":
            aggregated = np.round(np.nanmean(all_predictions, axis=0))
        else:
            aggregated = np.nanmean(all_predictions, axis=0)
    elif aggregation == "median":
        if np.any(np.isnan(all_predictions)):
            logger.warning(
                "NaN values detected in ensemble predictions; "
                "ignoring NaN values in mean/median aggregation."
            )
        aggregated = np.nanmedian(all_predictions, axis=0)
    else:
        raise ValueError(
            f"Unknown aggregation method: '{aggregation}'. "
            f"Choose from 'mean', 'median', or 'voting'."
        )

    if return_all:
        return aggregated, all_predictions
    return aggregated


def predict_molecular_properties(
    models: Union[nn.Module, List[nn.Module], List[Dict]],
    df: pd.DataFrame,
    property_name: str,
    task_type: str = "classification",
    device: torch.device = torch.device("cpu"),
    scaler: Optional[Any] = None,
    filter_value: Optional[float] = None,
    ensemble_aggregation: str = "mean",
    positive_value: float = 1.0,
    return_uncertainty: bool = False,
    return_confidence: bool = False,
    save_path: Optional[str] = None,
    fp_type: str = "ecfp",
    fp_size: int = 2048,
    n_jobs: int = 1,
    conformer_cache_path: Optional[Path] = None,
    smiles_column: str = "SMILES",
) -> pd.DataFrame:
    """General function for molecular property prediction.

    Works with any scalar property: phase classification, transition
    temperatures, melting points, birefringence, dielectric anisotropy, etc.
    Supports GNN and XGBoost models (dispatched automatically).

    Parameters
    ----------
    models : nn.Module or list
        Single model, list of models, or list of model dicts.
    df : pd.DataFrame
        DataFrame with ``SMILES`` column.
    property_name : str
        Name for the predicted property column.
    task_type : str
        ``"classification"`` or ``"regression"``.
    device : torch.device
        Torch device.
    scaler : optional
        Scaler for regression tasks.
    filter_value : float, optional
        Filter predictions to this value (classification only).
    ensemble_aggregation : str
        Method for ensemble aggregation (``"mean"``, ``"median"``,
        ``"voting"``).
    positive_value : float
        Value considered positive for voting aggregation.
    return_uncertainty : bool
        If True, add ``{property_name}_std`` column for ensembles.
    return_confidence : bool
        If True and ``task_type`` is ``"classification"`` and an ensemble
        is used, add columns ``{property_name}_positive_votes``,
        ``{property_name}_mean_prob``, and ``{property_name}_prob_var``.
    save_path : str, optional
        If provided, save the result DataFrame to this path.
    fp_type : str
        Fingerprint type for XGBoost models (ignored for GNNs).
    fp_size : int
        Fingerprint bit size for XGBoost models (ignored for GNNs).
    n_jobs : int
        Number of parallel jobs for fingerprint computation.
    conformer_cache_path : Path, optional
        Path to a disk-backed conformer cache file for 3D fingerprints.
    smiles_column : str
        Name of the SMILES column in *df*, carried through to the output
        frame. Callers that rename the column (``PredictionPipeline``)
        must pass it here too.

    Returns
    -------
    pd.DataFrame
        DataFrame with predictions.
    """
    if smiles_column not in df.columns:
        raise ValueError(
            f"DataFrame missing '{smiles_column}' column. "
            f"Available columns: {list(df.columns)}"
        )
    smiles_list = df[smiles_column].tolist()

    confidence = None
    if isinstance(models, (list, tuple)):
        need_all = return_uncertainty or (
            return_confidence and task_type == "classification"
        )
        if need_all:
            predictions, all_preds = predict_ensemble(
                models, smiles_list, device, task_type, scaler,
                ensemble_aggregation, positive_value, return_all=True,
                fp_type=fp_type, fp_size=fp_size, n_jobs=n_jobs,
                conformer_cache_path=conformer_cache_path,
            )
            if return_uncertainty:
                uncertainty = ensemble_uncertainty(all_preds)
            if return_confidence and task_type == "classification":
                confidence = classification_confidence(all_preds)
        else:
            predictions = predict_ensemble(
                models, smiles_list, device, task_type, scaler,
                ensemble_aggregation, positive_value,
                fp_type=fp_type, fp_size=fp_size, n_jobs=n_jobs,
                conformer_cache_path=conformer_cache_path,
            )
    else:
        predictions = predict_single_model(
            models, smiles_list, device, task_type, scaler,
            fp_type=fp_type, fp_size=fp_size, n_jobs=n_jobs,
            conformer_cache_path=conformer_cache_path,
        )

    result_df = pd.DataFrame({
        smiles_column: smiles_list,
        property_name: predictions.flatten(),
    })

    if return_uncertainty and isinstance(models, (list, tuple)):
        result_df[f"{property_name}_std"] = uncertainty.flatten()

    if confidence is not None:
        result_df[f"{property_name}_positive_votes"] = confidence["positive_votes"].flatten()
        result_df[f"{property_name}_mean_prob"] = confidence["mean_prob"].flatten()
        result_df[f"{property_name}_prob_var"] = confidence["prob_var"].flatten()

    if filter_value is not None and task_type == "classification":
        result_df = result_df[result_df[property_name] == filter_value]

    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".xlsx":
            result_df.to_excel(save_path, index=False)
        elif path.suffix == ".csv":
            result_df.to_csv(save_path, index=False)
        else:
            result_df.to_pickle(save_path)

    return result_df


def filter_predictions(df: pd.DataFrame, filters: Dict[str, Any]) -> pd.DataFrame:
    """
    Apply filters to prediction DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with predictions.
    filters : dict
        Column names mapped to filter criteria (exact value or [min, max] range).

    Returns
    -------
    pd.DataFrame
        Filtered DataFrame.
    """
    result = df.copy()
    for column, criterion in filters.items():
        if column not in result.columns:
            continue
        if isinstance(criterion, (list, tuple)) and len(criterion) == 2:
            result = result[
                (result[column] >= criterion[0]) & (result[column] <= criterion[1])
            ]
        else:
            result = result[result[column] == criterion]
    return result


def combine_predictions(
    dfs: List[pd.DataFrame],
    on: str = "SMILES",
    how: str = "inner",
) -> pd.DataFrame:
    """
    Combine multiple prediction DataFrames.

    Parameters
    ----------
    dfs : list of pd.DataFrame
        DataFrames to combine.
    on : str
        Column to join on.
    how : str
        Join method.

    Returns
    -------
    pd.DataFrame
        Combined DataFrame.
    """
    if not dfs:
        return pd.DataFrame()
    result = dfs[0]
    for df in dfs[1:]:
        result = pd.merge(result, df, on=on, how=how)
    return result
