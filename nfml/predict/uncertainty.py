"""
Uncertainty quantification and out-of-distribution detection.

Provides Tanimoto-based applicability domain assessment and ensemble
uncertainty utilities.
"""

import gc
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
from rdkit import DataStructs

from nfml.data.fingerprints import compute_morgan_fingerprints

logger = logging.getLogger(__name__)


def tanimoto_nearest_neighbour(
    query_fps: list,
    reference_fps: list,
    batch_size: int = 1000,
) -> np.ndarray:
    """
    Compute the maximum Tanimoto similarity of each query to any reference molecule.

    Parameters
    ----------
    query_fps : list
        Fingerprints of query molecules.
    reference_fps : list
        Fingerprints of reference (training) molecules.
    batch_size : int
        Number of query molecules to process before calling garbage
        collection. Limits peak memory from intermediate similarity lists.

    Returns
    -------
    np.ndarray
        Array of nearest-neighbour Tanimoto similarities (one per query).
    """
    nn_sims = np.zeros(len(query_fps))
    for start in range(0, len(query_fps), batch_size):
        end = min(start + batch_size, len(query_fps))
        for i in range(start, end):
            sims = DataStructs.BulkTanimotoSimilarity(query_fps[i], reference_fps)
            nn_sims[i] = max(sims) if sims else 0.0
        gc.collect()
    return nn_sims


def flag_ood_molecules(
    query_smiles: List[str],
    training_smiles: List[str],
    threshold: float = 0.3,
    radius: int = 2,
    n_bits: int = 2048,
    ref_fps: Optional[list] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Flag out-of-distribution molecules based on Tanimoto distance to
    the nearest training molecule.

    Molecules with nearest-neighbour similarity below the threshold are
    flagged as potentially OOD.

    Parameters
    ----------
    query_smiles : list of str
        SMILES of molecules to assess.
    training_smiles : list of str
        SMILES of training set molecules.
    threshold : float
        Tanimoto similarity threshold below which a molecule is flagged OOD.
    radius : int
        Morgan fingerprint radius.
    n_bits : int
        Number of fingerprint bits.
    ref_fps : list, optional
        Pre-computed Morgan fingerprints (as RDKit ``BitVect`` objects)
        for the training set. When provided, skips recomputation of
        training fingerprints — useful when multiple pipeline steps
        share the same training set.

    Returns
    -------
    tuple of (np.ndarray, np.ndarray)
        - Boolean array: True for OOD molecules
        - Float array: nearest-neighbour Tanimoto similarity for each query
    """
    if ref_fps is None:
        ref_fps, _ = compute_morgan_fingerprints(
            training_smiles, radius, n_bits, as_array=False
        )
    query_fps, valid_idx = compute_morgan_fingerprints(
        query_smiles, radius, n_bits, as_array=False
    )

    nn_sims = np.full(len(query_smiles), np.nan)
    if query_fps and ref_fps:
        valid_sims = tanimoto_nearest_neighbour(query_fps, ref_fps)
        for i, idx in enumerate(valid_idx):
            nn_sims[idx] = valid_sims[i]

    is_ood = (nn_sims < threshold) | np.isnan(nn_sims)

    logger.info(
        "OOD assessment: %d/%d molecules flagged (threshold=%.2f)",
        int(np.sum(is_ood)),
        len(query_smiles),
        threshold,
    )

    return is_ood, nn_sims


def ensemble_uncertainty(
    all_predictions: np.ndarray,
) -> np.ndarray:
    """
    Compute uncertainty from ensemble predictions as standard deviation.

    Parameters
    ----------
    all_predictions : np.ndarray
        Array of shape ``(n_models, n_samples, ...)`` with per-model predictions.

    Returns
    -------
    np.ndarray
        Standard deviation across models for each sample.
    """
    return np.std(all_predictions, axis=0)


def classification_confidence(
    all_predictions: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, np.ndarray]:
    """Compute classification confidence metrics from raw ensemble probabilities.

    Parameters
    ----------
    all_predictions : np.ndarray
        Array of shape ``(n_models, n_samples, ...)`` with raw (unrounded)
        per-model probabilities.  Values are expected to be in ``[0, 1]``;
        logits or other scales will produce incorrect vote counts.
    threshold : float
        Probability threshold above which a prediction is counted as
        positive.

    Returns
    -------
    dict
        Dictionary with keys:

        - ``"positive_votes"``: count of models predicting above
          *threshold*, shape ``(n_samples, ...)``.
        - ``"mean_prob"``: mean probability across models,
          shape ``(n_samples, ...)``.
        - ``"prob_var"``: variance of probabilities across models,
          shape ``(n_samples, ...)``.
    """
    finite = all_predictions[~np.isnan(all_predictions)]
    if len(finite) > 0 and (np.any(finite < 0.0) or np.any(finite > 1.0)):
        logger.warning(
            "classification_confidence received predictions outside [0, 1]. "
            "Ensure inputs are probabilities, not logits."
        )
    positive_votes = np.nansum(
        np.nan_to_num(all_predictions, nan=0.0) > threshold, axis=0,
    ).astype(np.float64)
    mean_prob = np.nanmean(all_predictions, axis=0)
    prob_var = np.nanvar(all_predictions, axis=0)
    return {
        "positive_votes": positive_votes,
        "mean_prob": mean_prob,
        "prob_var": prob_var,
    }
