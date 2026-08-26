"""
Dataset splitting strategies for molecular property prediction.

Provides random, scaffold-based, and clustering-based splits that are
appropriate for evaluating generalisation in molecular ML.
"""

import logging
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Regression target binning helpers
# ---------------------------------------------------------------------------


def _bin_regression_targets(
    targets: np.ndarray,
    n_bins: int = 3,
) -> np.ndarray:
    """Bin continuous regression targets into quantile-based discrete labels.

    Parameters
    ----------
    targets : np.ndarray
        1-D array of continuous target values.
    n_bins : int
        Desired number of quantile bins (default 5).

    Returns
    -------
    np.ndarray
        Integer bin labels (0 to effective_bins - 1), same length as
        *targets*.

    Raises
    ------
    ValueError
        If *targets* is empty.
    """
    targets = np.asarray(targets, dtype=float).ravel()
    if len(targets) == 0:
        raise ValueError("targets must not be empty")

    n_bins = max(1, min(n_bins, len(targets)))
    edges = np.quantile(targets, np.linspace(0, 1, n_bins + 1))
    edges = np.unique(edges)
    effective_bins = len(edges) - 1

    if effective_bins < n_bins:
        logger.warning(
            "Requested %d bins but only %d distinct quantile edges found; "
            "using %d bins",
            n_bins, effective_bins, effective_bins,
        )

    if effective_bins <= 1:
        return np.zeros(len(targets), dtype=int)

    bins = np.digitize(targets, edges[1:-1])
    return bins


def stratify_labels(
    targets: np.ndarray,
    task_type: str,
    n_bins: int = 5,
) -> np.ndarray:
    """Return discrete labels suitable for stratified splitting.

    For classification tasks the targets are returned as-is (already
    discrete).  For regression tasks the continuous targets are binned
    into *n_bins* quantile-based groups via
    :func:`_bin_regression_targets`.

    Parameters
    ----------
    targets : np.ndarray
        Target values (binary labels for classification, continuous for
        regression).
    task_type : str
        ``"classification"`` or ``"regression"``.
    n_bins : int
        Number of quantile bins when ``task_type="regression"``.

    Returns
    -------
    np.ndarray
        Integer labels usable by stratified splitters.
    """
    if task_type == "classification":
        return np.asarray(targets)
    return _bin_regression_targets(targets, n_bins=n_bins)


def random_split(
    data_list: Sequence,
    ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
    labels: Optional[np.ndarray] = None,
) -> Tuple[List[int], List[int], List[int]]:
    """
    Random split of a dataset into train / validation / test indices.

    Parameters
    ----------
    data_list : sequence
        Dataset to split (only length is used).
    ratios : tuple of float
        (train, val, test) ratios. Must sum to 1.0.
    seed : int
        Random seed for reproducibility.
    labels : np.ndarray, optional
        Discrete labels for each sample.  When provided, the split is
        stratified so that each subset preserves the overall class
        distribution.  For classification tasks pass the class labels
        directly; for regression tasks pass quantile-binned integers
        (see :func:`stratify_labels`).  Falls back to the unstratified
        path when any class has fewer than 2 samples.

    Returns
    -------
    tuple of list[int]
        (train_indices, val_indices, test_indices)
    """
    if abs(sum(ratios) - 1.0) >= 1e-6:
        raise ValueError(f"Ratios must sum to 1.0, got {sum(ratios)}")

    n = len(data_list)

    # --- Stratified path ---
    if labels is not None:
        labels = np.asarray(labels)
        _, counts = np.unique(labels, return_counts=True)
        if np.any(counts < 2):
            logger.warning(
                "Some classes have fewer than 2 samples; falling back "
                "to unstratified random split."
            )
            labels = None  # fall through to unstratified path below

    if labels is not None:
        indices = np.arange(n)

        # First split: separate test set
        trainval_idx, test_idx = train_test_split(
            indices,
            test_size=ratios[2],
            random_state=seed,
            stratify=labels,
        )

        # Second split: separate val from train (if val ratio > 0)
        if ratios[1] > 1e-9:
            val_ratio_adjusted = ratios[1] / (ratios[0] + ratios[1])
            train_idx, val_idx = train_test_split(
                trainval_idx,
                test_size=val_ratio_adjusted,
                random_state=seed,
                stratify=labels[trainval_idx],
            )
        else:
            train_idx = trainval_idx
            val_idx = np.array([], dtype=np.intp)

        # Log class distributions
        unique_labels = np.unique(labels)
        if len(unique_labels) <= 2:
            for name, idx_arr in [("train", train_idx), ("val", val_idx),
                                  ("test", test_idx)]:
                if len(idx_arr) > 0:
                    arr = labels[idx_arr]
                    n_pos = int(arr.sum())
                    n_neg = len(arr) - n_pos
                    logger.info(
                        "Stratified random split — %s: %d samples "
                        "(pos=%d, neg=%d, ratio=%.2f)",
                        name, len(arr), n_pos, n_neg,
                        n_pos / len(arr),
                    )
        else:
            for name, idx_arr in [("train", train_idx), ("val", val_idx),
                                  ("test", test_idx)]:
                if len(idx_arr) > 0:
                    arr = labels[idx_arr]
                    bin_counts = {
                        int(b): int((arr == b).sum())
                        for b in unique_labels
                    }
                    logger.info(
                        "Stratified random split — %s: %d samples "
                        "(bin distribution: %s)",
                        name, len(arr), bin_counts,
                    )

        return (
            train_idx.tolist(),
            val_idx.tolist(),
            test_idx.tolist(),
        )

    # --- Unstratified path (original behaviour) ---
    rng = np.random.RandomState(seed)
    indices = rng.permutation(n)

    train_end = int(n * ratios[0])
    val_end = train_end + int(n * ratios[1])

    return (
        indices[:train_end].tolist(),
        indices[train_end:val_end].tolist(),
        indices[val_end:].tolist(),
    )


def _get_scaffold(smiles: str, generic: bool = False) -> str:
    """Return the Bemis-Murcko scaffold for a SMILES string."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    if generic:
        scaffold = MurckoScaffold.MakeScaffoldGeneric(scaffold)
    return Chem.MolToSmiles(scaffold)


def _greedy_scaffold_assign(
    scaffold_groups: List[List[int]],
    n: int,
    ratios: Tuple[float, float, float],
) -> Tuple[List[int], List[int], List[int]]:
    """Greedily assign scaffold groups to train/val/test splits.

    Parameters
    ----------
    scaffold_groups : list of list[int]
        Scaffold groups sorted largest-first.
    n : int
        Total number of samples (used to compute cutoffs).
    ratios : tuple of float
        (train, val, test) ratios.

    Returns
    -------
    tuple of list[int]
        (train_indices, val_indices, test_indices)
    """
    train_cutoff = int(n * ratios[0])
    val_cutoff = train_cutoff + int(n * ratios[1])

    train_idx: List[int] = []
    val_idx: List[int] = []
    test_idx: List[int] = []

    for group in scaffold_groups:
        if len(train_idx) < train_cutoff:
            train_idx.extend(group)
        elif len(train_idx) + len(val_idx) < val_cutoff:
            val_idx.extend(group)
        else:
            test_idx.extend(group)

    return train_idx, val_idx, test_idx


def scaffold_split(
    data_list: Sequence,
    smiles_list: List[str],
    ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
    generic: bool = False,
    labels: Optional[np.ndarray] = None,
) -> Tuple[List[int], List[int], List[int]]:
    """
    Scaffold-based split using Bemis-Murcko scaffolds.

    Molecules sharing the same scaffold are kept in the same split.
    Scaffolds are assigned to splits in order of decreasing size, which
    ensures the test set contains scaffolds unseen during training.

    When ``labels`` is provided, scaffold groups are partitioned by
    majority class and each class's scaffolds are distributed
    independently so that each split has a roughly balanced class ratio.

    Parameters
    ----------
    data_list : sequence
        Dataset to split (only length is used).
    smiles_list : list of str
        SMILES strings corresponding to each element of data_list.
    ratios : tuple of float
        (train, val, test) ratios. Must sum to 1.0.
    seed : int
        Random seed for shuffling scaffolds of equal size.
    generic : bool
        If True, use generic scaffolds (all atoms → carbon, all bonds → single).
    labels : np.ndarray, optional
        Discrete labels for each sample.  For binary classification
        these are 0/1 class labels; for regression they should be
        quantile-binned integers (see :func:`stratify_labels`).  When
        provided, scaffold groups are partitioned by majority label and
        distributed separately so that each split has a roughly balanced
        label distribution.

    Returns
    -------
    tuple of list[int]
        (train_indices, val_indices, test_indices)
    """
    if abs(sum(ratios) - 1.0) >= 1e-6:
        raise ValueError(f"Ratios must sum to 1.0, got {sum(ratios)}")
    if len(data_list) != len(smiles_list):
        raise ValueError("data_list and smiles_list must have same length")

    n = len(data_list)

    # Group indices by scaffold
    scaffold_to_indices: Dict[str, List[int]] = defaultdict(list)
    for idx, smi in enumerate(smiles_list):
        scaffold = _get_scaffold(smi, generic=generic)
        scaffold_to_indices[scaffold].append(idx)

    # Sort scaffold groups by size (largest first), with random tiebreaking
    rng = np.random.RandomState(seed)
    scaffold_groups = list(scaffold_to_indices.values())
    rng.shuffle(scaffold_groups)  # shuffle first for random tiebreaking

    if labels is not None:
        labels = np.asarray(labels)
        unique_labels = np.unique(labels)

        if len(unique_labels) <= 2:
            # --- Binary path (existing behaviour, unchanged) ---
            positive_groups: List[List[int]] = []
            negative_groups: List[List[int]] = []
            for group in scaffold_groups:
                majority = round(float(np.mean(labels[group])))
                if majority == 1:
                    positive_groups.append(group)
                else:
                    negative_groups.append(group)

            train_idx: List[int] = []
            val_idx: List[int] = []
            test_idx: List[int] = []

            for class_groups in (positive_groups, negative_groups):
                class_groups.sort(key=len, reverse=True)
                n_class = sum(len(g) for g in class_groups)
                c_train, c_val, c_test = _greedy_scaffold_assign(
                    class_groups, n_class, ratios,
                )
                train_idx.extend(c_train)
                val_idx.extend(c_val)
                test_idx.extend(c_test)
        else:
            # --- Multi-class path (binned regression targets) ---
            bin_groups: Dict[int, List[List[int]]] = {
                int(b): [] for b in unique_labels
            }
            for group in scaffold_groups:
                group_labels = labels[group]
                values, counts = np.unique(
                    group_labels, return_counts=True,
                )
                majority_bin = int(values[np.argmax(counts)])
                bin_groups[majority_bin].append(group)

            train_idx = []
            val_idx = []
            test_idx = []

            for bin_label in unique_labels:
                groups_for_bin = bin_groups[int(bin_label)]
                groups_for_bin.sort(key=len, reverse=True)
                n_bin = sum(len(g) for g in groups_for_bin)
                c_train, c_val, c_test = _greedy_scaffold_assign(
                    groups_for_bin, n_bin, ratios,
                )
                train_idx.extend(c_train)
                val_idx.extend(c_val)
                test_idx.extend(c_test)
    else:
        scaffold_groups.sort(key=len, reverse=True)
        train_idx, val_idx, test_idx = _greedy_scaffold_assign(
            scaffold_groups, n, ratios,
        )

    logger.info(
        "Scaffold split: %d scaffolds → train=%d, val=%d, test=%d",
        len(scaffold_to_indices),
        len(train_idx),
        len(val_idx),
        len(test_idx),
    )

    if labels is not None:
        if len(unique_labels) <= 2:
            # Binary logging (existing format)
            for name, idx_list in [("train", train_idx), ("val", val_idx),
                                   ("test", test_idx)]:
                if idx_list:
                    arr = labels[idx_list]
                    n_pos = int(arr.sum())
                    n_neg = len(arr) - n_pos
                    logger.info(
                        "  %s: %d samples (pos=%d, neg=%d, ratio=%.2f)",
                        name, len(arr), n_pos, n_neg,
                        n_pos / len(arr) if len(arr) > 0 else 0.0,
                    )
        else:
            # Multi-class logging (binned regression)
            for name, idx_list in [("train", train_idx), ("val", val_idx),
                                   ("test", test_idx)]:
                if idx_list:
                    arr = labels[idx_list]
                    bin_counts = {
                        int(b): int((arr == b).sum())
                        for b in unique_labels
                    }
                    logger.info(
                        "  %s: %d samples (bin distribution: %s)",
                        name, len(arr), bin_counts,
                    )

    return train_idx, val_idx, test_idx


def scaffold_kfold(
    data_list: Sequence,
    smiles_list: List[str],
    n_splits: int = 5,
    seed: int = 42,
    generic: bool = False,
    labels: Optional[np.ndarray] = None,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Scaffold-based k-fold splitting for cross-validation.

    Each fold's test set contains scaffolds not present in its training set.
    When ``labels`` is provided, scaffold groups are distributed per-class
    so that each fold has a roughly balanced class ratio (stratified scaffold
    k-fold).

    Parameters
    ----------
    data_list : sequence
        Dataset to split.
    smiles_list : list of str
        SMILES strings corresponding to each element.
    n_splits : int
        Number of folds.
    seed : int
        Random seed.
    generic : bool
        If True, use generic scaffolds.
    labels : np.ndarray, optional
        Discrete labels for each sample.  For binary classification
        these are 0/1 class labels; for regression they should be
        quantile-binned integers (see :func:`stratify_labels`).  When
        provided, scaffold groups are partitioned by majority label and
        distributed separately to balance the label distribution across
        folds.

    Returns
    -------
    list of tuple[np.ndarray, np.ndarray]
        List of (train_indices, test_indices) for each fold.
    """
    n = len(data_list)

    # Group by scaffold
    scaffold_to_indices: Dict[str, List[int]] = defaultdict(list)
    for idx, smi in enumerate(smiles_list):
        scaffold = _get_scaffold(smi, generic=generic)
        scaffold_to_indices[scaffold].append(idx)

    rng = np.random.RandomState(seed)
    scaffold_groups = list(scaffold_to_indices.values())
    rng.shuffle(scaffold_groups)

    fold_indices: List[List[int]] = [[] for _ in range(n_splits)]

    if labels is not None:
        labels = np.asarray(labels)
        unique_labels = np.unique(labels)

        if len(unique_labels) <= 2:
            # --- Binary path (existing behaviour, unchanged) ---
            positive_groups: List[List[int]] = []
            negative_groups: List[List[int]] = []
            for group in scaffold_groups:
                majority = round(float(np.mean(labels[group])))
                if majority == 1:
                    positive_groups.append(group)
                else:
                    negative_groups.append(group)

            for class_groups in (positive_groups, negative_groups):
                class_groups.sort(key=len, reverse=True)
                class_fold_sizes = [0] * n_splits
                for group in class_groups:
                    min_size = min(class_fold_sizes)
                    candidates = [i for i, s in enumerate(class_fold_sizes) if s == min_size]
                    smallest = candidates[0] if len(candidates) == 1 else rng.choice(candidates)
                    fold_indices[smallest].extend(group)
                    class_fold_sizes[smallest] += len(group)
        else:
            # --- Multi-class path (binned regression targets) ---
            bin_groups: Dict[int, List[List[int]]] = {
                int(b): [] for b in unique_labels
            }
            for group in scaffold_groups:
                group_labels = labels[group]
                values, counts = np.unique(
                    group_labels, return_counts=True,
                )
                majority_bin = int(values[np.argmax(counts)])
                bin_groups[majority_bin].append(group)

            for bin_label in unique_labels:
                groups_for_bin = bin_groups[int(bin_label)]
                groups_for_bin.sort(key=len, reverse=True)
                bin_fold_sizes = [0] * n_splits
                for group in groups_for_bin:
                    min_size = min(bin_fold_sizes)
                    candidates = [i for i, s in enumerate(bin_fold_sizes) if s == min_size]
                    smallest = candidates[0] if len(candidates) == 1 else rng.choice(candidates)
                    fold_indices[smallest].extend(group)
                    bin_fold_sizes[smallest] += len(group)
    else:
        # Size-only assignment (original behaviour)
        scaffold_groups.sort(key=len, reverse=True)
        fold_sizes = [0] * n_splits
        for group in scaffold_groups:
            min_size = min(fold_sizes)
            candidates = [i for i, s in enumerate(fold_sizes) if s == min_size]
            smallest_fold = candidates[0] if len(candidates) == 1 else rng.choice(candidates)
            fold_indices[smallest_fold].extend(group)
            fold_sizes[smallest_fold] += len(group)

    # Generate (train, test) pairs
    folds = []
    for i in range(n_splits):
        test_idx = np.array(fold_indices[i], dtype=np.intp)
        train_idx = np.array(
            [idx for j in range(n_splits) if j != i for idx in fold_indices[j]],
            dtype=np.intp,
        )
        folds.append((train_idx, test_idx))

    logger.info(
        "Scaffold k-fold: %d scaffolds split into %d folds (sizes: %s)",
        len(scaffold_to_indices),
        n_splits,
        [len(f[1]) for f in folds],
    )

    if labels is not None:
        labels = np.asarray(labels)
        unique_labels = np.unique(labels)
        if len(unique_labels) <= 2:
            # Binary logging (existing format)
            for i, (_, test_idx) in enumerate(folds):
                test_labels = labels[test_idx]
                n_pos = int(test_labels.sum())
                n_neg = len(test_labels) - n_pos
                logger.info(
                    "  Fold %d test: %d samples (pos=%d, neg=%d, ratio=%.2f)",
                    i + 1, len(test_idx), n_pos, n_neg,
                    n_pos / len(test_idx) if len(test_idx) > 0 else 0.0,
                )
        else:
            # Multi-class logging (binned regression)
            for i, (_, test_idx) in enumerate(folds):
                test_labels = labels[test_idx]
                bin_counts = {
                    int(b): int((test_labels == b).sum())
                    for b in unique_labels
                }
                logger.info(
                    "  Fold %d test: %d samples (bin distribution: %s)",
                    i + 1, len(test_idx), bin_counts,
                )

    return folds


def get_split_strategy(name: str):
    """
    Factory returning a splitting function by name.

    Parameters
    ----------
    name : str
        One of ``"random"``, ``"scaffold"``, ``"scaffold_kfold"``.

    Returns
    -------
    callable
        The corresponding splitting function.

    Raises
    ------
    ValueError
        If the name is not recognised.
    """
    strategies = {
        "random": random_split,
        "scaffold": scaffold_split,
        "scaffold_kfold": scaffold_kfold,
    }

    if name not in strategies:
        raise ValueError(
            f"Unknown split strategy '{name}'. Choose from: {list(strategies.keys())}"
        )

    return strategies[name]
