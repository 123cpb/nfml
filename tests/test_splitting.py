"""Tests for dataset splitting strategies, including stratified regression."""

import numpy as np
import pytest

from nfml.data.splitting import (
    _bin_regression_targets,
    random_split,
    scaffold_kfold,
    scaffold_split,
    stratify_labels,
)


# ---------------------------------------------------------------------------
# _bin_regression_targets
# ---------------------------------------------------------------------------


class TestBinRegressionTargets:
    def test_uniform_targets_equal_bins(self):
        targets = np.arange(100, dtype=float)
        bins = _bin_regression_targets(targets, n_bins=5)
        assert bins.shape == (100,)
        # Each bin should have roughly 20 samples
        unique, counts = np.unique(bins, return_counts=True)
        assert len(unique) == 5
        assert all(c >= 15 for c in counts)

    def test_all_identical_values(self):
        targets = np.ones(50)
        bins = _bin_regression_targets(targets, n_bins=5)
        # Should collapse to a single bin
        assert len(np.unique(bins)) == 1

    def test_two_distinct_values(self):
        targets = np.array([1.0] * 30 + [2.0] * 30)
        bins = _bin_regression_targets(targets, n_bins=5)
        # Should produce at most 2 effective bins
        assert len(np.unique(bins)) <= 2

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="must not be empty"):
            _bin_regression_targets(np.array([]))

    def test_n_bins_one(self):
        targets = np.arange(20, dtype=float)
        bins = _bin_regression_targets(targets, n_bins=1)
        assert np.all(bins == 0)

    def test_n_bins_clamped_to_dataset_size(self):
        targets = np.array([1.0, 2.0, 3.0])
        bins = _bin_regression_targets(targets, n_bins=100)
        # Should not error; effective bins <= 3
        assert len(bins) == 3


# ---------------------------------------------------------------------------
# stratify_labels
# ---------------------------------------------------------------------------


class TestStratifyLabels:
    def test_classification_returns_input(self):
        targets = np.array([0, 1, 1, 0, 1])
        result = stratify_labels(targets, "classification")
        np.testing.assert_array_equal(result, targets)

    def test_regression_returns_integer_bins(self):
        targets = np.linspace(300, 500, 100)
        result = stratify_labels(targets, "regression", n_bins=5)
        assert result.dtype in (np.int32, np.int64, int)
        assert len(np.unique(result)) == 5


# ---------------------------------------------------------------------------
# scaffold_split with binned regression targets
# ---------------------------------------------------------------------------


# Helper: diverse SMILES across many scaffolds for realistic splitting tests.
# Each pair shares a scaffold (substituent variant).  We need enough
# distinct scaffolds so that the greedy assignment can distribute groups
# across train / val / test splits.
_DIVERSE_SMILES = [
    # benzene scaffold  (2 mols)
    "c1ccccc1", "Cc1ccccc1",
    # pyridine scaffold (2 mols)
    "c1ccncc1", "Cc1ccncc1",
    # naphthalene scaffold (2 mols)
    "c1ccc2ccccc2c1", "Cc1ccc2ccccc2c1",
    # cyclohexane scaffold (2 mols)
    "C1CCCCC1", "CC1CCCCC1",
    # indole scaffold (2 mols)
    "c1ccc2[nH]ccc2c1", "Cc1ccc2[nH]ccc2c1",
    # furan scaffold (2 mols)
    "c1ccoc1", "Cc1ccoc1",
    # thiophene scaffold (2 mols)
    "c1ccsc1", "Cc1ccsc1",
    # quinoline scaffold (2 mols)
    "c1ccc2ncccc2c1", "Cc1ccc2ncccc2c1",
    # biphenyl scaffold (2 mols)
    "c1ccc(-c2ccccc2)cc1", "Cc1ccc(-c2ccccc2)cc1",
]
# 9 scaffolds x 2 mols = 18 molecules total


class TestScaffoldSplitRegression:
    def test_binary_classification_unchanged(self):
        """Binary classification path should produce identical results."""
        smiles = _DIVERSE_SMILES
        n = len(smiles)
        labels = np.array([0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0])
        dummy = list(range(n))

        train, val, test = scaffold_split(
            dummy, smiles, ratios=(0.7, 0.1, 0.2), seed=42,
            labels=labels,
        )

        assert len(train) + len(val) + len(test) == n
        assert sorted(train + val + test) == list(range(n))

    def test_regression_bins_distribute_targets(self):
        """With binned regression targets, each split should have coverage."""
        smiles = _DIVERSE_SMILES
        n = len(smiles)
        # Spread targets across a wide range
        targets = np.linspace(300, 550, n)
        bins = stratify_labels(targets, "regression", n_bins=3)
        dummy = list(range(n))

        train, val, test = scaffold_split(
            dummy, smiles, ratios=(0.7, 0.1, 0.2), seed=42,
            labels=bins,
        )

        assert len(train) + len(val) + len(test) == n
        # With 9 scaffolds and 3 bins, test set should be non-empty
        assert len(test) > 0

    def test_no_labels_still_works(self):
        """Without labels, scaffold_split should work as before."""
        smiles = _DIVERSE_SMILES
        dummy = list(range(len(smiles)))

        train, val, test = scaffold_split(
            dummy, smiles, ratios=(0.7, 0.1, 0.2), seed=42,
        )
        assert len(train) + len(val) + len(test) == len(smiles)


# ---------------------------------------------------------------------------
# scaffold_kfold with binned regression targets
# ---------------------------------------------------------------------------


class TestScaffoldKfoldRegression:
    def test_binary_classification_unchanged(self):
        """Binary labels produce the same fold structure."""
        smiles = _DIVERSE_SMILES
        n = len(smiles)
        labels = np.array([0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0])
        dummy = list(range(n))

        folds = scaffold_kfold(
            dummy, smiles, n_splits=3, seed=42, labels=labels,
        )

        assert len(folds) == 3
        all_test = np.concatenate([f[1] for f in folds])
        assert sorted(all_test) == list(range(n))

    def test_regression_bins_distribute_across_folds(self):
        """Binned regression targets should spread target range across folds."""
        smiles = _DIVERSE_SMILES
        n = len(smiles)
        targets = np.linspace(300, 550, n)
        bins = stratify_labels(targets, "regression", n_bins=3)
        dummy = list(range(n))

        folds = scaffold_kfold(
            dummy, smiles, n_splits=3, seed=42, labels=bins,
        )

        assert len(folds) == 3
        all_test = np.concatenate([f[1] for f in folds])
        assert sorted(all_test) == list(range(n))

        # Each fold's test set should have targets from more than one bin
        for i, (train_idx, test_idx) in enumerate(folds):
            test_bins = bins[test_idx]
            assert len(np.unique(test_bins)) >= 2, (
                f"Fold {i} test set has targets in only "
                f"{len(np.unique(test_bins))} bin(s); expected >= 2"
            )

    def test_no_labels_still_works(self):
        """Without labels, scaffold_kfold should work as before."""
        smiles = _DIVERSE_SMILES
        dummy = list(range(len(smiles)))

        folds = scaffold_kfold(dummy, smiles, n_splits=3, seed=42)
        assert len(folds) == 3


# ---------------------------------------------------------------------------
# random_split with stratification
# ---------------------------------------------------------------------------


class TestRandomSplitStratified:
    def test_no_labels_backward_compatible(self):
        """Without labels, random_split produces identical results."""
        data = list(range(100))
        train1, val1, test1 = random_split(data, ratios=(0.8, 0.1, 0.1), seed=42)
        train2, val2, test2 = random_split(
            data, ratios=(0.8, 0.1, 0.1), seed=42, labels=None,
        )
        assert train1 == train2
        assert val1 == val2
        assert test1 == test2

    def test_stratified_preserves_class_distribution(self):
        """Stratified split preserves class ratio in all subsets."""
        n = 200
        # 80% class 0, 20% class 1 — imbalanced
        labels = np.array([0] * 160 + [1] * 40)
        data = list(range(n))
        overall_ratio = 40 / 200  # 0.20

        train, val, test = random_split(
            data, ratios=(0.7, 0.15, 0.15), seed=42, labels=labels,
        )

        for name, idx_list in [("train", train), ("val", val), ("test", test)]:
            subset_labels = labels[idx_list]
            subset_ratio = subset_labels.sum() / len(subset_labels)
            assert abs(subset_ratio - overall_ratio) < 0.05, (
                f"{name} class ratio {subset_ratio:.3f} deviates from "
                f"overall {overall_ratio:.3f} by more than 0.05"
            )

    def test_all_indices_covered_no_duplicates(self):
        """Train + val + test covers all indices exactly once."""
        n = 100
        labels = np.array([0] * 70 + [1] * 30)
        data = list(range(n))

        train, val, test = random_split(
            data, ratios=(0.7, 0.15, 0.15), seed=42, labels=labels,
        )

        all_idx = sorted(train + val + test)
        assert all_idx == list(range(n))
        assert len(set(train + val + test)) == n

    def test_val_ratio_zero(self):
        """When val ratio is 0, val set should be empty."""
        n = 100
        labels = np.array([0] * 70 + [1] * 30)
        data = list(range(n))

        train, val, test = random_split(
            data, ratios=(0.9, 0.0, 0.1), seed=42, labels=labels,
        )

        assert len(val) == 0
        assert sorted(train + test) == list(range(n))

    def test_three_way_split(self):
        """Three-way stratified split produces non-empty subsets."""
        n = 150
        labels = np.array([0] * 100 + [1] * 50)
        data = list(range(n))

        train, val, test = random_split(
            data, ratios=(0.7, 0.15, 0.15), seed=42, labels=labels,
        )

        assert len(train) > 0
        assert len(val) > 0
        assert len(test) > 0

    def test_rare_class_fallback(self):
        """When a class has < 2 samples, falls back to unstratified split."""
        n = 50
        # Class 1 has only 1 sample — stratification impossible
        labels = np.array([0] * 49 + [1] * 1)
        data = list(range(n))

        # Should not raise; falls back gracefully
        train, val, test = random_split(
            data, ratios=(0.8, 0.1, 0.1), seed=42, labels=labels,
        )

        assert len(train) + len(val) + len(test) == n

    def test_regression_labels_binned(self):
        """Binned regression targets preserve bin distribution."""
        n = 200
        targets = np.linspace(300, 550, n)
        labels = stratify_labels(targets, "regression", n_bins=3)
        data = list(range(n))

        train, val, test = random_split(
            data, ratios=(0.7, 0.15, 0.15), seed=42, labels=labels,
        )

        # Each split should contain samples from all bins
        for name, idx_list in [("train", train), ("val", val), ("test", test)]:
            subset_bins = labels[idx_list]
            assert len(np.unique(subset_bins)) == 3, (
                f"{name} missing bins: {np.unique(subset_bins)}"
            )
