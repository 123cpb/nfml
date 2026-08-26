"""Tests for k-fold utilities: epoch budget, stopped epoch tracking, and class weights."""
import numpy as np
import pytest
import torch
import torch.nn as nn

import pandas as pd

from nfml.data.featurisation import create_graph_dataset
from nfml.data.splitting import scaffold_kfold
from nfml.models.gnn import GCNModel
from nfml.train.engine import compute_class_weight, make_weighted_bce_loss
from nfml.train.kfold import _EarlyStopping, compute_epochs_from_stopped, train_kfold

# train_kfold operates on PyG Data objects, so these tests build small graph
# datasets from real SMILES. lcdl drove the same assertions through MLPModel
# and flat fingerprint arrays; that path no longer exists.
_SMILES_POOL = [
    "CCO", "CCN", "CCC", "CCCC", "CCCCC", "CCOC", "CCSC", "CCCl",
    "c1ccccc1", "c1ccccc1C", "c1ccccc1O", "c1ccccc1N",
    "c1ccncc1", "c1ccncc1C", "C1CCCCC1", "C1CCCCC1C",
    "CC(=O)O", "CC(=O)N", "CC(C)O", "CC(C)C",
    "CCCCO", "CCCCN", "CCCCCC", "CCCCCCC",
    "CO", "CN", "CS", "CBr", "CI", "CF",
]


def _graph_dataset(smiles, targets, task_type="classification"):
    """Build a PyG dataset from SMILES and targets."""
    df = pd.DataFrame({"SMILES": list(smiles), "Y": np.asarray(targets, dtype=np.float32)})
    return create_graph_dataset(df, prop_col="Y", task_type=task_type)


def _gnn(task_type="classification"):
    """A small GCN, cheap enough to train inside a unit test."""
    return GCNModel(x_dim=79, h_dim=16, n_conv_blocks=2, task_type=task_type)


class TestComputeEpochsFromStopped:
    def test_basic_median_with_buffer(self):
        # median of [10, 20, 30] = 20, ceil(20 * 1.1) = 22
        assert compute_epochs_from_stopped([10, 20, 30]) == 22

    def test_with_max_cap(self):
        # ceil(20 * 1.1) = 22, capped at 15
        assert compute_epochs_from_stopped([10, 20, 30], max_epochs=15) == 15

    def test_single_fold(self):
        # median=50, 50*1.1=55.0 (ceil -> 55 or 56 due to float precision)
        result = compute_epochs_from_stopped([50])
        assert result in (55, 56)

    def test_custom_buffer(self):
        # median = 20, ceil(20 * 1.5) = 30
        assert compute_epochs_from_stopped([10, 20, 30], buffer=1.5) == 30

    def test_at_least_one(self):
        # Even with epoch=0, result is at least 1
        assert compute_epochs_from_stopped([0]) >= 1

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="must not be empty"):
            compute_epochs_from_stopped([])

    def test_buffer_less_than_one_raises(self):
        with pytest.raises(ValueError, match="buffer must be >= 1.0"):
            compute_epochs_from_stopped([10], buffer=0.9)

    def test_max_epochs_not_exceeded(self):
        # All folds ran to 100 epochs, ceil(100 * 1.1) = 110, capped at 100
        result = compute_epochs_from_stopped([100, 100, 100], max_epochs=100)
        assert result == 100

    def test_even_number_of_folds(self):
        # median of [10, 20] = 15, ceil(15 * 1.1) = 17
        assert compute_epochs_from_stopped([10, 20]) == 17


class TestTrainKfoldStoppedEpochs:
    def test_stopped_epochs_present_without_early_stopping(self):
        """fold_stopped_epochs is present even without early stopping."""
        model = _gnn()
        targets = np.random.randint(0, 2, 30).astype(np.float32)
        data_list = _graph_dataset(_SMILES_POOL, targets)

        results = train_kfold(
            model=model,
            task_type="classification",
            loss_fn=nn.BCELoss(),
            epochs=3,
            batch_size=8,
            n_splits=3,
            data_list=data_list,
        )

        assert "fold_stopped_epochs" in results
        assert len(results["fold_stopped_epochs"]) == 3
        # Without early stopping, all values should equal epochs
        assert all(e == 3 for e in results["fold_stopped_epochs"])

    def test_stopped_epochs_with_early_stopping(self):
        """Stopped epochs are <= epochs when early stopping is active."""
        model = _gnn()
        targets = np.random.randint(0, 2, 30).astype(np.float32)
        data_list = _graph_dataset(_SMILES_POOL, targets)

        results = train_kfold(
            model=model,
            task_type="classification",
            loss_fn=nn.BCELoss(),
            epochs=20,
            batch_size=8,
            n_splits=3,
            early_stopping_patience=2,
            data_list=data_list,
        )

        assert "fold_stopped_epochs" in results
        assert len(results["fold_stopped_epochs"]) == 3
        assert all(0 <= e <= 20 for e in results["fold_stopped_epochs"])


class TestComputeClassWeight:
    def test_balanced_equal_classes(self):
        targets = np.array([0, 0, 1, 1])
        assert compute_class_weight(targets, "balanced") == 1.0

    def test_balanced_imbalanced(self):
        targets = np.array([0, 0, 0, 1])
        assert compute_class_weight(targets, "balanced") == 3.0

    def test_balanced_heavily_imbalanced(self):
        targets = np.array([0] * 9 + [1])
        assert compute_class_weight(targets, "balanced") == 9.0

    def test_explicit_float(self):
        targets = np.array([0, 1])
        assert compute_class_weight(targets, 5.0) == 5.0

    def test_explicit_int(self):
        targets = np.array([0, 1])
        assert compute_class_weight(targets, 3) == 3.0

    def test_no_positives_returns_one(self):
        targets = np.array([0, 0, 0])
        assert compute_class_weight(targets, "balanced") == 1.0

    def test_unknown_method_raises(self):
        with pytest.raises(ValueError, match="Unknown class_weight"):
            compute_class_weight(np.array([0, 1]), "unknown")


class TestTrainKfoldScaffold:
    """Tests for scaffold-based k-fold splitting in train_kfold."""

    # Molecules with distinct scaffolds for meaningful splitting.
    # Need >= 2*n_splits scaffold groups so stratified assignment works.
    SMILES = [
        # Benzene scaffold (4 molecules)
        "c1ccccc1", "c1ccccc1C", "c1ccccc1CC", "c1ccccc1O",
        # Naphthalene scaffold (4 molecules)
        "c1ccc2ccccc2c1", "c1ccc2ccccc2c1C", "c1ccc2ccccc2c1O",
        "c1ccc2ccccc2c1N",
        # Cyclohexane scaffold (4 molecules)
        "C1CCCCC1", "C1CCCCC1C", "C1CCCCC1CC", "C1CCCCC1O",
        # Pyridine scaffold (4 molecules)
        "c1ccncc1", "c1ccncc1C", "c1ccncc1CC", "c1ccncc1O",
        # Anthracene scaffold (4 molecules)
        "c1ccc2cc3ccccc3cc2c1", "c1ccc2cc3ccccc3cc2c1C",
        "c1ccc2cc3ccccc3cc2c1O", "c1ccc2cc3ccccc3cc2c1N",
        # Piperidine scaffold (4 molecules)
        "C1CCNCC1", "C1CCNCC1C", "C1CCNCC1CC", "C1CCNCC1O",
    ]
    # 3 positive scaffolds, 3 negative scaffolds — balanced for 3 folds
    TARGETS = np.array(
        [1]*4 + [1]*4 + [0]*4 + [0]*4 + [1]*4 + [0]*4,
        dtype=np.float32,
    )

    def test_scaffold_requires_smiles(self):
        """ValueError when split_strategy='scaffold' but smiles_list is None."""
        model = _gnn()
        data_list = _graph_dataset(self.SMILES, self.TARGETS)

        with pytest.raises(ValueError, match="smiles_list is required"):
            train_kfold(
                model=model,
                task_type="classification",
                loss_fn=nn.BCELoss(),
                epochs=2,
                batch_size=8,
                n_splits=3,
                split_strategy="scaffold",
                data_list=data_list,
            )

    def test_scaffold_gnn_classification(self):
        """Scaffold k-fold completes for GNN classification."""
        model = _gnn()
        data_list = _graph_dataset(self.SMILES, self.TARGETS)

        results = train_kfold(
            model=model,
            task_type="classification",
            loss_fn=nn.BCELoss(),
            epochs=2,
            batch_size=8,
            n_splits=3,
            split_strategy="scaffold",
            data_list=data_list,
            smiles_list=self.SMILES,
        )

        assert "fold_stopped_epochs" in results
        assert len(results["fold_stopped_epochs"]) == 3
        assert "fold_final_val_loss" in results

    def test_scaffold_fold_count(self):
        """Number of folds matches n_splits even with n_repeats > 1."""
        model = _gnn()
        data_list = _graph_dataset(self.SMILES, self.TARGETS)

        results = train_kfold(
            model=model,
            task_type="classification",
            loss_fn=nn.BCELoss(),
            epochs=2,
            batch_size=8,
            n_splits=3,
            n_repeats=2,
            split_strategy="scaffold",
            data_list=data_list,
            smiles_list=self.SMILES,
        )

        # Scaffold doesn't support repeats, so should still be 3 folds
        assert len(results["fold_stopped_epochs"]) == 3


class TestStratifiedScaffoldKfold:
    """Tests for the stratified scaffold k-fold splitting."""

    # 6 scaffold groups, 3 positive-majority and 3 negative-majority,
    # so each of the 3 folds gets at least 1 positive and 1 negative group.
    SMILES = [
        # Benzene — positive
        "c1ccccc1", "c1ccccc1C", "c1ccccc1CC", "c1ccccc1O",
        # Naphthalene — positive
        "c1ccc2ccccc2c1", "c1ccc2ccccc2c1C", "c1ccc2ccccc2c1O",
        "c1ccc2ccccc2c1N",
        # Anthracene — positive
        "c1ccc2cc3ccccc3cc2c1", "c1ccc2cc3ccccc3cc2c1C",
        "c1ccc2cc3ccccc3cc2c1O", "c1ccc2cc3ccccc3cc2c1N",
        # Cyclohexane — negative
        "C1CCCCC1", "C1CCCCC1C", "C1CCCCC1CC", "C1CCCCC1O",
        # Pyridine — negative
        "c1ccncc1", "c1ccncc1C", "c1ccncc1CC", "c1ccncc1O",
        # Piperidine — negative
        "C1CCNCC1", "C1CCNCC1C", "C1CCNCC1CC", "C1CCNCC1O",
    ]
    LABELS = np.array(
        [1]*4 + [1]*4 + [1]*4 + [0]*4 + [0]*4 + [0]*4,
        dtype=np.float32,
    )

    def test_stratified_every_fold_has_both_classes(self):
        """Each fold's test set contains at least one pos and one neg sample."""
        dummy = list(range(len(self.SMILES)))
        folds = scaffold_kfold(
            dummy, self.SMILES, n_splits=3, seed=42,
            labels=self.LABELS,
        )
        for i, (_, test_idx) in enumerate(folds):
            test_labels = self.LABELS[test_idx]
            assert test_labels.sum() > 0, f"Fold {i} has no positives"
            assert (len(test_labels) - test_labels.sum()) > 0, (
                f"Fold {i} has no negatives"
            )

    def test_stratified_fold_count(self):
        """Number of folds matches n_splits."""
        dummy = list(range(len(self.SMILES)))
        folds = scaffold_kfold(
            dummy, self.SMILES, n_splits=3, seed=42,
            labels=self.LABELS,
        )
        assert len(folds) == 3

    def test_no_labels_backward_compat(self):
        """Calling without labels produces the same results as before."""
        dummy = list(range(len(self.SMILES)))
        folds_no_labels = scaffold_kfold(
            dummy, self.SMILES, n_splits=3, seed=42,
        )
        folds_none = scaffold_kfold(
            dummy, self.SMILES, n_splits=3, seed=42, labels=None,
        )
        for (tr1, te1), (tr2, te2) in zip(folds_no_labels, folds_none):
            np.testing.assert_array_equal(tr1, tr2)
            np.testing.assert_array_equal(te1, te2)

    def test_all_indices_covered(self):
        """Every sample appears in exactly one test fold."""
        dummy = list(range(len(self.SMILES)))
        folds = scaffold_kfold(
            dummy, self.SMILES, n_splits=3, seed=42,
            labels=self.LABELS,
        )
        all_test = np.concatenate([te for _, te in folds])
        assert sorted(all_test) == list(range(len(self.SMILES)))


class TestScaffoldKfoldAlias:
    """Verify that 'scaffold_kfold' works as an alias for 'scaffold'."""

    SMILES = TestTrainKfoldScaffold.SMILES
    TARGETS = TestTrainKfoldScaffold.TARGETS

    def test_scaffold_kfold_alias_in_train_kfold(self):
        """split_strategy='scaffold_kfold' runs without error."""
        model = _gnn()
        data_list = _graph_dataset(self.SMILES, self.TARGETS)

        results = train_kfold(
            model=model,
            task_type="classification",
            loss_fn=nn.BCELoss(),
            epochs=2,
            batch_size=8,
            n_splits=3,
            split_strategy="scaffold_kfold",
            data_list=data_list,
            smiles_list=self.SMILES,
        )

        assert len(results["fold_stopped_epochs"]) == 3


class TestMakeWeightedBceLoss:
    def test_returns_callable(self):
        loss_fn = make_weighted_bce_loss(2.0)
        assert callable(loss_fn)

    def test_output_is_scalar(self):
        loss_fn = make_weighted_bce_loss(2.0)
        pred = torch.tensor([0.5, 0.5])
        target = torch.tensor([1.0, 0.0])
        loss = loss_fn(pred, target)
        assert loss.dim() == 0

    def test_higher_weight_increases_loss_for_positives(self):
        pred = torch.tensor([0.3, 0.3])
        target = torch.tensor([1.0, 0.0])
        loss_w1 = make_weighted_bce_loss(1.0)(pred, target)
        loss_w5 = make_weighted_bce_loss(5.0)(pred, target)
        assert loss_w5 > loss_w1

    def test_weight_one_matches_bce(self):
        pred = torch.tensor([0.7, 0.2, 0.9])
        target = torch.tensor([1.0, 0.0, 1.0])
        weighted = make_weighted_bce_loss(1.0)(pred, target)
        standard = nn.BCELoss()(pred, target)
        assert torch.allclose(weighted, standard, atol=1e-6)


class TestTrainKfoldClassWeight:
    def test_class_weight_balanced_runs(self):
        """train_kfold with class_weight='balanced' completes without error."""
        model = _gnn()
        # Imbalanced: 25 negative, 5 positive
        targets = np.array([0] * 25 + [1] * 5, dtype=np.float32)
        data_list = _graph_dataset(_SMILES_POOL, targets)

        results = train_kfold(
            model=model,
            task_type="classification",
            loss_fn=nn.BCELoss(),
            epochs=3,
            batch_size=8,
            n_splits=3,
            data_list=data_list,
            class_weight="balanced",
        )

        assert "fold_stopped_epochs" in results
        assert len(results["fold_stopped_epochs"]) == 3

    def test_class_weight_float_runs(self):
        """train_kfold with class_weight=3.0 completes without error."""
        model = _gnn()
        targets = np.random.randint(0, 2, 30).astype(np.float32)
        data_list = _graph_dataset(_SMILES_POOL, targets)

        results = train_kfold(
            model=model,
            task_type="classification",
            loss_fn=nn.BCELoss(),
            epochs=3,
            batch_size=8,
            n_splits=3,
            data_list=data_list,
            class_weight=3.0,
        )

        assert "fold_stopped_epochs" in results

    def test_class_weight_none_is_backwards_compatible(self):
        """class_weight=None produces same keys as before."""
        model = _gnn()
        targets = np.random.randint(0, 2, 30).astype(np.float32)
        data_list = _graph_dataset(_SMILES_POOL, targets)

        results = train_kfold(
            model=model,
            task_type="classification",
            loss_fn=nn.BCELoss(),
            epochs=3,
            batch_size=8,
            n_splits=3,
            data_list=data_list,
            class_weight=None,
        )

        assert "train_loss" in results
        assert "val_loss" in results
        assert "fold_stopped_epochs" in results


class TestEarlyStoppingPrime:
    """Regression tests for the H2/M2 early-stopping fixes."""

    def test_prime_seeds_best_state_dict(self):
        """prime() populates best_state_dict when step() never fires."""
        model = nn.Linear(4, 1)
        stopper = _EarlyStopping(patience=3, mode="min")
        assert stopper.best_state_dict is None

        stopper.prime(model)
        assert stopper.best_state_dict is not None

        # Mutate model weights, then restore — should match the primed snapshot.
        primed = {k: v.clone() for k, v in stopper.best_state_dict.items()}
        with torch.no_grad():
            model.weight.add_(1.0)
        assert not torch.equal(model.weight, primed["weight"])

        stopper.restore_best(model)
        assert torch.equal(model.weight, primed["weight"])

    def test_prime_is_idempotent(self):
        """prime() does not overwrite an existing best_state_dict."""
        model = nn.Linear(4, 1)
        stopper = _EarlyStopping(patience=3, mode="min")
        stopper.step(0.5, model)  # populates best_state_dict
        snapshot_weight = stopper.best_state_dict["weight"].clone()

        with torch.no_grad():
            model.weight.add_(10.0)
        stopper.prime(model)
        assert torch.equal(stopper.best_state_dict["weight"], snapshot_weight)

    def test_no_improvement_increments_without_best_tracking(self):
        """no_improvement() increments counter but does not touch best_score."""
        model = nn.Linear(4, 1)
        stopper = _EarlyStopping(patience=3, mode="min")
        assert stopper.counter == 0
        assert stopper.best_score is None

        assert stopper.no_improvement() is False
        assert stopper.counter == 1
        assert stopper.best_score is None

        assert stopper.no_improvement() is False
        assert stopper.no_improvement() is True  # patience reached
        assert stopper.counter == 3
