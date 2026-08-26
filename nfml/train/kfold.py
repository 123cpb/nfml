"""Unified k-fold cross-validation training for GNN and VAE models.

Critically, regression target scaling is done **inside** the fold loop
to prevent data leakage.

Supports GNN models (operating on PyG graph data) and VAE models
(operating on flattened molecular tensor representations).
"""
import copy
import logging
from math import ceil
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import (
    KFold,
    RepeatedKFold,
    RepeatedStratifiedKFold,
    StratifiedKFold,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader as TorchDataLoader
from torch.utils.tensorboard import SummaryWriter
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from nfml.data.splitting import scaffold_kfold
from nfml.train.engine import (
    classifier_val_step,
    classifier_train_step,
    compute_class_weight,
    make_weighted_bce_loss,
    predictor_val_step,
    predictor_train_step,
    vae_loss,
    vae_train_step,
    vae_val_step,
)

logger = logging.getLogger(__name__)

# Metrics where higher is better (used to auto-detect early stopping mode)
_MAX_METRICS = {
    "accuracy", "balanced_accuracy", "precision", "recall",
    "f1", "auroc", "auprc", "r2",
}

# Valid early-stopping metric names per task type
_CLASSIFICATION_METRICS = {
    "val_loss", "val_accuracy", "val_balanced_accuracy", "val_precision",
    "val_recall", "val_f1", "val_auroc", "val_auprc",
}
_REGRESSION_METRICS = {"val_loss", "val_mae", "val_rmse", "val_r2"}

# Mapping from string names to sklearn splitter classes
SPLIT_STRATEGIES = {
    "kfold": KFold,
    "repeated_kfold": RepeatedKFold,
    "stratified": StratifiedKFold,
    "repeated_stratified": RepeatedStratifiedKFold,
}


class _EarlyStopping:
    """Track validation metric and signal when to stop.

    Parameters
    ----------
    patience : int
        Number of epochs with no improvement before stopping.
    mode : str
        ``"min"`` for loss-like metrics, ``"max"`` for accuracy-like.
    """

    def __init__(self, patience: int, mode: str = "min") -> None:
        self.patience = patience
        self.mode = mode
        self.best_score: Optional[float] = None
        self.counter: int = 0
        self.best_state_dict: Optional[dict] = None

    def step(self, score: float, model: nn.Module) -> bool:
        """Check if training should stop.

        Returns ``True`` if patience is exhausted. Saves a copy of
        the model ``state_dict`` when the score improves.
        """
        is_better = (
            self.best_score is None
            or (self.mode == "min" and score < self.best_score)
            or (self.mode == "max" and score > self.best_score)
        )

        if is_better:
            self.best_score = score
            self.counter = 0
            self.best_state_dict = copy.deepcopy(model.state_dict())
        else:
            self.counter += 1

        return self.counter >= self.patience

    def prime(self, model: nn.Module) -> None:
        """Seed ``best_state_dict`` with the pre-training weights.

        Ensures ``restore_best`` always has something to load even when
        ``step`` is never called (e.g. when the ES metric is unavailable
        every epoch and the loop is terminated via ``no_improvement``).
        """
        if self.best_state_dict is None:
            self.best_state_dict = copy.deepcopy(model.state_dict())

    def no_improvement(self) -> bool:
        """Record a non-improving epoch without touching best-tracking.

        Use this when the ES metric is unavailable for an epoch and the
        caller wants the absence counted against patience. Returns
        ``True`` if patience is now exhausted.
        """
        self.counter += 1
        return self.counter >= self.patience

    def restore_best(self, model: nn.Module) -> None:
        """Load the best model state dict back into the model."""
        if self.best_state_dict is not None:
            model.load_state_dict(self.best_state_dict)


def compute_epochs_from_stopped(
    stopped_epochs: List[int],
    buffer: float = 1.1,
    max_epochs: Optional[int] = None,
) -> int:
    """Compute a final-training epoch count from per-fold stopped epochs.

    Takes the median of the stopped-epoch list, applies a multiplicative
    buffer to allow the full dataset to train slightly longer than the
    average fold, and optionally clamps to a maximum.

    Parameters
    ----------
    stopped_epochs : list of int
        The epoch index at which each fold stopped (0-based).  If early
        stopping never fired in a fold, pass the ``epochs`` budget for
        that fold.
    buffer : float
        Multiplier applied to the median.  Defaults to ``1.1`` (+10 %).
    max_epochs : int, optional
        Upper bound on the returned value.  ``None`` means no cap.

    Returns
    -------
    int
        Recommended epoch count, at least 1.

    Raises
    ------
    ValueError
        If ``stopped_epochs`` is empty or ``buffer < 1.0``.
    """
    if not stopped_epochs:
        raise ValueError("stopped_epochs must not be empty")
    if buffer < 1.0:
        raise ValueError(f"buffer must be >= 1.0, got {buffer}")

    median_epoch = float(np.median(stopped_epochs))
    recommended = max(int(ceil(median_epoch * buffer)), 1)
    if max_epochs is not None:
        recommended = min(recommended, max_epochs)
    return recommended


def _scale_regression_targets(
    data_list: list,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
) -> StandardScaler:
    """Fit a scaler on train-fold targets and transform both folds.

    Attaches ``norm_prop`` tensors to each graph in-place.

    Parameters
    ----------
    data_list : list of Data
        Graph objects with a ``.prop`` attribute (unscaled float).
    train_idx : array-like
        Indices of training samples.
    val_idx : array-like
        Indices of validation samples.

    Returns
    -------
    StandardScaler
        The scaler fitted on the training fold only.
    """
    all_idx = np.concatenate([train_idx, val_idx])
    props = np.array(
        [float(data_list[i].prop) for i in all_idx], dtype=np.float64
    ).reshape(-1, 1)
    train_props = props[: len(train_idx)]
    scaler = StandardScaler().fit(train_props)
    scaled_all = scaler.transform(props).astype(np.float32)

    for local_i, idx in enumerate(all_idx):
        data_list[idx].norm_prop = torch.from_numpy(
            scaled_all[local_i : local_i + 1]
        ).reshape(-1, 1)

    return scaler


def train_kfold(
    model: nn.Module,
    data_list: Optional[list] = None,
    task_type: str = "classification",
    loss_fn: nn.Module = None,
    lr: float = 0.001,
    epochs: int = 100,
    batch_size: int = 32,
    n_splits: int = 5,
    n_repeats: int = 1,
    split_strategy: str = "kfold",
    device: torch.device = torch.device("cpu"),
    writer: Optional[SummaryWriter] = None,
    logging_interval: Optional[int] = None,
    early_stopping_patience: Optional[int] = None,
    early_stopping_metric: Optional[str] = None,
    class_weight: Optional[Union[str, float]] = None,
    smiles_list: Optional[List[str]] = None,
    seed: int = 42,
    n_bins: int = 3,
) -> Dict[str, List[float]]:
    """K-fold CV training for GNN models.

    Pass ``data_list`` (list of PyG ``Data`` objects).

    For regression tasks (``task_type="regression"``), the target scaler
    is fitted on the training fold **only** inside each fold iteration,
    preventing data leakage.

    Parameters
    ----------
    model : nn.Module
        Model to train. Must support ``reset_parameters()`` on submodules.
    data_list : list of Data
        Graph data with ``.prop`` attribute. For regression, ``.prop``
        must be an **unscaled** float.
    task_type : str
        ``"classification"`` or ``"regression"``.
    loss_fn : nn.Module
        Loss function (e.g. ``BCELoss`` or ``MSELoss``).
    lr : float
        Learning rate.
    epochs : int
        Training epochs per fold.
    batch_size : int
        Batch size for DataLoader.
    n_splits : int
        Number of folds.
    n_repeats : int
        Number of repeats (only used for repeated strategies).
    split_strategy : str
        One of ``"kfold"``, ``"repeated_kfold"``, ``"stratified"``,
        ``"repeated_stratified"``, ``"scaffold"``.  Scaffold splitting
        requires ``smiles_list`` and keeps molecules with the same
        Bemis-Murcko scaffold in the same fold.
    device : torch.device
        Device to train on.
    writer : SummaryWriter, optional
        TensorBoard writer.
    logging_interval : int, optional
        Print metrics every N epochs. Defaults to ``epochs // 10``.
    early_stopping_patience : int, optional
        Number of epochs with no improvement in validation loss before
        stopping. ``None`` disables early stopping (default).
    early_stopping_metric : str, optional
        Validation metric to monitor for early stopping. Defaults to
        ``"val_loss"``. For classification, valid options include
        ``"val_accuracy"``, ``"val_balanced_accuracy"``, ``"val_auroc"``,
        etc. For regression: ``"val_rmse"``, ``"val_mae"``, ``"val_r2"``.
        The mode (min/max) is inferred automatically from the metric.
    class_weight : str, float, or None
        Strategy for handling class imbalance (classification only).
        ``None`` uses the provided ``loss_fn`` as-is.  ``"balanced"``
        auto-computes a per-fold positive-class weight.  A ``float``
        value is used directly as the positive-class weight.  The weight
        is recomputed per fold from the training split only.
    smiles_list : list of str, optional
        SMILES strings corresponding to each sample. Required when
        ``split_strategy="scaffold"``.
    seed : int
        Random seed for scaffold splitting reproducibility.

    Returns
    -------
    dict
        Results dictionary with metric lists across all folds/epochs.
        Keys include ``"train_loss"``, ``"val_loss"``, and task-specific
        metrics prefixed with ``"train_"`` or ``"val_"``. Per-fold
        summary metrics are stored under ``"fold_final_val_*"`` keys.
        ``"fold_stopped_epochs"`` is a list of the epoch at which each
        fold stopped (equals ``epochs`` when early stopping did not fire).

    Raises
    ------
    ValueError
        If ``data_list`` is not provided.
    """
    if data_list is None:
        raise ValueError("data_list must be provided.")

    if logging_interval is None:
        logging_interval = max(1, epochs // 10)

    # Select splitter and build split iterator
    if split_strategy in ("scaffold", "scaffold_kfold"):
        if smiles_list is None:
            raise ValueError(
                "smiles_list is required for scaffold splitting"
            )
        if n_repeats > 1:
            logger.warning(
                "Scaffold splitting does not support n_repeats > 1; "
                "proceeding with single-pass scaffold k-fold."
            )
        from nfml.data.splitting import stratify_labels
        raw_targets = np.array(
            [float(d.prop) for d in data_list]
        )
        fold_labels = stratify_labels(
            raw_targets, task_type, n_bins=n_bins,
        )
        folds = scaffold_kfold(
            data_list, smiles_list, n_splits=n_splits, seed=seed,
            labels=fold_labels,
        )
        split_iter = iter(folds)
    else:
        splitter_cls = SPLIT_STRATEGIES.get(split_strategy)
        if splitter_cls is None:
            raise ValueError(
                f"Unknown split_strategy '{split_strategy}'. "
                f"Choose from: {list(SPLIT_STRATEGIES.keys()) + ['scaffold']}"
            )

        splitter_kwargs = {"n_splits": n_splits}
        if "repeated" in split_strategy:
            splitter_kwargs["n_repeats"] = n_repeats
        else:
            splitter_kwargs["shuffle"] = True
        splitter = splitter_cls(**splitter_kwargs)

        # Build split iterator
        if "stratified" in split_strategy:
            if task_type != "classification":
                raise ValueError(
                    "Stratified splitting requires task_type='classification'"
                )
            target_labels = [data.prop.item() for data in data_list]
            split_iter = splitter.split(data_list, target_labels)
        else:
            split_iter = splitter.split(data_list)

    # Validate early stopping metric
    es_metric = early_stopping_metric or "val_loss"
    if early_stopping_patience is not None:
        valid_metrics = (
            _CLASSIFICATION_METRICS if task_type == "classification"
            else _REGRESSION_METRICS
        )
        if es_metric not in valid_metrics:
            raise ValueError(
                f"Invalid early_stopping_metric '{es_metric}' for "
                f"task_type='{task_type}'. Choose from: "
                f"{sorted(valid_metrics)}"
            )

    results: Dict[str, List[float]] = {}
    total_folds = n_splits * (n_repeats if "repeated" in split_strategy else 1)
    global_step = 0

    for fold, (train_idx, val_idx) in enumerate(split_iter):
        logger.info("Starting fold %d / %d ...", fold + 1, total_folds)

        # Reset model weights for each fold
        model.apply(
            lambda m: m.reset_parameters()
            if hasattr(m, "reset_parameters")
            else None
        )

        # --- Per-fold data preparation ---
        fold_scaler = None

        if task_type == "regression":
            fold_scaler = _scale_regression_targets(
                data_list, train_idx, val_idx
            )

        train_dataset = [data_list[i] for i in train_idx]
        val_dataset = [data_list[i] for i in val_idx]
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True,
            drop_last=len(train_dataset) > batch_size,
        )
        val_loader = DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False
        )

        # Per-fold class weighting for imbalanced classification
        if class_weight is not None and task_type == "classification":
            fold_targets = np.array(
                [float(data_list[i].prop) for i in train_idx]
            )
            pw = compute_class_weight(fold_targets, class_weight)
            fold_loss_fn = make_weighted_bce_loss(pw)
            logger.info(
                "Fold %d: pos_weight=%.3f (class_weight=%s)",
                fold + 1, pw, class_weight,
            )
        else:
            fold_loss_fn = loss_fn

        # Fresh optimiser per fold
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        # Early stopping
        stopper = None
        if early_stopping_patience is not None:
            es_mode = (
                "max" if es_metric.removeprefix("val_") in _MAX_METRICS
                else "min"
            )
            stopper = _EarlyStopping(
                patience=early_stopping_patience, mode=es_mode
            )
            # Seed best_state_dict so restore_best always has something to
            # load even if step() never fires (e.g. es_value None every
            # epoch on a single-class val fold).
            stopper.prime(model)

        _cls_train = classifier_train_step
        _cls_val = classifier_val_step
        _reg_train = predictor_train_step
        _reg_val = predictor_val_step

        fold_stopped_epoch: int = epochs  # default: ran to completion

        for epoch in tqdm(range(epochs), desc=f"Fold {fold + 1}"):
            if task_type == "classification":
                train_loss, train_metrics = _cls_train(
                    model, train_loader, optimizer, fold_loss_fn, device
                )
                val_loss, val_metrics = _cls_val(
                    model, val_loader, fold_loss_fn, device
                )

                results.setdefault("train_loss", []).append(train_loss)
                results.setdefault("val_loss", []).append(val_loss)
                for key, value in train_metrics.items():
                    results.setdefault(f"train_{key}", []).append(value)
                for key, value in val_metrics.items():
                    results.setdefault(f"val_{key}", []).append(value)

                if epoch % logging_interval == 0:
                    logger.info(
                        "Fold %d, Epoch %d/%d — "
                        "Train Loss: %.4f, Acc: %.4f | "
                        "Val Loss: %.4f, Acc: %.4f",
                        fold + 1, epoch, epochs,
                        train_loss, train_metrics["accuracy"],
                        val_loss, val_metrics["accuracy"],
                    )

            elif task_type == "regression":
                train_loss, train_metrics = _reg_train(
                    model, train_loader, optimizer, fold_loss_fn, device,
                    scaler=fold_scaler,
                )
                val_loss, val_metrics = _reg_val(
                    model, val_loader, fold_loss_fn, device, scaler=fold_scaler
                )

                results.setdefault("train_loss", []).append(train_loss)
                results.setdefault("val_loss", []).append(val_loss)
                for key, value in train_metrics.items():
                    results.setdefault(f"train_{key}", []).append(value)
                for key, value in val_metrics.items():
                    results.setdefault(f"val_{key}", []).append(value)

                if epoch % logging_interval == 0:
                    logger.info(
                        "Fold %d, Epoch %d/%d — "
                        "Train Loss: %.4f, Val Loss: %.4f, "
                        "RMSE: %.4f",
                        fold + 1, epoch, epochs,
                        train_loss, val_loss, val_metrics["rmse"],
                    )

            # TensorBoard logging
            if writer is not None:
                writer.add_scalars(
                    "Loss",
                    {"Train": train_loss, "Val": val_loss},
                    global_step,
                )
                if task_type == "classification":
                    writer.add_scalars(
                        "Accuracy",
                        {
                            "Train": train_metrics["accuracy"],
                            "Val": val_metrics["accuracy"],
                        },
                        global_step,
                    )
                elif task_type == "regression":
                    writer.add_scalar("RMSE", val_metrics["rmse"], global_step)

            global_step += 1

            # Early stopping check
            if stopper is not None:
                if es_metric == "val_loss":
                    es_value = val_loss
                else:
                    metric_name = es_metric.removeprefix("val_")
                    es_value = val_metrics.get(metric_name)
                    if es_value is None:
                        logger.warning(
                            "Early stopping metric '%s' not available "
                            "this epoch; counting as no improvement.",
                            es_metric,
                        )
                        if stopper.no_improvement():
                            logger.info(
                                "Early stopping at epoch %d (fold %d, "
                                "metric '%s' unavailable for %d epochs).",
                                epoch, fold + 1, es_metric, stopper.patience,
                            )
                            fold_stopped_epoch = epoch
                            break
                if es_value is not None and stopper.step(es_value, model):
                    logger.info(
                        "Early stopping at epoch %d (fold %d, %s=%.4f)",
                        epoch, fold + 1, es_metric, es_value,
                    )
                    fold_stopped_epoch = epoch
                    break

        # Restore best model from early stopping and re-evaluate
        if stopper is not None and stopper.best_state_dict is not None:
            stopper.restore_best(model)
            # Re-evaluate so fold summary metrics match restored weights
            if task_type == "classification":
                val_loss, val_metrics = _cls_val(
                    model, val_loader, fold_loss_fn, device
                )
            elif task_type == "regression":
                val_loss, val_metrics = _reg_val(
                    model, val_loader, fold_loss_fn, device, scaler=fold_scaler
                )

        # Record fold-level summary metrics
        results.setdefault("fold_final_val_loss", []).append(val_loss)
        results.setdefault("fold_stopped_epochs", []).append(fold_stopped_epoch)
        if task_type == "classification":
            for key, value in val_metrics.items():
                results.setdefault(f"fold_final_val_{key}", []).append(value)
        elif task_type == "regression":
            for key, value in val_metrics.items():
                results.setdefault(f"fold_final_val_{key}", []).append(value)

        logger.info("Completed fold %d / %d", fold + 1, total_folds)

    logger.info("Training completed")
    return results


def train_final_model(
    model: nn.Module,
    data_list: Optional[list] = None,
    task_type: str = "classification",
    loss_fn: nn.Module = None,
    lr: float = 0.001,
    epochs: int = 100,
    batch_size: int = 32,
    device: torch.device = torch.device("cpu"),
    class_weight: Optional[Union[str, float]] = None,
) -> Optional[StandardScaler]:
    """Retrain a model on the full dataset with the best hyperparameters.

    For regression, returns the fitted scaler to save alongside the model.

    Parameters
    ----------
    model : nn.Module
        Model to train (parameters will be reset).
    data_list : list of Data
        Full training dataset.
    task_type : str
        ``"classification"`` or ``"regression"``.
    loss_fn : nn.Module
        Loss function.
    lr : float
        Learning rate.
    epochs : int
        Number of epochs.
    batch_size : int
        Batch size.
    device : torch.device
        Device.
    class_weight : str, float, or None
        Strategy for handling class imbalance (classification only).
        See :func:`train_kfold` for details.

    Returns
    -------
    StandardScaler or None
        Fitted scaler for regression tasks, None for classification.
    """
    model.apply(
        lambda m: m.reset_parameters()
        if hasattr(m, "reset_parameters")
        else None
    )

    scaler = None

    if task_type == "regression":
        all_idx = np.arange(len(data_list))
        scaler = _scale_regression_targets(
            data_list, all_idx, np.array([], dtype=int)
        )
    loader = DataLoader(
        data_list, batch_size=batch_size, shuffle=True,
        drop_last=len(data_list) > batch_size,
    )

    # Class weighting for imbalanced classification
    if class_weight is not None and task_type == "classification":
        all_targets = np.array([float(d.prop) for d in data_list])
        pw = compute_class_weight(all_targets, class_weight)
        final_loss_fn = make_weighted_bce_loss(pw)
        logger.info("Final training: pos_weight=%.3f (class_weight=%s)", pw, class_weight)
    else:
        final_loss_fn = loss_fn

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    _cls_train = classifier_train_step
    _reg_train = predictor_train_step

    for epoch in tqdm(range(epochs), desc="Final training"):
        if task_type == "classification":
            _cls_train(model, loader, optimizer, final_loss_fn, device)
        else:
            _reg_train(model, loader, optimizer, final_loss_fn, device, scaler=scaler)

    return scaler


def evaluate_holdout(
    model: nn.Module,
    test_loader,
    task_type: str,
    loss_fn: nn.Module,
    device: torch.device,
    scaler: Optional[StandardScaler] = None,
) -> Dict[str, float]:
    """Evaluate a trained model on a held-out test set.

    This function should be called exactly once on a truly held-out
    test set after all hyperparameter tuning and model selection
    is complete.

    Validates ``model.model_family`` before selecting step functions.

    Parameters
    ----------
    model : nn.Module
        Trained model.
    test_loader : DataLoader
        PyG ``DataLoader`` for the held-out test set.
    task_type : str
        ``"classification"`` or ``"regression"``.
    loss_fn : nn.Module
        Loss function.
    device : torch.device
        Device.
    scaler : StandardScaler, optional
        Fitted scaler for inverse-transforming regression predictions.
        Required when ``task_type="regression"``.

    Returns
    -------
    dict
        Dictionary of test metrics. Keys are prefixed with ``"test_"``.

    Raises
    ------
    ValueError
        If ``task_type="regression"`` and ``scaler`` is None.
    """
    if task_type == "regression" and scaler is None:
        raise ValueError(
            "scaler is required for regression evaluation "
            "to report metrics in original units"
        )

    family = getattr(model, "model_family", None)
    if family != "gnn":
        raise ValueError(
            f"evaluate_holdout received model with model_family={family!r}; "
            "expected 'gnn'. VAE and XGBoost models have dedicated "
            "evaluators — use evaluate_vae_holdout or evaluate_xgboost_holdout."
        )
    _cls_val = classifier_val_step
    _reg_val = predictor_val_step

    if task_type == "classification":
        test_loss, metrics = _cls_val(
            model, test_loader, loss_fn, device
        )
    elif task_type == "regression":
        test_loss, metrics = _reg_val(
            model, test_loader, loss_fn, device, scaler=scaler
        )
    else:
        raise ValueError(f"Unknown task_type: {task_type!r}")

    result: Dict[str, float] = {"test_loss": test_loss}
    for key, value in metrics.items():
        result[f"test_{key}"] = value

    logger.info("Holdout test results: %s", result)
    return result


# ---------------------------------------------------------------------------
# VAE k-fold training
# ---------------------------------------------------------------------------


def train_vae_kfold(
    model: nn.Module,
    data_list: list,
    out_dim: int,
    lr: float = 0.001,
    epochs: int = 100,
    batch_size: int = 32,
    n_splits: int = 5,
    n_repeats: int = 1,
    split_strategy: str = "kfold",
    device: torch.device = torch.device("cpu"),
    writer: Optional[SummaryWriter] = None,
    logging_interval: Optional[int] = None,
    early_stopping_patience: Optional[int] = None,
) -> Dict[str, List[float]]:
    """K-fold cross-validation training for VAE models.

    The VAE is unsupervised, so there are no target labels — only
    reconstruction + KL divergence loss is tracked.

    Parameters
    ----------
    model : nn.Module
        VAE model. Must support ``reset_parameters()`` on submodules.
    data_list : list of Tensor
        Flattened molecular representations from ``vae_featurise()``.
    out_dim : int
        Output dimension for VAE loss computation.
    lr : float
        Learning rate.
    epochs : int
        Training epochs per fold.
    batch_size : int
        Batch size.
    n_splits : int
        Number of folds.
    n_repeats : int
        Number of repeats (only for repeated strategies).
    split_strategy : str
        One of ``"kfold"`` or ``"repeated_kfold"``. Stratified strategies
        are not applicable to unsupervised VAE training.
    device : torch.device
        Device.
    writer : SummaryWriter, optional
        TensorBoard writer.
    logging_interval : int, optional
        Print metrics every N epochs.
    early_stopping_patience : int, optional
        Epochs with no improvement before stopping. Monitors validation
        loss (lower is better).

    Returns
    -------
    dict
        Results with ``"train_loss"``, ``"val_loss"`` lists and
        ``"fold_final_val_loss"`` per-fold summary.
    """
    if split_strategy not in ("kfold", "repeated_kfold"):
        raise ValueError(
            f"VAE training only supports 'kfold' or 'repeated_kfold' "
            f"split strategies, got {split_strategy!r}"
        )

    if logging_interval is None:
        logging_interval = max(1, epochs // 10)

    splitter_cls = SPLIT_STRATEGIES[split_strategy]
    splitter_kwargs = {"n_splits": n_splits}
    if "repeated" in split_strategy:
        splitter_kwargs["n_repeats"] = n_repeats
    else:
        splitter_kwargs["shuffle"] = True
    splitter = splitter_cls(**splitter_kwargs)

    dummy = np.arange(len(data_list))
    split_iter = splitter.split(dummy)

    results: Dict[str, List[float]] = {}
    total_folds = n_splits * (n_repeats if "repeated" in split_strategy else 1)
    global_step = 0

    for fold, (train_idx, val_idx) in enumerate(split_iter):
        logger.info("Starting fold %d / %d ...", fold + 1, total_folds)

        model.apply(
            lambda m: m.reset_parameters()
            if hasattr(m, "reset_parameters")
            else None
        )

        train_data = [data_list[i] for i in train_idx]
        val_data = [data_list[i] for i in val_idx]
        train_loader = TorchDataLoader(
            train_data, batch_size=batch_size, shuffle=True,
            drop_last=len(train_data) > batch_size,
        )
        val_loader = TorchDataLoader(
            val_data, batch_size=batch_size, shuffle=False,
        )

        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        stopper = None
        if early_stopping_patience is not None:
            stopper = _EarlyStopping(
                patience=early_stopping_patience, mode="min"
            )
            stopper.prime(model)

        fold_stopped_epoch: int = epochs  # default: ran to completion

        val_loss = float("inf")
        for epoch in tqdm(range(epochs), desc=f"Fold {fold + 1}"):
            train_loss = vae_train_step(
                model, train_loader, optimizer, vae_loss, device, out_dim
            )
            val_loss = vae_val_step(
                model, val_loader, vae_loss, device, out_dim
            )

            results.setdefault("train_loss", []).append(train_loss)
            results.setdefault("val_loss", []).append(val_loss)

            if epoch % logging_interval == 0:
                logger.info(
                    "Fold %d, Epoch %d/%d — "
                    "Train Loss: %.4f | Val Loss: %.4f",
                    fold + 1, epoch, epochs,
                    train_loss, val_loss,
                )

            if writer is not None:
                writer.add_scalars(
                    "Loss",
                    {"Train": train_loss, "Val": val_loss},
                    global_step,
                )

            global_step += 1

            if stopper is not None:
                if stopper.step(val_loss, model):
                    logger.info(
                        "Early stopping at epoch %d (fold %d, val_loss=%.4f)",
                        epoch, fold + 1, val_loss,
                    )
                    fold_stopped_epoch = epoch
                    break

        if stopper is not None and stopper.best_state_dict is not None:
            stopper.restore_best(model)
            # Re-evaluate so fold summary metrics match restored weights
            val_loss = vae_val_step(
                model, val_loader, vae_loss, device, out_dim
            )

        results.setdefault("fold_final_val_loss", []).append(val_loss)
        results.setdefault("fold_stopped_epochs", []).append(fold_stopped_epoch)
        logger.info("Completed fold %d / %d", fold + 1, total_folds)

    logger.info("VAE training completed")
    return results


def train_vae_final_model(
    model: nn.Module,
    data_list: list,
    out_dim: int,
    lr: float = 0.001,
    epochs: int = 100,
    batch_size: int = 32,
    device: torch.device = torch.device("cpu"),
) -> None:
    """Retrain a VAE on the full dataset with the best hyperparameters.

    Parameters
    ----------
    model : nn.Module
        VAE model (parameters will be reset).
    data_list : list of Tensor
        Full training dataset.
    out_dim : int
        Output dimension for VAE loss computation.
    lr : float
        Learning rate.
    epochs : int
        Number of epochs.
    batch_size : int
        Batch size.
    device : torch.device
        Device.
    """
    model.apply(
        lambda m: m.reset_parameters()
        if hasattr(m, "reset_parameters")
        else None
    )

    loader = TorchDataLoader(
        data_list, batch_size=batch_size, shuffle=True,
        drop_last=len(data_list) > batch_size,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in tqdm(range(epochs), desc="Final VAE training"):
        vae_train_step(model, loader, optimizer, vae_loss, device, out_dim)


def evaluate_vae_holdout(
    model: nn.Module,
    test_loader: TorchDataLoader,
    device: torch.device,
    out_dim: int,
) -> Dict[str, float]:
    """Evaluate a trained VAE on a held-out test set.

    Parameters
    ----------
    model : nn.Module
        Trained VAE model.
    test_loader : DataLoader
        DataLoader for the held-out test set.
    device : torch.device
        Device.
    out_dim : int
        Output dimension for VAE loss computation.

    Returns
    -------
    dict
        Dictionary with ``"test_vae_loss"`` key.
    """
    test_loss = vae_val_step(model, test_loader, vae_loss, device, out_dim)
    result = {"test_vae_loss": test_loss}
    logger.info("VAE holdout test results: %s", result)
    return result
