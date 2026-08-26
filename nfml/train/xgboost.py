"""XGBoost training routines: k-fold CV, Optuna search, and final training.

Mirrors the structure of the GNN training routines but uses XGBoost's
native training API instead of PyTorch's epoch-based training loop.
Fingerprint type is included as a categorical hyperparameter in the
Optuna search for joint fingerprint-hyperparameter optimisation.
"""

import gc
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np
from sklearn.model_selection import (
    KFold,
    RepeatedKFold,
    RepeatedStratifiedKFold,
    StratifiedKFold,
)
from sklearn.preprocessing import StandardScaler

from nfml.data.splitting import scaffold_kfold
from nfml.models.config import XGBoostConfig
from nfml.models.xgboost import XGBoostModel
from nfml.train.metrics import classification_metrics, regression_metrics

logger = logging.getLogger(__name__)

try:
    import optuna
except ImportError:
    optuna = None  # type: ignore[assignment]

# Mapping from string names to sklearn splitter classes
SPLIT_STRATEGIES = {
    "kfold": KFold,
    "repeated_kfold": RepeatedKFold,
    "stratified": StratifiedKFold,
    "repeated_stratified": RepeatedStratifiedKFold,
}


def _check_optuna() -> None:
    if optuna is None:
        raise ImportError(
            "Optuna is required for hyperparameter search. "
            "Install it with: pip install optuna"
        )


def _get_splitter(
    split_strategy: str,
    n_splits: int,
    n_repeats: int,
    seed: int,
    task_type: str,
) -> Any:
    """Create a sklearn cross-validation splitter.

    Parameters
    ----------
    split_strategy : str
        Name of the splitting strategy.
    n_splits : int
        Number of folds.
    n_repeats : int
        Number of repeats (for repeated strategies).
    seed : int
        Random seed.
    task_type : str
        Task type — used to auto-upgrade to stratified for classification.

    Returns
    -------
    sklearn splitter
    """
    # Auto-upgrade for classification
    if task_type == "classification" and split_strategy == "kfold":
        split_strategy = "stratified"
    elif task_type == "classification" and split_strategy == "repeated_kfold":
        split_strategy = "repeated_stratified"

    # Auto-upgrade for repeats
    if n_repeats > 1:
        if split_strategy == "kfold":
            split_strategy = "repeated_kfold"
        elif split_strategy == "stratified":
            split_strategy = "repeated_stratified"

    splitter_cls = SPLIT_STRATEGIES.get(split_strategy)
    if splitter_cls is None:
        raise ValueError(
            f"Unknown split strategy '{split_strategy}'. "
            f"Valid options: {list(SPLIT_STRATEGIES.keys())}"
        )

    kwargs: Dict[str, Any] = {"n_splits": n_splits}
    if split_strategy.startswith("repeated"):
        kwargs["n_repeats"] = n_repeats
        kwargs["random_state"] = seed
    else:
        kwargs["shuffle"] = True
        kwargs["random_state"] = seed

    return splitter_cls(**kwargs)


def _scale_regression_array(
    targets: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
) -> tuple:
    """Fit a scaler on training fold targets and transform both folds.

    Parameters
    ----------
    targets : np.ndarray
        Full target array, shape ``(n_samples,)``.
    train_idx : np.ndarray
        Indices of training samples.
    val_idx : np.ndarray
        Indices of validation samples.

    Returns
    -------
    tuple of (np.ndarray, np.ndarray, StandardScaler)
        Scaled training targets, scaled validation targets, and the
        fitted scaler.
    """
    scaler = StandardScaler().fit(targets[train_idx].reshape(-1, 1))
    train_scaled = scaler.transform(
        targets[train_idx].reshape(-1, 1)
    ).flatten()
    if len(val_idx) == 0:
        val_scaled = np.array([], dtype=np.float64)
    else:
        val_scaled = scaler.transform(
            targets[val_idx].reshape(-1, 1)
        ).flatten()
    return train_scaled, val_scaled, scaler


def train_xgboost_kfold(
    config: XGBoostConfig,
    fingerprints: np.ndarray,
    targets: np.ndarray,
    n_splits: int = 5,
    n_repeats: int = 1,
    split_strategy: str = "kfold",
    early_stopping_rounds: Optional[int] = 50,
    class_weight: Optional[Union[str, float]] = None,
    seed: int = 42,
    smiles_list: Optional[List[str]] = None,
    n_bins: int = 5,
) -> Dict[str, Any]:
    """Run k-fold cross-validation with an XGBoost model.

    Parameters
    ----------
    config : XGBoostConfig
        Model configuration.
    fingerprints : np.ndarray
        Fingerprint array, shape ``(n_samples, n_features)``.
    targets : np.ndarray
        Target array, shape ``(n_samples,)``.
    n_splits : int
        Number of CV folds.
    n_repeats : int
        Number of CV repeats.
    split_strategy : str
        Splitting strategy name.  Supports ``"kfold"``,
        ``"repeated_kfold"``, ``"stratified"``,
        ``"repeated_stratified"``, and ``"scaffold"``.  Scaffold
        splitting requires ``smiles_list``.
    early_stopping_rounds : int, optional
        Stop if validation metric does not improve for this many rounds.
        ``None`` disables early stopping.
    class_weight : str, float, or None
        Strategy for handling class imbalance. ``"balanced"`` computes
        the weight automatically as ``n_neg / n_pos``. A float is used
        directly as ``scale_pos_weight``.
    seed : int
        Random seed for reproducibility.
    smiles_list : list of str, optional
        SMILES strings corresponding to each sample. Required when
        ``split_strategy="scaffold"``.
    n_bins : int
        Number of quantile bins for stratifying regression targets in
        scaffold splitting (default 5).

    Returns
    -------
    dict
        Results dictionary with keys matching the ``train_kfold``
        output format for compatibility.
    """
    from nfml.data.splitting import stratify_labels

    task_type = config.task_type

    # Build fold iterator
    actual_n_repeats = n_repeats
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
            actual_n_repeats = 1
        dummy = list(range(len(fingerprints)))
        fold_labels = stratify_labels(
            targets, task_type, n_bins=n_bins,
        )
        folds = scaffold_kfold(
            dummy, smiles_list, n_splits=n_splits, seed=seed,
            labels=fold_labels,
        )
        fold_iter = iter(folds)
    else:
        splitter = _get_splitter(
            split_strategy, n_splits, n_repeats, seed, task_type
        )
        strat_labels = targets if task_type == "classification" else None
        fold_iter = splitter.split(fingerprints, strat_labels)

    results: Dict[str, List[float]] = {
        "fold_final_val_loss": [],
        "fold_stopped_epochs": [],
    }
    if task_type == "classification":
        for key in [
            "fold_final_val_accuracy", "fold_final_val_balanced_accuracy",
            "fold_final_val_precision", "fold_final_val_recall",
            "fold_final_val_f1", "fold_final_val_auroc",
            "fold_final_val_auprc",
        ]:
            results[key] = []
    else:
        for key in [
            "fold_final_val_mae", "fold_final_val_rmse",
            "fold_final_val_r2",
        ]:
            results[key] = []

    for fold_i, (train_idx, val_idx) in enumerate(fold_iter):
        if len(val_idx) == 0:
            logger.warning(
                "Fold %d has an empty validation set — skipping.",
                fold_i + 1,
            )
            results["fold_stopped_epochs"].append(config.n_estimators)
            results["fold_final_val_loss"].append(float("nan"))
            if task_type == "classification":
                for key in ["accuracy", "balanced_accuracy", "precision",
                            "recall", "f1", "auroc", "auprc"]:
                    results[f"fold_final_val_{key}"].append(float("nan"))
            else:
                for key in ["mae", "rmse", "r2"]:
                    results[f"fold_final_val_{key}"].append(float("nan"))
            continue

        X_train = fingerprints[train_idx]
        X_val = fingerprints[val_idx]
        y_train = targets[train_idx].copy()
        y_val = targets[val_idx].copy()

        # Per-fold regression scaling
        fold_scaler = None
        if task_type == "regression":
            y_train, y_val, fold_scaler = _scale_regression_array(
                targets, train_idx, val_idx
            )

        # Handle class weighting
        fold_config = config
        if task_type == "classification" and class_weight is not None:
            if class_weight == "balanced":
                n_pos = float(y_train.sum())
                n_neg = float(len(y_train) - n_pos)
                spw = n_neg / n_pos if n_pos > 0 else 1.0
            else:
                spw = float(class_weight)
            # Create a modified config with the computed scale_pos_weight
            fold_config = XGBoostConfig(
                task_type=config.task_type,
                fp_type=config.fp_type,
                fp_size=config.fp_size,
                n_estimators=config.n_estimators,
                max_depth=config.max_depth,
                learning_rate=config.learning_rate,
                subsample=config.subsample,
                colsample_bytree=config.colsample_bytree,
                min_child_weight=config.min_child_weight,
                gamma=config.gamma,
                reg_alpha=config.reg_alpha,
                reg_lambda=config.reg_lambda,
                scale_pos_weight=spw,
                extra_kwargs=config.extra_kwargs,
            )

        model = XGBoostModel(fold_config, random_state=seed + fold_i)

        eval_set = [(X_val, y_val)] if len(val_idx) > 0 else None
        model.fit(
            X_train, y_train,
            eval_set=eval_set,
            early_stopping_rounds=early_stopping_rounds,
        )

        results["fold_stopped_epochs"].append(model.best_iteration)

        # Evaluate on validation set
        if task_type == "classification":
            y_pred = model.predict(X_val)
            y_prob = model.predict_proba(X_val)[:, 1]
            metrics = classification_metrics(y_val, y_pred, y_prob)
            from sklearn.metrics import log_loss as _log_loss
            results["fold_final_val_loss"].append(_log_loss(y_val, y_prob))
            for key, val in metrics.items():
                results[f"fold_final_val_{key}"].append(val)
        else:
            y_pred_scaled = model.predict(X_val)
            # Inverse-transform for metrics on original scale
            if fold_scaler is not None:
                y_pred_orig = fold_scaler.inverse_transform(
                    y_pred_scaled.reshape(-1, 1)
                ).flatten()
                y_val_orig = fold_scaler.inverse_transform(
                    y_val.reshape(-1, 1)
                ).flatten()
            else:
                y_pred_orig = y_pred_scaled
                y_val_orig = y_val
            metrics = regression_metrics(y_val_orig, y_pred_orig)
            results["fold_final_val_loss"].append(metrics["rmse"])
            for key, val in metrics.items():
                results[f"fold_final_val_{key}"].append(val)

        logger.info(
            "Fold %d/%d — %s",
            fold_i + 1,
            n_splits * actual_n_repeats,
            {k: f"{v:.4f}" for k, v in metrics.items()},
        )

    return results


def train_xgboost_final_model(
    config: XGBoostConfig,
    fingerprints: np.ndarray,
    targets: np.ndarray,
    n_estimators: Optional[int] = None,
    class_weight: Optional[Union[str, float]] = None,
    seed: int = 42,
) -> tuple:
    """Train a final XGBoost model on the full training set.

    Parameters
    ----------
    config : XGBoostConfig
        Model configuration (typically from Optuna best params).
    fingerprints : np.ndarray
        Full training fingerprint array.
    targets : np.ndarray
        Full training target array.
    n_estimators : int, optional
        Override the number of estimators from config (e.g. computed
        from CV stopped epochs).
    class_weight : str, float, or None
        Strategy for handling class imbalance.
    seed : int
        Random seed.

    Returns
    -------
    tuple of (XGBoostModel, StandardScaler or None)
        Trained model and fitted scaler (regression only).
    """
    final_config = XGBoostConfig(
        task_type=config.task_type,
        fp_type=config.fp_type,
        fp_size=config.fp_size,
        n_estimators=n_estimators or config.n_estimators,
        max_depth=config.max_depth,
        learning_rate=config.learning_rate,
        subsample=config.subsample,
        colsample_bytree=config.colsample_bytree,
        min_child_weight=config.min_child_weight,
        gamma=config.gamma,
        reg_alpha=config.reg_alpha,
        reg_lambda=config.reg_lambda,
        scale_pos_weight=config.scale_pos_weight,
        extra_kwargs=config.extra_kwargs,
    )

    # Handle class weighting
    if config.task_type == "classification" and class_weight is not None:
        if class_weight == "balanced":
            n_pos = float(targets.sum())
            n_neg = float(len(targets) - n_pos)
            spw = n_neg / n_pos if n_pos > 0 else 1.0
        else:
            spw = float(class_weight)
        final_config = XGBoostConfig(
            task_type=config.task_type,
            fp_type=config.fp_type,
            fp_size=config.fp_size,
            n_estimators=n_estimators or config.n_estimators,
            max_depth=config.max_depth,
            learning_rate=config.learning_rate,
            subsample=config.subsample,
            colsample_bytree=config.colsample_bytree,
            min_child_weight=config.min_child_weight,
            gamma=config.gamma,
            reg_alpha=config.reg_alpha,
            reg_lambda=config.reg_lambda,
            scale_pos_weight=spw,
            extra_kwargs=config.extra_kwargs,
        )

    # Scale regression targets
    scaler = None
    train_targets = targets.copy()
    if config.task_type == "regression":
        scaler = StandardScaler().fit(targets.reshape(-1, 1))
        train_targets = scaler.transform(targets.reshape(-1, 1)).flatten()

    model = XGBoostModel(final_config, random_state=seed)
    model.fit(fingerprints, train_targets)

    logger.info(
        "Trained final XGBoost model (%s) with %d estimators",
        config.task_type,
        final_config.n_estimators,
    )

    return model, scaler


def evaluate_xgboost_holdout(
    model: XGBoostModel,
    fingerprints: np.ndarray,
    targets: np.ndarray,
    task_type: str,
    scaler: Optional[StandardScaler] = None,
) -> Dict[str, float]:
    """Evaluate a trained XGBoost model on a held-out test set.

    Parameters
    ----------
    model : XGBoostModel
        Trained model.
    fingerprints : np.ndarray
        Test fingerprint array.
    targets : np.ndarray
        Test target array (original scale).
    task_type : str
        ``"classification"`` or ``"regression"``.
    scaler : StandardScaler, optional
        Fitted scaler for regression inverse transform.

    Returns
    -------
    dict
        Dictionary of metric names to values.
    """
    if len(fingerprints) != len(targets):
        raise ValueError(
            f"fingerprints and targets length mismatch "
            f"({len(fingerprints)} vs {len(targets)}). This usually means "
            f"SMILES parsing dropped molecules during fingerprint "
            f"computation; pre-filter inputs with "
            f"`nfml.data.validate_smiles` before calling."
        )
    if task_type == "classification":
        y_pred = model.predict(fingerprints)
        y_prob = model.predict_proba(fingerprints)[:, 1]
        return classification_metrics(targets, y_pred, y_prob)
    else:
        y_pred = model.predict(fingerprints)
        if scaler is not None:
            y_pred = scaler.inverse_transform(
                y_pred.reshape(-1, 1)
            ).flatten()
        return regression_metrics(targets, y_pred)


# ---------------------------------------------------------------------------
# Optuna hyperparameter optimisation
# ---------------------------------------------------------------------------


def create_xgboost_objective(
    fp_cache: Dict[str, np.ndarray],
    targets: np.ndarray,
    task_type: str,
    n_splits: int = 5,
    split_strategy: str = "kfold",
    search_space: Optional[Dict[str, Any]] = None,
    early_stopping_rounds: Optional[int] = 50,
    class_weight: Optional[Union[str, float]] = None,
    n_repeats: int = 1,
    seed: int = 42,
    smiles_list: Optional[List[str]] = None,
    n_bins: int = 5,
) -> Callable:
    """Create an Optuna objective for XGBoost hyperparameter optimisation.

    Fingerprint type is included as a categorical hyperparameter so that
    Optuna jointly optimises the fingerprint representation and XGBoost
    hyperparameters.

    Parameters
    ----------
    fp_cache : dict
        Mapping from fingerprint type name to precomputed fingerprint
        arrays, shape ``(n_samples, n_features)``.
    targets : np.ndarray
        Target array, shape ``(n_samples,)``.
    task_type : str
        ``"classification"`` or ``"regression"``.
    n_splits : int
        Number of CV folds.
    split_strategy : str
        Splitting strategy name.
    search_space : dict, optional
        Custom search space overrides. Keys can include any XGBoost
        hyperparameter name or ``"fp_type"``.
    early_stopping_rounds : int, optional
        Early stopping rounds for XGBoost.
    class_weight : str, float, or None
        Class imbalance handling strategy.
    n_repeats : int
        Number of CV repeats.
    seed : int
        Random seed.
    smiles_list : list of str, optional
        SMILES strings for scaffold splitting. Required when
        ``split_strategy="scaffold"``.
    n_bins : int
        Number of quantile bins for stratifying regression targets in
        scaffold splitting (default 5).

    Returns
    -------
    callable
        Objective function suitable for ``optuna.study.optimize()``.
    """
    _check_optuna()

    defaults: Dict[str, Any] = {
        "fp_type": {"choices": sorted(fp_cache.keys())},
        "n_estimators": {"low": 100, "high": 2000, "step": 100},
        "max_depth": {"low": 3, "high": 12},
        "learning_rate": {"low": 0.01, "high": 0.3, "log": True},
        "subsample": {"low": 0.5, "high": 1.0},
        "colsample_bytree": {"low": 0.5, "high": 1.0},
        "min_child_weight": {"low": 1, "high": 10},
        "gamma": {"low": 0.0, "high": 5.0},
        "reg_alpha": {"low": 1e-8, "high": 10.0, "log": True},
        "reg_lambda": {"low": 1e-8, "high": 10.0, "log": True},
    }
    if search_space:
        defaults.update(search_space)

    def objective(trial: "optuna.Trial") -> float:
        # Sample fingerprint type
        fp_type = trial.suggest_categorical(
            "fp_type", defaults["fp_type"]["choices"]
        )
        fingerprints = fp_cache[fp_type]

        # Sample XGBoost hyperparameters
        n_estimators = trial.suggest_int(
            "n_estimators", **defaults["n_estimators"]
        )
        max_depth = trial.suggest_int("max_depth", **defaults["max_depth"])
        learning_rate = trial.suggest_float(
            "learning_rate", **defaults["learning_rate"]
        )
        subsample = trial.suggest_float("subsample", **defaults["subsample"])
        colsample_bytree = trial.suggest_float(
            "colsample_bytree", **defaults["colsample_bytree"]
        )
        min_child_weight = trial.suggest_int(
            "min_child_weight", **defaults["min_child_weight"]
        )
        gamma = trial.suggest_float("gamma", **defaults["gamma"])
        reg_alpha = trial.suggest_float("reg_alpha", **defaults["reg_alpha"])
        reg_lambda = trial.suggest_float(
            "reg_lambda", **defaults["reg_lambda"]
        )

        logger.info(
            "Trial %d: fp=%s, n_est=%d, depth=%d, lr=%.4f",
            trial.number, fp_type, n_estimators, max_depth, learning_rate,
        )

        config = XGBoostConfig(
            task_type=task_type,
            fp_type=fp_type,
            fp_size=fingerprints.shape[1],
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            min_child_weight=min_child_weight,
            gamma=gamma,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
        )

        results = train_xgboost_kfold(
            config=config,
            fingerprints=fingerprints,
            targets=targets,
            n_splits=n_splits,
            n_repeats=n_repeats,
            split_strategy=split_strategy,
            early_stopping_rounds=early_stopping_rounds,
            class_weight=class_weight,
            seed=seed,
            smiles_list=smiles_list,
            n_bins=n_bins,
        )

        # Store stopped epochs for final training estimation
        stopped_epochs = results.get("fold_stopped_epochs", [])
        if stopped_epochs:
            trial.set_user_attr("stopped_epochs", stopped_epochs)

        if task_type == "classification":
            metric = float(np.mean(results["fold_final_val_balanced_accuracy"]))
            result = -metric  # Optuna minimises
        else:
            result = float(np.mean(results["fold_final_val_rmse"]))

        gc.collect()
        return result

    return objective


def run_xgboost_study(
    fp_cache: Dict[str, np.ndarray],
    targets: np.ndarray,
    task_type: str,
    n_trials: int = 100,
    n_splits: int = 5,
    split_strategy: str = "kfold",
    search_space: Optional[Dict[str, Any]] = None,
    study_name: Optional[str] = None,
    storage: Optional[str] = None,
    early_stopping_rounds: Optional[int] = 50,
    class_weight: Optional[Union[str, float]] = None,
    n_repeats: int = 1,
    seed: int = 42,
    smiles_list: Optional[List[str]] = None,
    n_bins: int = 5,
) -> "optuna.Study":
    """Run a complete Optuna hyperparameter search for XGBoost models.

    Parameters
    ----------
    fp_cache : dict
        Mapping from fingerprint type name to precomputed arrays.
    targets : np.ndarray
        Target array.
    task_type : str
        ``"classification"`` or ``"regression"``.
    n_trials : int
        Number of Optuna trials.
    n_splits : int
        CV folds.
    split_strategy : str
        Splitting strategy name.
    search_space : dict, optional
        Custom search space overrides.
    study_name : str, optional
        Name for the study.
    storage : str, optional
        Optuna storage URL.
    early_stopping_rounds : int, optional
        Early stopping rounds for XGBoost.
    class_weight : str, float, or None
        Class imbalance handling strategy.
    n_repeats : int
        Number of CV repeats.
    seed : int
        Random seed.
    smiles_list : list of str, optional
        SMILES strings for scaffold splitting. Required when
        ``split_strategy="scaffold"``.
    n_bins : int
        Number of quantile bins for stratifying regression targets in
        scaffold splitting (default 5).

    Returns
    -------
    optuna.Study
        The completed study with results.
    """
    _check_optuna()

    objective = create_xgboost_objective(
        fp_cache=fp_cache,
        targets=targets,
        task_type=task_type,
        n_splits=n_splits,
        split_strategy=split_strategy,
        search_space=search_space,
        early_stopping_rounds=early_stopping_rounds,
        class_weight=class_weight,
        n_repeats=n_repeats,
        seed=seed,
        smiles_list=smiles_list,
        n_bins=n_bins,
    )

    study = optuna.create_study(
        study_name=study_name or f"XGBoost_{task_type}",
        direction="minimize",
        storage=storage,
        load_if_exists=True,
    )

    study.optimize(objective, n_trials=n_trials)

    logger.info("Best trial: %s", study.best_trial.params)
    logger.info("Best value: %.4f", study.best_value)

    return study


def xgboost_best_params_to_config(
    study: "optuna.Study",
    task_type: str,
    fp_cache: Optional[Dict[str, np.ndarray]] = None,
) -> XGBoostConfig:
    """Convert the best Optuna trial parameters to an XGBoostConfig.

    Parameters
    ----------
    study : optuna.Study
        Completed study.
    task_type : str
        ``"classification"`` or ``"regression"``.
    fp_cache : dict, optional
        Fingerprint cache to look up ``fp_size`` from the best
        fingerprint type. If not provided, defaults to 2048.

    Returns
    -------
    XGBoostConfig
        Configuration populated from the best trial.
    """
    _check_optuna()

    params = study.best_trial.params
    fp_type = params["fp_type"]
    fp_size = 2048
    if fp_cache is not None and fp_type in fp_cache:
        fp_size = fp_cache[fp_type].shape[1]

    return XGBoostConfig(
        task_type=task_type,
        fp_type=fp_type,
        fp_size=fp_size,
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        learning_rate=params["learning_rate"],
        subsample=params["subsample"],
        colsample_bytree=params["colsample_bytree"],
        min_child_weight=params["min_child_weight"],
        gamma=params["gamma"],
        reg_alpha=params["reg_alpha"],
        reg_lambda=params["reg_lambda"],
    )


# ---------------------------------------------------------------------------
# Fingerprint-diverse ensemble training
# ---------------------------------------------------------------------------


def train_xgboost_fingerprint_ensemble(
    smiles_list: List[str],
    targets: np.ndarray,
    task_type: str,
    fp_types: List[str],
    fp_size: int = 2048,
    base_config: Optional[XGBoostConfig] = None,
    n_splits: int = 5,
    n_repeats: int = 1,
    split_strategy: str = "kfold",
    early_stopping_rounds: Optional[int] = 50,
    class_weight: Optional[Union[str, float]] = None,
    seed: int = 42,
    output_dir: Optional[Union[str, Path]] = None,
    use_3d: bool = False,
    per_fp_tuning: bool = False,
    n_trials: int = 100,
    top_n: Optional[int] = None,
    search_space: Optional[Dict[str, Any]] = None,
    study_name_prefix: Optional[str] = None,
    n_bins: int = 5,
) -> List[Dict[str, Any]]:
    """Train one XGBoost model per fingerprint type to form a diverse ensemble.

    Each model is trained via k-fold cross-validation to determine the
    optimal number of estimators, then retrained on the full training
    set. The resulting models can be passed directly to
    ``predict_ensemble()`` which reads each model's ``config.fp_type``
    automatically.

    When ``per_fp_tuning=True``, a separate Optuna hyperparameter study
    is run for each fingerprint type so that every ensemble member gets
    independently optimised tree parameters. If ``top_n`` is also set,
    only the best-performing fingerprint types (ranked by CV metric) are
    kept as ensemble members.

    Parameters
    ----------
    smiles_list : list of str
        Training SMILES strings.
    targets : np.ndarray
        Target array, shape ``(n_samples,)``.
    task_type : str
        ``"classification"`` or ``"regression"``.
    fp_types : list of str
        Fingerprint types to train on (e.g.
        ``["ecfp", "maccs", "rdkit"]``). When ``per_fp_tuning=True``
        this is the candidate pool; only the best ``top_n`` types are
        kept.
    fp_size : int
        Bit size passed to ``compute_fingerprints`` for types that
        support variable length.
    base_config : XGBoostConfig, optional
        Template configuration whose hyperparameters are copied to
        each per-fingerprint model. Ignored when
        ``per_fp_tuning=True``. If ``None``, defaults are used.
    n_splits : int
        Number of CV folds.
    n_repeats : int
        Number of CV repeats.
    split_strategy : str
        Splitting strategy name.
    early_stopping_rounds : int, optional
        Early stopping patience for XGBoost.
    class_weight : str, float, or None
        Class imbalance handling strategy.
    seed : int
        Random seed.
    output_dir : str or Path, optional
        If provided, each model is saved as a model bundle under
        ``output_dir / XGBoost_{task_type}_{fp_type}``.
    use_3d : bool
        Whether to compute 3D fingerprints (requires conformers).
    per_fp_tuning : bool
        When ``True``, run an independent Optuna study per fingerprint
        type instead of using shared ``base_config`` hyperparameters.
        Requires Optuna.
    n_trials : int
        Number of Optuna trials per fingerprint type. Only used when
        ``per_fp_tuning=True``.
    top_n : int, optional
        If set, keep only the top N fingerprint types ranked by CV
        metric. Only used when ``per_fp_tuning=True``. When ``None``,
        all fingerprint types are kept.
    search_space : dict, optional
        Custom Optuna search space overrides forwarded to
        ``run_xgboost_study``. Only used when ``per_fp_tuning=True``.
    study_name_prefix : str, optional
        Prefix for per-FP Optuna study names. Each study is named
        ``"{prefix}_{fp_type}"``. Only used when
        ``per_fp_tuning=True``.

    Returns
    -------
    list of dict
        One entry per fingerprint type with keys: ``"model"``,
        ``"config"``, ``"scaler"``, ``"cv_results"``, ``"fp_type"``,
        ``"bundle_dir"`` (``Path`` or ``None``), ``"study"``
        (``optuna.Study`` or ``None``), ``"best_params"`` (``dict``
        or ``None``), ``"screening_metric"`` (``float`` or ``None``),
        ``"screening_rank"`` (``int`` or ``None``).
    """
    from nfml.data.fingerprints import compute_fingerprints
    from nfml.train.kfold import compute_epochs_from_stopped
    from nfml.utils.io import save_model_bundle

    if per_fp_tuning:
        _check_optuna()
        if base_config is not None:
            logger.warning(
                "per_fp_tuning=True overrides base_config; each FP type "
                "will have its own Optuna-tuned hyperparameters."
            )

    # Compute all requested fingerprints in one pass
    all_fp_dict, valid_mask = compute_fingerprints(
        smiles_list, fp_type=None, fp_size=fp_size, use_3d=use_3d,
        return_valid_mask=True,
    )

    # Align smiles_list and targets with the filtered fingerprint rows.
    # compute_fingerprints drops unparseable SMILES; if we don't filter the
    # other arrays here, scaffold k-fold produces indices that overflow the
    # fingerprint array, and random k-fold silently misaligns targets.
    valid_mask_arr = np.asarray(valid_mask, dtype=bool)
    if not valid_mask_arr.all():
        n_dropped = int((~valid_mask_arr).sum())
        logger.warning(
            "Dropping %d SMILES that failed to parse; aligning targets "
            "and smiles_list to the filtered fingerprint array.",
            n_dropped,
        )
        smiles_list = [s for s, v in zip(smiles_list, valid_mask_arr) if v]
        targets = np.asarray(targets)[valid_mask_arr]

    # Validate fingerprint types and build arrays
    fp_arrays: Dict[str, np.ndarray] = {}
    for fp_type_name in fp_types:
        if fp_type_name not in all_fp_dict:
            logger.warning(
                "Fingerprint type '%s' not found in computed fingerprints, "
                "skipping.",
                fp_type_name,
            )
            continue
        fp_arrays[fp_type_name] = np.nan_to_num(
            all_fp_dict[fp_type_name], nan=0.0,
        )

    # ------------------------------------------------------------------
    # Per-FP tuning path: screen → rank → select → train final models
    # ------------------------------------------------------------------
    if per_fp_tuning:
        prefix = study_name_prefix or f"XGBoost_{task_type}"

        # Phase 1: Run per-FP Optuna studies and collect screening metrics
        screening: List[Dict[str, Any]] = []
        for fp_type_name, fingerprints in fp_arrays.items():
            single_cache = {fp_type_name: fingerprints}
            study_name = f"{prefix}_{fp_type_name}"

            logger.info(
                "Per-FP tuning: running %d-trial Optuna study for '%s'",
                n_trials, fp_type_name,
            )
            study = run_xgboost_study(
                fp_cache=single_cache,
                targets=targets,
                task_type=task_type,
                n_trials=n_trials,
                n_splits=n_splits,
                split_strategy=split_strategy,
                search_space=search_space,
                study_name=study_name,
                early_stopping_rounds=early_stopping_rounds,
                class_weight=class_weight,
                n_repeats=n_repeats,
                seed=seed,
                n_bins=n_bins,
                smiles_list=smiles_list,
            )

            # Extract screening metric (higher is better for both)
            best_value = study.best_value
            if task_type == "classification":
                # Optuna minimises -balanced_accuracy
                metric_value = -best_value
                metric_name = "balanced_accuracy"
            else:
                # Optuna minimises RMSE; negate so higher = better
                metric_value = -best_value
                metric_name = "neg_rmse"

            screening.append({
                "fp_type": fp_type_name,
                "study": study,
                "best_params": study.best_trial.params,
                "metric_value": metric_value,
                "metric_name": metric_name,
            })

            logger.info(
                "  '%s' best %s=%.4f (trial #%d)",
                fp_type_name, metric_name, metric_value,
                study.best_trial.number,
            )

        # Phase 2: Rank and select top N
        screening.sort(key=lambda x: x["metric_value"], reverse=True)

        logger.info("Fingerprint screening ranking:")
        for i, entry in enumerate(screening, 1):
            logger.info(
                "  %d. %s: %s=%.4f",
                i, entry["fp_type"], entry["metric_name"],
                entry["metric_value"],
            )

        selected = screening[:top_n] if top_n is not None else screening

        if top_n is not None:
            logger.info(
                "Selected top %d of %d fingerprint types: %s",
                len(selected), len(screening),
                [s["fp_type"] for s in selected],
            )

        # Phase 3: Train final models for selected FP types
        ensemble_members: List[Dict[str, Any]] = []
        for rank, entry in enumerate(selected, 1):
            fp_type_name = entry["fp_type"]
            study = entry["study"]
            fingerprints = fp_arrays[fp_type_name]
            single_cache = {fp_type_name: fingerprints}

            config = xgboost_best_params_to_config(
                study, task_type=task_type, fp_cache=single_cache,
            )

            stopped = study.best_trial.user_attrs.get(
                "stopped_epochs", [],
            )
            if stopped and early_stopping_rounds is not None:
                n_est_final = compute_epochs_from_stopped(
                    stopped, buffer=1.1, max_epochs=config.n_estimators,
                )
            else:
                n_est_final = config.n_estimators

            model, scaler = train_xgboost_final_model(
                config=config,
                fingerprints=fingerprints,
                targets=targets,
                n_estimators=n_est_final,
                class_weight=class_weight,
                seed=seed,
            )

            logger.info(
                "Ensemble member trained: fp_type=%s, n_estimators=%d "
                "(rank %d)",
                fp_type_name, n_est_final, rank,
            )

            member: Dict[str, Any] = {
                "model": model,
                "config": config,
                "scaler": scaler,
                "cv_results": None,
                "fp_type": fp_type_name,
                "bundle_dir": None,
                "study": study,
                "best_params": entry["best_params"],
                "screening_metric": entry["metric_value"],
                "screening_rank": rank,
            }

            if output_dir is not None:
                bundle_dir = save_model_bundle(
                    model=model,
                    target_dir=str(output_dir),
                    model_name=f"XGBoost_{task_type}_{fp_type_name}",
                    config=config,
                    scaler=scaler,
                    training_smiles=smiles_list,
                )
                member["bundle_dir"] = Path(bundle_dir)

            ensemble_members.append(member)

        logger.info(
            "Per-FP tuned ensemble complete: %d members trained "
            "(from %d candidates)",
            len(ensemble_members), len(screening),
        )
        return ensemble_members

    # ------------------------------------------------------------------
    # Shared-HP path (original behaviour)
    # ------------------------------------------------------------------
    ensemble_members = []

    for fp_type_name, fingerprints in fp_arrays.items():
        actual_fp_size = fingerprints.shape[1]

        # Build per-model config
        if base_config is not None:
            config = XGBoostConfig(
                task_type=task_type,
                fp_type=fp_type_name,
                fp_size=actual_fp_size,
                n_estimators=base_config.n_estimators,
                max_depth=base_config.max_depth,
                learning_rate=base_config.learning_rate,
                subsample=base_config.subsample,
                colsample_bytree=base_config.colsample_bytree,
                min_child_weight=base_config.min_child_weight,
                gamma=base_config.gamma,
                reg_alpha=base_config.reg_alpha,
                reg_lambda=base_config.reg_lambda,
                scale_pos_weight=base_config.scale_pos_weight,
                extra_kwargs=base_config.extra_kwargs,
            )
        else:
            config = XGBoostConfig(
                task_type=task_type,
                fp_type=fp_type_name,
                fp_size=actual_fp_size,
            )

        # K-fold CV to find optimal stopping point
        cv_results = train_xgboost_kfold(
            config=config,
            fingerprints=fingerprints,
            targets=targets,
            n_splits=n_splits,
            n_repeats=n_repeats,
            split_strategy=split_strategy,
            early_stopping_rounds=early_stopping_rounds,
            class_weight=class_weight,
            seed=seed,
            smiles_list=smiles_list,
            n_bins=n_bins,
        )

        # Compute final n_estimators from early-stopping results
        stopped = cv_results.get("fold_stopped_epochs", [])
        if stopped and early_stopping_rounds is not None:
            n_est_final = compute_epochs_from_stopped(
                stopped, buffer=1.1, max_epochs=config.n_estimators,
            )
        else:
            n_est_final = config.n_estimators

        # Train final model on all data
        model, scaler = train_xgboost_final_model(
            config=config,
            fingerprints=fingerprints,
            targets=targets,
            n_estimators=n_est_final,
            class_weight=class_weight,
            seed=seed,
        )

        logger.info(
            "Ensemble member trained: fp_type=%s, n_estimators=%d",
            fp_type_name,
            n_est_final,
        )

        member = {
            "model": model,
            "config": config,
            "scaler": scaler,
            "cv_results": cv_results,
            "fp_type": fp_type_name,
            "bundle_dir": None,
            "study": None,
            "best_params": None,
            "screening_metric": None,
            "screening_rank": None,
        }

        # Save as model bundle if output_dir is provided
        if output_dir is not None:
            bundle_dir = save_model_bundle(
                model=model,
                target_dir=str(output_dir),
                model_name=f"XGBoost_{task_type}_{fp_type_name}",
                config=config,
                scaler=scaler,
                training_smiles=smiles_list,
            )
            member["bundle_dir"] = Path(bundle_dir)

        ensemble_members.append(member)

    logger.info(
        "Fingerprint ensemble complete: %d/%d members trained",
        len(ensemble_members),
        len(fp_types),
    )

    return ensemble_members


# ---------------------------------------------------------------------------
# Per-fingerprint tuned ensemble workflow
# ---------------------------------------------------------------------------


def _ensemble_summary(per_model_metrics: List[Dict[str, float]]) -> Dict[str, float]:
    """Mean and standard deviation of each metric across ensemble members."""
    summary: Dict[str, float] = {}
    if not per_model_metrics:
        return summary
    for key in per_model_metrics[0]:
        vals = [m[key] for m in per_model_metrics]
        summary[f"{key}_mean"] = float(np.mean(vals))
        summary[f"{key}_std"] = float(np.std(vals))
    return summary


def _jsonable(value: Any) -> Any:
    """Coerce numpy scalars to Python builtins for json.dump."""
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


def run_xgboost_ensemble_workflow(
    smiles_list: List[str],
    targets: np.ndarray,
    task_type: str,
    candidate_fp_types: List[str],
    run_dir: Union[str, Path],
    fp_size: int = 2048,
    top_n: int = 5,
    test_ratio: float = 0.1,
    split_strategy: str = "random",
    cv_split_strategy: str = "kfold",
    n_splits: int = 5,
    n_repeats: int = 1,
    n_trials: int = 30,
    early_stopping_rounds: Optional[int] = 50,
    class_weight: Optional[Union[str, float]] = None,
    seed: int = 42,
    use_3d: bool = False,
    database_source: Optional[str] = None,
    transition: Optional[str] = None,
    prop_col: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the per-fingerprint tuned XGBoost ensemble workflow end to end.

    Orchestrates: held-out test split -> per-fingerprint Optuna screening of
    *candidate_fp_types* -> selection of the ``top_n`` best -> one model per
    selected fingerprint -> per-member and whole-ensemble holdout evaluation
    -> artifact saving.

    This is the workflow behind the published NF XGBoost results. It differs
    from a joint hyperparameter/fingerprint search: each fingerprint type gets
    its own study, and the ensemble is deliberately fingerprint-diverse.

    The test set is split off **before** any training and evaluated once, at
    the end.

    Parameters
    ----------
    smiles_list : list of str
        SMILES for all molecules. Callers should have already dropped
        unparseable entries so that splitting stays aligned with the targets.
    targets : np.ndarray
        Target array of shape ``(n_samples,)``.
    task_type : str
        ``"classification"`` or ``"regression"``.
    candidate_fp_types : list of str
        Fingerprint types to screen.
    run_dir : str or Path
        Directory to write artifacts into. Created if absent.
    fp_size : int
        Fingerprint bit size for the types that take one.
    top_n : int
        Number of screened fingerprints to keep as ensemble members.
    test_ratio : float
        Fraction held out for the final test evaluation.
    split_strategy : str
        ``"random"`` or ``"scaffold"`` for the holdout split.
    cv_split_strategy : str
        Cross-validation strategy used inside the screening studies. Callers
        should pass an already-resolved strategy (see
        ``nfml.train.workflow._resolve_cv_strategy``).
    n_splits, n_repeats, n_trials : int
        Screening budget: folds, repeats, and Optuna trials per fingerprint.
    early_stopping_rounds : int, optional
        XGBoost early stopping rounds.
    class_weight : str, float, or None
        Class imbalance handling (classification only).
    seed : int
        Random seed.
    use_3d : bool
        Whether the fingerprints require 3D conformers.
    database_source, transition, prop_col : str, optional
        Provenance, recorded in ``training_metadata.json``.

    Returns
    -------
    dict
        Keys: ``ensemble_members``, ``per_member_metrics``,
        ``ensemble_metrics``, ``run_dir``, ``n_trainval``, ``n_test``.
    """
    import json
    from datetime import datetime

    import torch

    from nfml.data.fingerprints import compute_fingerprints, validate_smiles
    from nfml.data.splitting import random_split, scaffold_split, stratify_labels
    from nfml.predict.inference import predict_ensemble

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    targets = np.asarray(targets, dtype=np.float32)

    # --- Split off the held-out test set -----------------------------------
    indices = list(range(len(smiles_list)))
    train_ratio = 1.0 - test_ratio
    # Classification stratifies the holdout split on the label; regression
    # splits without labels, matching the published runs.
    split_labels = (
        stratify_labels(targets, task_type)
        if task_type == "classification"
        else None
    )

    splitter = scaffold_split if split_strategy == "scaffold" else random_split
    split_kwargs = {"ratios": (train_ratio, 0.0, test_ratio), "seed": seed}
    if split_labels is not None:
        split_kwargs["labels"] = split_labels
    if split_strategy == "scaffold":
        trainval_idx, _, test_idx = splitter(indices, smiles_list, **split_kwargs)
    else:
        trainval_idx, _, test_idx = splitter(indices, **split_kwargs)

    trainval_smiles = [smiles_list[i] for i in trainval_idx]
    test_smiles = [smiles_list[i] for i in test_idx]
    trainval_targets = targets[trainval_idx]
    test_targets = targets[test_idx]

    test_valid = np.asarray(validate_smiles(test_smiles), dtype=bool)
    if not test_valid.all():
        logger.warning(
            "Dropping %d test SMILES that fail to parse; evaluating on %d.",
            int((~test_valid).sum()), int(test_valid.sum()),
        )
        test_smiles = [s for s, v in zip(test_smiles, test_valid) if v]
        test_targets = test_targets[test_valid]

    logger.info(
        "Data split: train+val=%d, test=%d (ratio=%.2f)",
        len(trainval_idx), len(test_idx), test_ratio,
    )

    # --- Screen fingerprints and train the ensemble ------------------------
    logger.info(
        "Per-FP Optuna screening: %d candidates, %d trials each, "
        "%d-fold %s CV%s, keeping top %d",
        len(candidate_fp_types), n_trials, n_splits, cv_split_strategy,
        f" x{n_repeats} repeats" if n_repeats > 1 else "", top_n,
    )
    ensemble_members = train_xgboost_fingerprint_ensemble(
        smiles_list=trainval_smiles,
        targets=trainval_targets,
        task_type=task_type,
        fp_types=candidate_fp_types,
        fp_size=fp_size,
        n_splits=n_splits,
        n_repeats=n_repeats,
        split_strategy=cv_split_strategy,
        early_stopping_rounds=early_stopping_rounds,
        class_weight=class_weight,
        seed=seed,
        output_dir=run_dir,
        use_3d=use_3d,
        per_fp_tuning=True,
        n_trials=n_trials,
        top_n=top_n,
    )
    logger.info(
        "Ensemble trained: %d members from %d candidates",
        len(ensemble_members), len(candidate_fp_types),
    )

    # --- Evaluate each member on the holdout -------------------------------
    per_member_metrics: Dict[str, Dict[str, float]] = {}
    for member in ensemble_members:
        fp_type = member["fp_type"]
        fp_dict = compute_fingerprints(
            test_smiles, fp_type=fp_type, fp_size=fp_size, use_3d=use_3d,
        )
        # A 3D type can fail for every test molecule and be dropped from the
        # dict. That must not throw away a training run that already
        # succeeded — record the member as unevaluated and carry on.
        if fp_type not in fp_dict:
            logger.warning(
                "Fingerprint '%s' could not be computed for any holdout "
                "molecule; skipping this member's test metrics.", fp_type,
            )
            continue
        test_fp = np.nan_to_num(fp_dict[fp_type], nan=0.0)
        per_member_metrics[fp_type] = evaluate_xgboost_holdout(
            model=member["model"],
            fingerprints=test_fp,
            targets=test_targets,
            task_type=task_type,
            scaler=member["scaler"],
        )
        logger.info("  %s (rank %d): %s", fp_type, member["screening_rank"],
                    per_member_metrics[fp_type])

    # --- Evaluate the whole ensemble ---------------------------------------
    device = torch.device("cpu")
    n_members = len(ensemble_members)
    ensemble_metrics: Dict[str, Any] = {}

    if task_type == "classification":
        models_list = [m["model"] for m in ensemble_members]
        votes, all_preds = predict_ensemble(
            models=models_list, smiles_list=test_smiles, device=device,
            task_type=task_type, scaler=None, aggregation="voting",
            positive_value=1.0, return_all=True,
        )
        mean_probs = np.nanmean(all_preds, axis=0).flatten()
        vote_preds = (votes.flatten() >= np.ceil(n_members / 2)).astype(float)
        ensemble_metrics["voting"] = classification_metrics(
            test_targets, vote_preds, y_prob=mean_probs
        )
        mean_preds = (mean_probs >= 0.5).astype(float)
        ensemble_metrics["mean_probability"] = classification_metrics(
            test_targets, mean_preds, y_prob=mean_probs
        )
        primary_preds, probabilities = vote_preds, mean_probs
    else:
        models_list = [
            {"model": m["model"], "scaler": m["scaler"]} for m in ensemble_members
        ]
        mean_vals, all_preds = predict_ensemble(
            models=models_list, smiles_list=test_smiles, device=device,
            task_type=task_type, aggregation="mean", return_all=True,
        )
        ensemble_metrics["mean"] = regression_metrics(
            test_targets, mean_vals.flatten()
        )
        median_vals = predict_ensemble(
            models=models_list, smiles_list=test_smiles, device=device,
            task_type=task_type, aggregation="median",
        )
        ensemble_metrics["median"] = regression_metrics(
            test_targets, median_vals.flatten()
        )
        ensemble_metrics["mean_uncertainty"] = float(
            np.mean(np.nanstd(all_preds, axis=0).flatten())
        )
        primary_preds, probabilities = mean_vals.flatten(), None

    logger.info("Ensemble metrics: %s", ensemble_metrics)

    # --- Save artifacts ----------------------------------------------------
    fp_order = [m["fp_type"] for m in ensemble_members]

    test_pred_data: Dict[str, Any] = {
        "task_type": task_type,
        "n_samples": len(test_targets),
        "actuals": test_targets.tolist(),
        "predictions": primary_preds.tolist(),
        "smiles": test_smiles,
        "per_member_predictions": all_preds.squeeze(-1).tolist(),
    }
    if probabilities is not None:
        test_pred_data["probabilities"] = probabilities.tolist()

    per_model_metrics_list = [
        {f"test_{k}": float(v) for k, v in per_member_metrics[fp].items()}
        for fp in fp_order
    ]

    artifacts = {
        "test_predictions.json": test_pred_data,
        "ensemble_test_metrics.json": {
            **{
                k: ({kk: float(vv) for kk, vv in v.items()}
                    if isinstance(v, dict) else v)
                for k, v in ensemble_metrics.items()
            },
            "per_member": {
                fp: {k: float(v) for k, v in m.items()}
                for fp, m in per_member_metrics.items()
            },
            "n_members": n_members,
            "ensemble_fp_types": fp_order,
        },
        "per_model_metrics.json": per_model_metrics_list,
        "ensemble_summary.json": _ensemble_summary(per_model_metrics_list),
        "best_params.json": {
            m["fp_type"]: {k: _jsonable(v) for k, v in m["best_params"].items()}
            for m in ensemble_members
        },
        "screening_results.json": {
            m["fp_type"]: {
                "rank": m["screening_rank"],
                "screening_metric": m["screening_metric"],
                "best_params": {
                    k: _jsonable(v) for k, v in m["best_params"].items()
                },
            }
            for m in ensemble_members
        },
        "training_smiles.json": trainval_smiles,
        "training_metadata.json": {
            "workflow": "xgboost_per_fp_tuned_ensemble",
            "task_type": task_type,
            "ensemble_fp_types": fp_order,
            "n_ensemble_members": n_members,
            "candidate_fp_types": candidate_fp_types,
            "n_candidates": len(candidate_fp_types),
            "top_n": top_n,
            "fp_size": fp_size,
            "n_trials_per_fp": n_trials,
            "n_splits": n_splits,
            "split_strategy": split_strategy,
            "cv_split_strategy": cv_split_strategy,
            "n_repeats": n_repeats,
            "early_stopping_rounds": early_stopping_rounds,
            "class_weight": class_weight,
            "n_trainval": len(trainval_idx),
            "n_test": len(test_idx),
            "database_source": database_source,
            "transition": transition,
            "prop_col": prop_col,
            "timestamp": datetime.now().isoformat(),
        },
    }
    for name, payload in artifacts.items():
        with open(run_dir / name, "w") as f:
            json.dump(payload, f, indent=2)

    logger.info("Artifacts saved to %s", run_dir)

    return {
        "ensemble_members": ensemble_members,
        "per_member_metrics": per_member_metrics,
        "ensemble_metrics": ensemble_metrics,
        "run_dir": run_dir,
        "n_trainval": len(trainval_idx),
        "n_test": len(test_idx),
    }
