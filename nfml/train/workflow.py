"""End-to-end training workflows for GNN and VAE models.

Wraps the full workflow — test set holdout, Optuna hyperparameter search
with k-fold CV, final model retraining, holdout evaluation, and artifact
saving — into single function calls.
"""

import json
import logging
import random
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Type, Union

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

_REPEATED_UPGRADE = {
    "kfold": "repeated_kfold",
    "stratified": "repeated_stratified",
}


def _resolve_cv_strategy(cv_split_strategy: str, n_repeats: int) -> str:
    """Auto-upgrade split strategy when n_repeats > 1.

    If the user requests multiple repeats but chose a non-repeated
    strategy, upgrade it to the repeated variant so that ``n_repeats``
    actually takes effect.

    Parameters
    ----------
    cv_split_strategy : str
        Requested split strategy.
    n_repeats : int
        Number of k-fold repetitions.

    Returns
    -------
    str
        Possibly upgraded split strategy.
    """
    if cv_split_strategy in ("scaffold", "scaffold_kfold"):
        if n_repeats > 1:
            logger.warning(
                "n_repeats=%d requested with scaffold splitting, but "
                "scaffold k-fold does not support repeats. Proceeding "
                "with single-pass scaffold k-fold.",
                n_repeats,
            )
        return "scaffold"
    if n_repeats > 1 and cv_split_strategy in _REPEATED_UPGRADE:
        upgraded = _REPEATED_UPGRADE[cv_split_strategy]
        logger.info(
            "n_repeats=%d: upgrading cv_split_strategy '%s' -> '%s'",
            n_repeats, cv_split_strategy, upgraded,
        )
        return upgraded
    return cv_split_strategy


@dataclass
class WorkflowResult:
    """Container for the outputs of a full training workflow run.

    Attributes
    ----------
    study : Any
        The completed Optuna study (``optuna.Study``).
    best_config : Any
        Best model configuration (``GNNConfig`` or ``VAEConfig``).
    final_model : nn.Module
        The final model trained on the full train+val set. When
        ``n_ensemble > 1``, this is the first ensemble member.
    test_metrics : dict
        Metrics from the held-out test evaluation. When ``n_ensemble > 1``,
        these are the ensemble-aggregated metrics.
    cv_results : dict
        Per-fold cross-validation results from the best Optuna trial's
        final evaluation (as returned by ``train_kfold``).
    scaler : Any or None
        Fitted ``StandardScaler`` for regression tasks, ``None`` for
        classification.
    save_dir : Path
        Directory where model artifacts were saved.
    ensemble_models : list of nn.Module or None
        All ensemble member models when ``n_ensemble > 1``, ``None``
        otherwise.
    per_model_metrics : list of dict or None
        Per-model holdout test metrics when ``n_ensemble > 1``, ``None``
        otherwise.
    """

    study: Any
    best_config: Any
    final_model: Any
    test_metrics: Dict[str, float]
    cv_results: Dict[str, Any] = field(default_factory=dict)
    scaler: Any = None
    save_dir: Path = Path(".")
    ensemble_models: Optional[List[nn.Module]] = None
    per_model_metrics: Optional[List[Dict[str, float]]] = None


def _model_tag(model_class: type) -> str:
    """Extract a short architecture tag from a model class name.

    Strips common suffixes (``Model``, ``Classifier``, ``Predictor``)
    to yield a concise tag for run directory naming.

    Examples: ``GATModel`` → ``"GAT"``, ``GCNClassifier`` → ``"GCN"``,
    ``TransformerModel`` → ``"Transformer"``, ``VAE`` → ``"VAE"``.
    """
    name = model_class.__name__
    for suffix in ("Model", "Classifier", "Predictor"):
        if name.endswith(suffix) and name != suffix:
            return name[: -len(suffix)]
    return name


def _create_run_dir(
    output_dir: Optional[Path] = None,
    database_source: Optional[str] = None,
    transition: Optional[str] = None,
    task_type: Optional[str] = None,
    model_tag: Optional[str] = None,
    split_strategy: Optional[str] = None,
    prop: Optional[str] = None,
) -> Path:
    """Create a descriptively named run directory.

    When *output_dir* is not given, the directory is created under
    ``runs/`` with a name combining the dataset, target property,
    transition, model architecture, task type, split strategy, and a
    timestamp for uniqueness.

    Parameters
    ----------
    output_dir : Path, optional
        Explicit output directory.  If ``None``, a descriptive
        directory is created under ``runs/``.
    database_source : str, optional
        Path or name of the source dataset.  The file stem is used
        (e.g. ``"data/lc_db.xlsx"`` → ``"lc_db"``).
    transition : str, optional
        Phase transition label (e.g. ``"N"``, ``"NF"``).
    task_type : str, optional
        ``"classification"``, ``"regression"``, or ``"vae"``.
    model_tag : str, optional
        Short model architecture identifier (e.g. ``"GAT"``,
        ``"XGBoost"``).
    split_strategy : str, optional
        Test-set split strategy (e.g. ``"random"``, ``"scaffold"``).
    prop : str, optional
        Target property column name from the source spreadsheet
        (e.g. ``"del_e"``, ``"del_n"``). Included in the directory
        name to disambiguate runs that differ only in target property.

    Returns
    -------
    Path
        The created directory path.
    """
    if output_dir is not None:
        run_dir = Path(output_dir)
    else:
        dataset_name = Path(database_source).stem if database_source else "unknown"
        trans = transition if transition else "unknown"
        task = task_type if task_type else "unknown"
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        parts = [dataset_name]
        if prop:
            parts.append(prop)
        parts.append(trans)
        if model_tag:
            parts.append(model_tag)
        parts.append(task)
        if split_strategy:
            parts.append(split_strategy)
        parts.append(timestamp)
        run_dir = Path("runs") / "_".join(parts)
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


class _NumpySafeEncoder(json.JSONEncoder):
    """JSON encoder that converts numpy types to Python builtins."""

    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def _save_json(data: dict, path: Path) -> None:
    """Write a dictionary to a JSON file."""
    with open(path, "w") as f:
        json.dump(data, f, indent=2, cls=_NumpySafeEncoder)


def _compute_ensemble_summary(
    per_model_metrics: List[Dict[str, float]],
) -> Dict[str, float]:
    """Compute mean and std of per-model test metrics.

    Parameters
    ----------
    per_model_metrics : list of dict
        One metric dict per ensemble member.

    Returns
    -------
    dict
        Flat dict with ``{metric}_mean`` and ``{metric}_std`` keys.
    """
    summary: Dict[str, float] = {}
    keys = per_model_metrics[0].keys()
    for key in keys:
        values = [m[key] for m in per_model_metrics]
        summary[f"{key}_mean"] = float(np.mean(values))
        summary[f"{key}_std"] = float(np.std(values))
    return summary


def _collect_ensemble_predictions(
    models: List[nn.Module],
    test_loader,
    device: torch.device,
) -> np.ndarray:
    """Collect raw predictions from each model on a test loader.

    Parameters
    ----------
    models : list of nn.Module
        Ensemble member models.
    test_loader : DataLoader
        Pre-built test DataLoader of PyG ``Data`` objects.
    device : torch.device
        Device for inference.

    Returns
    -------
    np.ndarray
        Array of shape ``(n_models, n_samples, 1)``.
    """
    all_preds = []
    for model in models:
        model.eval()
        preds = []
        with torch.no_grad():
            for batch in test_loader:
                batch = batch.to(device)
                pred = model(
                    batch.x, batch.edge_index, batch.batch
                ).cpu().numpy()
                preds.append(pred.reshape(-1, 1))
        all_preds.append(np.concatenate(preds, axis=0))
    return np.array(all_preds)


def _set_seeds(seed: int) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_full_workflow(
    model_class: Type[nn.Module],
    data_list: list,
    task_type: str,
    loss_fn: nn.Module,
    x_dim: int,
    test_ratio: float = 0.1,
    split_strategy: str = "random",
    smiles_list: Optional[List[str]] = None,
    seed: int = 42,
    n_trials: int = 50,
    n_splits: int = 5,
    epochs_search: int = 50,
    epochs_final: int = 100,
    cv_split_strategy: str = "stratified",
    n_repeats: int = 1,
    device: Optional[torch.device] = None,
    search_space: Optional[Dict[str, Any]] = None,
    output_dir: Optional[Path] = None,
    early_stopping_patience: Optional[int] = None,
    early_stopping_metric: Optional[str] = None,
    database_source: Optional[str] = None,
    transition: Optional[str] = None,
    prop_col: Optional[str] = None,
    class_weight: Optional[Union[str, float]] = None,
    n_ensemble: int = 1,
    n_bins: int = 3,
    stratify_split: bool = False,
) -> WorkflowResult:
    """Run the full GNN training workflow with test set evaluation.

    Orchestrates: test set holdout → Optuna HP search with k-fold CV →
    final model retraining on train+val → holdout test evaluation →
    artifact saving.

    The test set is split off **before** any training and is only
    evaluated once at the end.

    When ``n_ensemble > 1``, trains N independent models with different
    random seeds using the same best hyperparameters. Reports per-model
    metrics, ensemble-aggregated metrics, and ensemble summary
    statistics (mean ± std).

    Parameters
    ----------
    model_class : type
        GNN model class (e.g. ``GATModel``, ``GCNModel``).
    data_list : list of Data
        Full graph dataset with ``.prop`` attributes.
    task_type : str
        ``"classification"`` or ``"regression"``.
    loss_fn : nn.Module
        Loss function (e.g. ``BCELoss`` or ``MSELoss``).
    x_dim : int
        Input node feature dimension.
    test_ratio : float
        Fraction of data to hold out for testing.
    split_strategy : str
        How to split off the test set: ``"random"`` or ``"scaffold"``.
        Scaffold splitting requires ``smiles_list``.
    smiles_list : list of str, optional
        SMILES strings for each element in ``data_list``. Required when
        ``split_strategy="scaffold"``.
    seed : int
        Random seed for splitting and reproducibility.
    n_trials : int
        Number of Optuna trials.
    n_splits : int
        Number of cross-validation folds.
    epochs_search : int
        Training epochs per fold during HP search.
    epochs_final : int
        Training epochs for the final model.
    cv_split_strategy : str
        Splitting strategy for inner k-fold CV (e.g. ``"stratified"``,
        ``"kfold"``). Defaults to ``"stratified"`` which preserves class
        balance in classification tasks. When ``n_repeats > 1``, non-
        repeated strategies are automatically upgraded to their repeated
        variants.
    n_repeats : int
        Number of k-fold repetitions. Values greater than 1 enable
        repeated k-fold cross-validation for better variance estimation
        over validation sets.
    device : torch.device, optional
        Device. Defaults to CUDA if available, else CPU.
    search_space : dict, optional
        Custom Optuna search space overrides.
    output_dir : Path, optional
        Explicit output directory. Defaults to ``runs/<timestamp>/``.
    early_stopping_patience : int, optional
        Number of epochs with no improvement before stopping a fold
        early during HP search. ``None`` disables early stopping.
    early_stopping_metric : str, optional
        Validation metric to monitor for early stopping. Defaults to
        ``"val_loss"``. For classification: ``"val_accuracy"``,
        ``"val_auroc"``, etc. For regression: ``"val_rmse"``,
        ``"val_mae"``, ``"val_r2"``.
    database_source : str, optional
        Path to the training data file, for provenance tracking.
    transition : str, optional
        Phase transition label (e.g. ``"N"``, ``"I"``, ``"SmA"``).
    prop_col : str, optional
        Property column name from the source spreadsheet.
    class_weight : str, float, or None
        Strategy for handling class imbalance (classification only).
        See :func:`~nfml.train.kfold.train_kfold` for details.
    n_ensemble : int
        Number of models to train in the ensemble. When ``1`` (default),
        trains a single model as before. When ``> 1``, trains N models
        with seeds ``seed, seed+1, ..., seed+N-1`` and reports ensemble
        metrics.

    Returns
    -------
    WorkflowResult
        Container with study, config, model, test metrics, and save path.
        When ``n_ensemble > 1``, also includes ``ensemble_models`` and
        ``per_model_metrics``.

    Raises
    ------
    ValueError
        If ``split_strategy="scaffold"`` and ``smiles_list`` is not
        provided, or if ``task_type`` is invalid.
    """
    from nfml.data.splitting import random_split, scaffold_split, stratify_labels
    from nfml.train.kfold import (
        compute_epochs_from_stopped,
        evaluate_holdout,
        train_final_model,
    )
    from nfml.train.optuna import best_params_to_config, run_study
    from nfml.utils.io import save_model_bundle
    from torch_geometric.loader import DataLoader

    # --- Validate inputs ---
    if task_type not in ("classification", "regression"):
        raise ValueError(
            f"task_type must be 'classification' or 'regression', "
            f"got {task_type!r}"
        )
    if (split_strategy in ("scaffold", "scaffold_kfold")
            or cv_split_strategy in ("scaffold", "scaffold_kfold")) \
            and smiles_list is None:
        raise ValueError(
            "smiles_list is required for scaffold splitting"
        )

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- Create output directory ---
    run_dir = _create_run_dir(
        output_dir,
        database_source=database_source,
        transition=transition,
        task_type=task_type,
        model_tag=_model_tag(model_class),
        split_strategy=split_strategy,
        prop=prop_col,
    )
    logger.info("Workflow output directory: %s", run_dir)

    # --- Split off held-out test set ---
    train_ratio = 1.0 - test_ratio
    raw_targets = np.array([float(d.prop) for d in data_list])
    split_labels = stratify_labels(
        raw_targets, task_type, n_bins=n_bins,
    )
    if split_strategy in ("scaffold", "scaffold_kfold"):
        aligned_smiles = [d.smiles for d in data_list]
        trainval_idx, _, test_idx = scaffold_split(
            data_list, aligned_smiles, ratios=(train_ratio, 0.0, test_ratio),
            seed=seed, labels=split_labels if stratify_split else None,
        )
    else:
        trainval_idx, _, test_idx = random_split(
            data_list, ratios=(train_ratio, 0.0, test_ratio), seed=seed,
            labels=split_labels,
        )

    trainval_data = [data_list[i] for i in trainval_idx]
    test_data = [data_list[i] for i in test_idx]
    trainval_smiles = [d.smiles for d in trainval_data]

    if not trainval_data:
        raise ValueError(
            "Empty train+val set after splitting. "
            "Check data size and split parameters."
        )
    if not test_data:
        raise ValueError(
            "Empty test set after splitting. "
            "Check data size and split parameters."
        )

    logger.info(
        "Data split: train+val=%d, test=%d (ratio=%.2f)",
        len(trainval_data), len(test_data), test_ratio,
    )

    # --- Resolve CV strategy for repeated k-fold ---
    cv_split_strategy = _resolve_cv_strategy(cv_split_strategy, n_repeats)

    # --- Optuna hyperparameter search on train+val only ---
    repeats_info = f" x{n_repeats} repeats" if n_repeats > 1 else ""
    logger.info(
        "Starting Optuna HP search: %d trials, %d-fold %s CV%s, "
        "%d epochs/fold",
        n_trials, n_splits, cv_split_strategy, repeats_info, epochs_search,
    )

    study = run_study(
        model_class=model_class,
        data_list=trainval_data,
        task_type=task_type,
        loss_fn=loss_fn,
        x_dim=x_dim,
        n_trials=n_trials,
        n_splits=n_splits,
        epochs=epochs_search,
        device=device,
        split_strategy=cv_split_strategy,
        search_space=search_space,
        early_stopping_patience=early_stopping_patience,
        early_stopping_metric=early_stopping_metric,
        n_repeats=n_repeats,
        class_weight=class_weight,
        smiles_list=trainval_smiles,
        seed=seed,
        n_bins=n_bins,
    )

    best_params = study.best_trial.params
    logger.info("Best trial #%d: %s", study.best_trial.number, best_params)

    # --- Convert best params to config ---
    best_config = best_params_to_config(
        study,
        model_class_name=model_class.__name__,
        x_dim=x_dim,
        task_type=task_type,
    )

    # --- Compute final epoch count from CV stopping behaviour ---
    stopped_epochs = study.best_trial.user_attrs.get("stopped_epochs", [])
    if stopped_epochs and early_stopping_patience is not None:
        epochs_final_actual = compute_epochs_from_stopped(
            stopped_epochs, buffer=1.1, max_epochs=epochs_final,
        )
        logger.info(
            "Final epoch count from CV stopped epochs %s -> %d "
            "(buffer=1.1, cap=%d)",
            stopped_epochs, epochs_final_actual, epochs_final,
        )
    else:
        epochs_final_actual = epochs_final

    # --- Train final model(s) on full train+val set ---
    def _make_gnn_model() -> nn.Module:
        return model_class(
            x_dim=best_config.x_dim,
            h_dim=best_config.h_dim,
            n_conv_blocks=best_config.n_conv_blocks,
            dropout=best_config.dropout,
            task_type=best_config.task_type,
            **best_config.extra_kwargs,
        ).to(device)

    def _train_gnn_member(model_i: nn.Module) -> "StandardScaler":
        return train_final_model(
            model=model_i,
            data_list=trainval_data,
            task_type=task_type,
            loss_fn=loss_fn,
            lr=best_params["lr"],
            epochs=epochs_final_actual,
            batch_size=best_params["batch_size"],
            device=device,
            class_weight=class_weight,
        )

    def _scale_test_targets(scaler_obj):
        if task_type == "regression" and scaler_obj is not None:
            for graph in test_data:
                val = (
                    graph.prop.item()
                    if isinstance(graph.prop, torch.Tensor)
                    else float(graph.prop)
                )
                graph.norm_prop = torch.tensor(
                    scaler_obj.transform([[val]])[0][0],
                    dtype=torch.float32,
                ).reshape(-1, 1)

    if n_ensemble <= 1:
        # --- Single-model path (original behaviour) ---
        logger.info(
            "Training final model on %d molecules for %d epochs",
            len(trainval_data), epochs_final_actual,
        )

        final_model = _make_gnn_model()
        scaler = _train_gnn_member(final_model)
        _scale_test_targets(scaler)

        test_loader = DataLoader(
            test_data, batch_size=best_params["batch_size"], shuffle=False,
        )
        test_metrics = evaluate_holdout(
            model=final_model,
            test_loader=test_loader,
            task_type=task_type,
            loss_fn=loss_fn,
            device=device,
            scaler=scaler,
        )
        logger.info("Holdout test results: %s", test_metrics)

        model_name = f"{model_class.__name__}_{task_type}"
        save_model_bundle(
            model=final_model,
            target_dir=str(run_dir),
            model_name=model_name,
            config=best_config,
            scaler=scaler,
            training_smiles=trainval_smiles,
        )

        # Save test predictions
        raw_preds = _collect_ensemble_predictions(
            [final_model], test_loader, device,
        )  # shape (1, n_samples, 1)
        test_targets = np.array([float(d.prop) for d in test_data])
        test_smiles = [d.smiles for d in test_data]
        test_pred_data: Dict[str, Any] = {
            "task_type": task_type,
            "n_samples": len(test_targets),
            "actuals": test_targets.tolist(),
            "smiles": test_smiles,
        }
        preds_flat = raw_preds[0].flatten()
        if task_type == "classification":
            test_pred_data["predictions"] = np.round(preds_flat).tolist()
            test_pred_data["probabilities"] = preds_flat.tolist()
        else:
            if scaler is not None:
                preds_flat = scaler.inverse_transform(
                    preds_flat.reshape(-1, 1)
                ).flatten()
            test_pred_data["predictions"] = preds_flat.tolist()
        _save_json(test_pred_data, run_dir / "test_predictions.json")

        ensemble_models = None
        per_model_metrics_list = None

    else:
        # --- Ensemble training path ---
        from nfml.train.metrics import (
            classification_metrics,
            regression_metrics,
        )

        logger.info(
            "Training ensemble of %d models on %d molecules for %d epochs",
            n_ensemble, len(trainval_data), epochs_final_actual,
        )

        ensemble_models = []
        per_model_metrics_list = []
        scaler = None

        for i in range(n_ensemble):
            member_seed = seed + i
            _set_seeds(member_seed)

            logger.info(
                "Training ensemble member %d/%d (seed=%d)",
                i + 1, n_ensemble, member_seed,
            )

            model_i = _make_gnn_model()
            member_scaler = _train_gnn_member(model_i)

            # Use scaler from first member (identical for all)
            if i == 0:
                scaler = member_scaler
                _scale_test_targets(scaler)
                test_loader = DataLoader(
                    test_data,
                    batch_size=best_params["batch_size"],
                    shuffle=False,
                )

            member_metrics = evaluate_holdout(
                model=model_i,
                test_loader=test_loader,
                task_type=task_type,
                loss_fn=loss_fn,
                device=device,
                scaler=scaler,
            )
            per_model_metrics_list.append(member_metrics)
            logger.info("Member %d test metrics: %s", i + 1, member_metrics)

            save_model_bundle(
                model=model_i,
                target_dir=str(run_dir),
                model_name=f"ensemble_member_{i}",
                config=best_config,
                scaler=scaler,
                training_smiles=trainval_smiles,
            )

            ensemble_models.append(model_i)

        # Ensemble-aggregated evaluation
        all_preds = _collect_ensemble_predictions(
            ensemble_models, test_loader, device,
        )
        if task_type == "classification":
            agg_preds = np.round(np.mean(all_preds, axis=0))
        else:
            agg_preds = np.mean(all_preds, axis=0)
            if scaler is not None:
                agg_preds = scaler.inverse_transform(agg_preds)

        test_targets = np.array([float(d.prop) for d in test_data])
        if task_type == "classification":
            ens_metrics = classification_metrics(
                test_targets, agg_preds.flatten()
            )
        else:
            ens_metrics = regression_metrics(
                test_targets, agg_preds.flatten()
            )
        test_metrics = {f"test_{k}": v for k, v in ens_metrics.items()}
        logger.info("Ensemble-aggregated test metrics: %s", test_metrics)

        # Save ensemble artifacts
        _save_json(per_model_metrics_list, run_dir / "per_model_metrics.json")
        ensemble_summary = _compute_ensemble_summary(per_model_metrics_list)
        _save_json(ensemble_summary, run_dir / "ensemble_summary.json")
        logger.info("Ensemble summary: %s", ensemble_summary)

        # Save test predictions (ensemble)
        test_smiles = [d.smiles for d in test_data]
        test_pred_data: Dict[str, Any] = {
            "task_type": task_type,
            "n_samples": len(test_targets),
            "actuals": test_targets.tolist(),
            "smiles": test_smiles,
        }
        if task_type == "classification":
            mean_probs = np.mean(all_preds, axis=0).flatten()
            test_pred_data["predictions"] = agg_preds.flatten().tolist()
            test_pred_data["probabilities"] = mean_probs.tolist()
            test_pred_data["per_member_predictions"] = (
                all_preds.squeeze(-1).tolist()
            )
        else:
            # Inverse-transform per-member predictions for storage
            member_preds_original = []
            for mp in all_preds:
                if scaler is not None:
                    mp_inv = scaler.inverse_transform(mp).flatten()
                else:
                    mp_inv = mp.flatten()
                member_preds_original.append(mp_inv.tolist())
            test_pred_data["predictions"] = agg_preds.flatten().tolist()
            test_pred_data["per_member_predictions"] = member_preds_original
        _save_json(test_pred_data, run_dir / "test_predictions.json")

        final_model = ensemble_models[0]

    _save_json(test_metrics, run_dir / "test_metrics.json")
    _save_json(best_params, run_dir / "best_params.json")

    # --- Save training metadata ---
    training_metadata = {
        "model_class": model_class.__name__,
        "task_type": task_type,
        "x_dim": x_dim,
        "split_strategy": split_strategy,
        "cv_split_strategy": cv_split_strategy,
        "n_repeats": n_repeats,
        "test_ratio": test_ratio,
        "seed": seed,
        "n_trials": n_trials,
        "n_splits": n_splits,
        "epochs_search": epochs_search,
        "epochs_final_requested": epochs_final,
        "epochs_final_actual": epochs_final_actual,
        "best_trial_stopped_epochs": stopped_epochs,
        "n_trainval": len(trainval_data),
        "n_test": len(test_data),
        "early_stopping_patience": early_stopping_patience,
        "early_stopping_metric": early_stopping_metric,
        "class_weight": class_weight,
        "n_ensemble": n_ensemble,
        "database_source": database_source,
        "transition": transition,
        "prop_col": prop_col,
    }
    _save_json(training_metadata, run_dir / "training_metadata.json")

    logger.info("Artifacts saved to %s", run_dir)

    return WorkflowResult(
        study=study,
        best_config=best_config,
        final_model=final_model,
        test_metrics=test_metrics,
        scaler=scaler,
        save_dir=run_dir,
        ensemble_models=ensemble_models,
        per_model_metrics=per_model_metrics_list,
    )


def run_full_vae_workflow(
    model_class: Type[nn.Module],
    data_list: list,
    x_dim: int,
    out_dim: int,
    test_ratio: float = 0.1,
    split_strategy: str = "random",
    seed: int = 42,
    n_trials: int = 50,
    n_splits: int = 5,
    epochs_search: int = 50,
    epochs_final: int = 100,
    cv_split_strategy: str = "kfold",
    n_repeats: int = 1,
    device: Optional[torch.device] = None,
    search_space: Optional[Dict[str, Any]] = None,
    output_dir: Optional[Path] = None,
    early_stopping_patience: Optional[int] = None,
    database_source: Optional[str] = None,
    transition: Optional[str] = None,
    prop_col: Optional[str] = None,
) -> WorkflowResult:
    """Run the full VAE training workflow with test set evaluation.

    Orchestrates: test set holdout → Optuna HP search with k-fold CV →
    final model retraining on train+val → holdout test evaluation →
    artifact saving.

    The VAE is unsupervised, so only reconstruction + KL divergence
    loss is used for optimisation and evaluation.

    Parameters
    ----------
    model_class : type
        VAE model class (e.g. ``VAE``).
    data_list : list of Tensor
        Flattened molecular representations from ``vae_featurise()``.
    x_dim : int
        Flattened input dimension (``out_dim`` from ``vae_featurise``).
    out_dim : int
        Output dimension for VAE loss computation (same as ``x_dim``).
    test_ratio : float
        Fraction of data to hold out for testing.
    split_strategy : str
        Strategy for the test set holdout split (``"random"`` or
        ``"scaffold"``).
    seed : int
        Random seed for splitting.
    n_trials : int
        Number of Optuna trials.
    n_splits : int
        Number of cross-validation folds.
    epochs_search : int
        Training epochs per fold during HP search.
    epochs_final : int
        Training epochs for the final model.
    cv_split_strategy : str
        Splitting strategy for inner k-fold CV. Only ``"kfold"`` and
        ``"repeated_kfold"`` are supported (VAE is unsupervised).
        When ``n_repeats > 1``, ``"kfold"`` is automatically upgraded
        to ``"repeated_kfold"``.
    n_repeats : int
        Number of k-fold repetitions. Values greater than 1 enable
        repeated k-fold cross-validation for better variance estimation
        over validation sets.
    device : torch.device, optional
        Device. Defaults to CUDA if available, else CPU.
    search_space : dict, optional
        Custom Optuna search space overrides.
    output_dir : Path, optional
        Explicit output directory. Defaults to ``runs/<timestamp>/``.
    early_stopping_patience : int, optional
        Number of epochs with no improvement before stopping a fold
        early during HP search. ``None`` disables early stopping.
        VAE early stopping always monitors validation loss.
    database_source : str, optional
        Path to the training data file, for provenance tracking.
    transition : str, optional
        Phase transition label (e.g. ``"N"``, ``"I"``, ``"SmA"``).
    prop_col : str, optional
        Property column name from the source spreadsheet.

    Returns
    -------
    WorkflowResult
        Container with study, config, model, test metrics, and save path.
    """
    from torch.utils.data import DataLoader as TorchDataLoader

    from nfml.data.splitting import random_split
    from nfml.train.kfold import (
        compute_epochs_from_stopped,
        evaluate_vae_holdout,
        train_vae_final_model,
    )
    from nfml.train.optuna import run_vae_study, vae_best_params_to_config
    from nfml.utils.io import save_model_bundle

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- Create output directory ---
    run_dir = _create_run_dir(
        output_dir,
        database_source=database_source,
        transition=transition,
        task_type="vae",
        model_tag=_model_tag(model_class),
        split_strategy=split_strategy,
        prop=prop_col,
    )
    logger.info("Workflow output directory: %s", run_dir)

    # --- Split off held-out test set ---
    train_ratio = 1.0 - test_ratio
    trainval_idx, _, test_idx = random_split(
        data_list, ratios=(train_ratio, 0.0, test_ratio), seed=seed,
    )

    trainval_data = [data_list[i] for i in trainval_idx]
    test_data = [data_list[i] for i in test_idx]

    if not trainval_data:
        raise ValueError(
            "Empty train+val set after splitting. "
            "Check data size and split parameters."
        )
    if not test_data:
        raise ValueError(
            "Empty test set after splitting. "
            "Check data size and split parameters."
        )

    logger.info(
        "Data split: train+val=%d, test=%d (ratio=%.2f)",
        len(trainval_data), len(test_data), test_ratio,
    )

    # --- Resolve CV strategy for repeated k-fold ---
    cv_split_strategy = _resolve_cv_strategy(cv_split_strategy, n_repeats)

    # --- Optuna hyperparameter search on train+val only ---
    repeats_info = f" x{n_repeats} repeats" if n_repeats > 1 else ""
    logger.info(
        "Starting Optuna HP search: %d trials, %d-fold %s CV%s, "
        "%d epochs/fold",
        n_trials, n_splits, cv_split_strategy, repeats_info, epochs_search,
    )

    study = run_vae_study(
        model_class=model_class,
        data_list=trainval_data,
        x_dim=x_dim,
        out_dim=out_dim,
        n_trials=n_trials,
        n_splits=n_splits,
        epochs=epochs_search,
        device=device,
        split_strategy=cv_split_strategy,
        search_space=search_space,
        early_stopping_patience=early_stopping_patience,
        n_repeats=n_repeats,
    )

    best_params = study.best_trial.params
    logger.info("Best trial #%d: %s", study.best_trial.number, best_params)

    # --- Convert best params to config ---
    best_config = vae_best_params_to_config(study, x_dim=x_dim)

    # --- Compute final epoch count from CV stopping behaviour ---
    stopped_epochs = study.best_trial.user_attrs.get("stopped_epochs", [])
    if stopped_epochs and early_stopping_patience is not None:
        epochs_final_actual = compute_epochs_from_stopped(
            stopped_epochs, buffer=1.1, max_epochs=epochs_final,
        )
        logger.info(
            "Final epoch count from CV stopped epochs %s -> %d "
            "(buffer=1.1, cap=%d)",
            stopped_epochs, epochs_final_actual, epochs_final,
        )
    else:
        epochs_final_actual = epochs_final

    # --- Train final model on full train+val set ---
    logger.info(
        "Training final model on %d molecules for %d epochs",
        len(trainval_data), epochs_final_actual,
    )

    final_model = model_class(
        x_dim=best_config.x_dim,
        h_dim1=best_config.h_dim1,
        h_dim2=best_config.h_dim2,
        z_dim=best_config.z_dim,
    ).to(device)

    train_vae_final_model(
        model=final_model,
        data_list=trainval_data,
        out_dim=out_dim,
        lr=best_params["lr"],
        epochs=epochs_final_actual,
        batch_size=best_params["batch_size"],
        device=device,
    )

    # --- Evaluate on held-out test set ---
    test_loader = TorchDataLoader(
        test_data, batch_size=best_params["batch_size"], shuffle=False,
    )
    test_metrics = evaluate_vae_holdout(
        model=final_model,
        test_loader=test_loader,
        device=device,
        out_dim=out_dim,
    )

    logger.info("Holdout test results: %s", test_metrics)

    # --- Save artifacts ---
    vae_model_name = f"{model_class.__name__}_generation"
    save_model_bundle(
        model=final_model,
        target_dir=str(run_dir),
        model_name=vae_model_name,
        config=best_config,
    )

    _save_json(test_metrics, run_dir / "test_metrics.json")
    _save_json(best_params, run_dir / "best_params.json")

    # --- Save training metadata ---
    training_metadata = {
        "model_class": model_class.__name__,
        "task_type": "generation",
        "x_dim": x_dim,
        "out_dim": out_dim,
        "split_strategy": split_strategy,
        "cv_split_strategy": cv_split_strategy,
        "n_repeats": n_repeats,
        "test_ratio": test_ratio,
        "seed": seed,
        "n_trials": n_trials,
        "n_splits": n_splits,
        "epochs_search": epochs_search,
        "epochs_final_requested": epochs_final,
        "epochs_final_actual": epochs_final_actual,
        "best_trial_stopped_epochs": stopped_epochs,
        "n_trainval": len(trainval_data),
        "n_test": len(test_data),
        "early_stopping_patience": early_stopping_patience,
        "database_source": database_source,
        "transition": transition,
        "prop_col": prop_col,
    }
    _save_json(training_metadata, run_dir / "training_metadata.json")

    logger.info("VAE artifacts saved to %s", run_dir)

    return WorkflowResult(
        study=study,
        best_config=best_config,
        final_model=final_model,
        test_metrics=test_metrics,
        save_dir=run_dir,
    )


# ---------------------------------------------------------------------------
# XGBoost workflow
# ---------------------------------------------------------------------------


def run_full_xgboost_workflow(
    smiles_list: List[str],
    targets: np.ndarray,
    task_type: str,
    candidate_fp_types: Optional[List[str]] = None,
    fp_size: int = 2048,
    test_ratio: float = 0.1,
    split_strategy: str = "random",
    seed: int = 42,
    n_trials: int = 100,
    n_splits: int = 5,
    cv_split_strategy: str = "stratified",
    n_repeats: int = 1,
    search_space: Optional[Dict[str, Any]] = None,
    output_dir: Optional[Path] = None,
    early_stopping_rounds: Optional[int] = 50,
    class_weight: Optional[Union[str, float]] = None,
    database_source: Optional[str] = None,
    transition: Optional[str] = None,
    use_3d: bool = False,
    prop_col: Optional[str] = None,
    n_bins: int = 5,
    conformer_cache_path: Optional[Path] = None,
) -> WorkflowResult:
    """Run the full XGBoost training workflow with test set evaluation.

    Orchestrates: test set holdout -> fingerprint cache precomputation ->
    Optuna joint HP + fingerprint search with k-fold CV -> final model
    training on train+val -> holdout test evaluation -> artifact saving.

    The test set is split off **before** any training and is only
    evaluated once at the end. Fingerprint type is searched jointly
    with XGBoost hyperparameters during the Optuna study.

    Parameters
    ----------
    smiles_list : list of str
        SMILES strings for all molecules.
    targets : np.ndarray
        Target array of shape ``(n_samples,)``.
    task_type : str
        ``"classification"`` or ``"regression"``.
    candidate_fp_types : list of str, optional
        Fingerprint types to include in the Optuna search. Defaults to
        ``["ecfp", "maccs", "rdkit", "atom_pair", "topological_torsion",
        "morgan"]``.
    fp_size : int
        Fingerprint bit vector length (for types that support it).
    test_ratio : float
        Fraction of data to hold out for testing.
    split_strategy : str
        How to split off the test set: ``"random"`` or ``"scaffold"``.
    seed : int
        Random seed.
    n_trials : int
        Number of Optuna trials.
    n_splits : int
        Number of cross-validation folds.
    cv_split_strategy : str
        Splitting strategy for inner k-fold CV.
    n_repeats : int
        Number of k-fold repetitions.
    search_space : dict, optional
        Custom Optuna search space overrides.
    output_dir : Path, optional
        Explicit output directory.
    early_stopping_rounds : int, optional
        XGBoost early stopping rounds.
    class_weight : str, float, or None
        Strategy for handling class imbalance (classification only).
    database_source : str, optional
        Path to the training data file, for provenance tracking.
    transition : str, optional
        Phase transition label.
    prop_col : str, optional
        Property column name from the source spreadsheet.
    conformer_cache_path : Path, optional
        Path to a disk-backed conformer cache file for 3D fingerprints.

    Returns
    -------
    WorkflowResult
        Container with study, config, model, test metrics, and save path.

    Raises
    ------
    ValueError
        If inputs are invalid.
    """
    from nfml.data.fingerprints import compute_fingerprints
    from nfml.data.splitting import random_split, scaffold_split, stratify_labels
    from nfml.train.xgboost import (
        evaluate_xgboost_holdout,
        run_xgboost_study,
        train_xgboost_final_model,
        xgboost_best_params_to_config,
    )
    from nfml.utils.io import save_model_bundle

    # --- Validate inputs ---
    if task_type not in ("classification", "regression"):
        raise ValueError(
            f"task_type must be 'classification' or 'regression', "
            f"got {task_type!r}"
        )

    if candidate_fp_types is None:
        candidate_fp_types = [
            "ecfp", "maccs", "rdkit", "atom_pair", "topological_torsion",
        ]

    # --- Create output directory ---
    run_dir = _create_run_dir(
        output_dir,
        database_source=database_source,
        transition=transition,
        task_type=task_type,
        model_tag="XGBoost",
        split_strategy=split_strategy,
        prop=prop_col,
    )
    logger.info("XGBoost workflow output directory: %s", run_dir)

    # --- Split off held-out test set ---
    n_samples = len(smiles_list)
    train_ratio = 1.0 - test_ratio
    dummy = list(range(n_samples))
    split_labels = stratify_labels(
        targets, task_type, n_bins=n_bins,
    )

    if split_strategy in ("scaffold", "scaffold_kfold"):
        trainval_idx, _, test_idx = scaffold_split(
            dummy, smiles_list, ratios=(train_ratio, 0.0, test_ratio),
            seed=seed, labels=split_labels,
        )
    else:
        trainval_idx, _, test_idx = random_split(
            dummy, ratios=(train_ratio, 0.0, test_ratio), seed=seed,
            labels=split_labels,
        )

    trainval_smiles = [smiles_list[i] for i in trainval_idx]
    test_smiles = [smiles_list[i] for i in test_idx]
    trainval_tgt = targets[trainval_idx]
    test_tgt = targets[test_idx]

    logger.info(
        "Data split: train+val=%d, test=%d (ratio=%.2f)",
        len(trainval_idx), len(test_idx), test_ratio,
    )

    # --- Precompute fingerprint cache for all candidate types ---
    logger.info(
        "Precomputing fingerprints for %d types: %s",
        len(candidate_fp_types), candidate_fp_types,
    )
    fp_cache: Dict[str, np.ndarray] = {}
    all_fp_dict, valid_mask = compute_fingerprints(
        trainval_smiles, fp_type=None, fp_size=fp_size, use_3d=use_3d,
        conformer_cache_path=conformer_cache_path,
        return_valid_mask=True,
    )

    # Align trainval_smiles and trainval_tgt with the filtered fingerprint rows.
    valid_mask_arr = np.asarray(valid_mask, dtype=bool)
    if not valid_mask_arr.all():
        n_dropped = int((~valid_mask_arr).sum())
        logger.warning(
            "Dropping %d SMILES that failed to parse; aligning targets "
            "and trainval_smiles to the filtered fingerprint array.",
            n_dropped,
        )
        trainval_smiles = [
            s for s, v in zip(trainval_smiles, valid_mask_arr) if v
        ]
        trainval_tgt = np.asarray(trainval_tgt)[valid_mask_arr]

    for fp_name in candidate_fp_types:
        if fp_name in all_fp_dict:
            arr = all_fp_dict[fp_name]
            # Replace NaNs with zeros for XGBoost compatibility
            fp_cache[fp_name] = np.nan_to_num(arr, nan=0.0)
        else:
            logger.warning(
                "Fingerprint type '%s' not found in computed fingerprints, "
                "skipping", fp_name,
            )

    if not fp_cache:
        raise ValueError(
            "No valid fingerprint types found. Check candidate_fp_types."
        )

    # --- Resolve CV strategy for repeated k-fold ---
    cv_split_strategy = _resolve_cv_strategy(cv_split_strategy, n_repeats)

    # --- Optuna joint HP + fingerprint search on train+val only ---
    repeats_info = f" x{n_repeats} repeats" if n_repeats > 1 else ""
    logger.info(
        "Starting Optuna HP search: %d trials, %d-fold %s CV%s",
        n_trials, n_splits, cv_split_strategy, repeats_info,
    )

    study = run_xgboost_study(
        fp_cache=fp_cache,
        targets=trainval_tgt,
        task_type=task_type,
        n_trials=n_trials,
        n_splits=n_splits,
        split_strategy=cv_split_strategy,
        search_space=search_space,
        early_stopping_rounds=early_stopping_rounds,
        class_weight=class_weight,
        n_repeats=n_repeats,
        seed=seed,
        smiles_list=trainval_smiles,
        n_bins=n_bins,
    )

    best_params = study.best_trial.params
    logger.info("Best trial #%d: %s", study.best_trial.number, best_params)

    # --- Convert best params to config ---
    best_config = xgboost_best_params_to_config(
        study, task_type=task_type, fp_cache=fp_cache,
    )

    # --- Compute final n_estimators from CV stopping behaviour ---
    stopped_epochs = study.best_trial.user_attrs.get("stopped_epochs", [])
    if stopped_epochs and early_stopping_rounds is not None:
        from nfml.train.kfold import compute_epochs_from_stopped

        n_estimators_final = compute_epochs_from_stopped(
            stopped_epochs, buffer=1.1,
            max_epochs=best_config.n_estimators,
        )
        logger.info(
            "Final n_estimators from CV stopped epochs %s -> %d",
            stopped_epochs, n_estimators_final,
        )
    else:
        n_estimators_final = best_config.n_estimators

    # --- Train final model on full train+val set ---
    best_fp_type = best_config.fp_type
    trainval_fp = fp_cache[best_fp_type]

    logger.info(
        "Training final XGBoost model on %d samples (fp=%s, n_est=%d)",
        len(trainval_idx), best_fp_type, n_estimators_final,
    )

    final_model, scaler = train_xgboost_final_model(
        config=best_config,
        fingerprints=trainval_fp,
        targets=trainval_tgt,
        n_estimators=n_estimators_final,
        class_weight=class_weight,
        seed=seed,
    )

    # --- Evaluate on held-out test set ---
    test_fp_dict = compute_fingerprints(
        test_smiles, fp_type=None, fp_size=fp_size, use_3d=use_3d,
        conformer_cache_path=conformer_cache_path,
    )
    test_fp = np.nan_to_num(test_fp_dict[best_fp_type], nan=0.0)

    test_metrics = evaluate_xgboost_holdout(
        model=final_model,
        fingerprints=test_fp,
        targets=test_tgt,
        task_type=task_type,
        scaler=scaler,
    )
    logger.info("Holdout test results: %s", test_metrics)

    # --- Save artifacts ---
    model_name = f"XGBoost_{task_type}"
    save_model_bundle(
        model=final_model,
        target_dir=str(run_dir),
        model_name=model_name,
        config=best_config,
        scaler=scaler,
        training_smiles=trainval_smiles,
    )

    # Save test predictions
    test_pred_data: Dict[str, Any] = {
        "task_type": task_type,
        "n_samples": len(test_tgt),
        "actuals": test_tgt.tolist(),
        "smiles": test_smiles,
    }
    y_pred = final_model.predict(test_fp)
    if task_type == "classification":
        y_prob = final_model.predict_proba(test_fp)[:, 1]
        test_pred_data["predictions"] = y_pred.tolist()
        test_pred_data["probabilities"] = y_prob.tolist()
    else:
        if scaler is not None:
            y_pred = scaler.inverse_transform(
                y_pred.reshape(-1, 1)
            ).flatten()
        test_pred_data["predictions"] = y_pred.tolist()
    _save_json(test_pred_data, run_dir / "test_predictions.json")

    _save_json(test_metrics, run_dir / "test_metrics.json")
    _save_json(best_params, run_dir / "best_params.json")

    training_metadata = {
        "workflow": "xgboost",
        "task_type": task_type,
        "best_fp_type": best_fp_type,
        "candidate_fp_types": candidate_fp_types,
        "fp_size": fp_size,
        "split_strategy": split_strategy,
        "n_trials": n_trials,
        "n_splits": n_splits,
        "cv_split_strategy": cv_split_strategy,
        "n_repeats": n_repeats,
        "early_stopping_rounds": early_stopping_rounds,
        "best_trial_stopped_epochs": stopped_epochs,
        "n_estimators_final": n_estimators_final,
        "n_trainval": len(trainval_idx),
        "n_test": len(test_idx),
        "database_source": database_source,
        "transition": transition,
        "prop_col": prop_col,
        "timestamp": datetime.now().isoformat(),
    }
    _save_json(training_metadata, run_dir / "training_metadata.json")

    logger.info("XGBoost artifacts saved to %s", run_dir)

    return WorkflowResult(
        study=study,
        best_config=best_config,
        final_model=final_model,
        test_metrics=test_metrics,
        scaler=scaler,
        save_dir=run_dir,
    )
