"""
Optuna-based hyperparameter optimisation for GNN and VAE models.

Replaces the grid search in the old ``train.py`` with Bayesian search.
The objective function runs inner k-fold CV with proper per-fold scaling.
"""

import gc
import logging
from typing import Any, Callable, Dict, List, Optional, Type, Union

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

try:
    import optuna
except ImportError:
    optuna = None  # type: ignore[assignment]


def _check_optuna() -> None:
    if optuna is None:
        raise ImportError(
            "Optuna is required for hyperparameter search. "
            "Install it with: pip install optuna"
        )


def create_objective(
    model_class: Type[nn.Module],
    data_list: list,
    task_type: str,
    loss_fn: nn.Module,
    x_dim: int,
    n_splits: int = 5,
    epochs: int = 50,
    device: torch.device = torch.device("cpu"),
    split_strategy: str = "kfold",
    search_space: Optional[Dict[str, Any]] = None,
    early_stopping_patience: Optional[int] = None,
    early_stopping_metric: Optional[str] = None,
    n_repeats: int = 1,
    class_weight: Optional[Union[str, float]] = None,
    smiles_list: Optional[List[str]] = None,
    seed: int = 42,
    n_bins: int = 5,
) -> Callable:
    """
    Create an Optuna objective function for hyperparameter optimisation.

    The returned callable runs inner k-fold CV (with per-fold scaling
    for regression) and returns the mean validation metric.

    Parameters
    ----------
    model_class : type
        GNN model class (e.g. ``GATModel``, ``GCNModel``).
    data_list : list of Data
        Graph dataset with ``.prop`` attributes (unscaled for regression).
    task_type : str
        ``"classification"`` or ``"regression"``.
    loss_fn : nn.Module
        Loss function.
    x_dim : int
        Input feature dimension.
    n_splits : int
        Number of cross-validation folds.
    epochs : int
        Training epochs per fold.
    device : torch.device
        Device.
    split_strategy : str
        One of ``"kfold"``, ``"stratified"``, ``"repeated_kfold"``,
        ``"repeated_stratified"``, ``"scaffold"``.
    search_space : dict, optional
        Custom search space overrides. Keys can include:
        ``n_conv_blocks``, ``h_dim``, ``dropout``, ``lr``, ``batch_size``.
    early_stopping_patience : int, optional
        Number of epochs with no improvement before stopping a fold
        early. ``None`` disables early stopping (default).
    early_stopping_metric : str, optional
        Validation metric to monitor for early stopping. Defaults to
        ``"val_loss"``. See ``train_kfold`` for valid options.
    n_repeats : int
        Number of repetitions for repeated k-fold strategies.
    class_weight : str, float, or None
        Strategy for handling class imbalance (classification only).
        See :func:`~nfml.train.kfold.train_kfold` for details.
    smiles_list : list of str, optional
        SMILES strings for scaffold splitting. Required when
        ``split_strategy="scaffold"``.
    seed : int
        Random seed for splitting reproducibility.

    Returns
    -------
    callable
        Objective function suitable for ``optuna.study.optimize()``.
    """
    _check_optuna()
    from nfml.train.kfold import train_kfold

    defaults = {
        "n_conv_blocks": {"low": 2, "high": 8},
        "h_dim": {"choices": [128, 256, 512, 1024, 2048]},
        "dropout": {"low": 0.05, "high": 0.5},
        "lr": {"low": 1e-4, "high": 5e-3, "log": True},
        "batch_size": {"choices": [16, 32, 64, 128]},
    }

    if search_space:
        defaults.update(search_space)

    def objective(trial: "optuna.Trial") -> float:
        # Sample hyperparameters
        n_conv_blocks = trial.suggest_int(
            "n_conv_blocks", **defaults["n_conv_blocks"]
        )
        h_dim = trial.suggest_categorical("h_dim", defaults["h_dim"]["choices"])
        dropout = trial.suggest_float("dropout", **defaults["dropout"])
        lr = trial.suggest_float("lr", **defaults["lr"])
        batch_size = trial.suggest_categorical(
            "batch_size", defaults["batch_size"]["choices"]
        )

        logger.info(
            "Trial %d: n_conv=%d, h_dim=%d, dropout=%.3f, lr=%.5f, bs=%d",
            trial.number,
            n_conv_blocks,
            h_dim,
            dropout,
            lr,
            batch_size,
        )

        # Instantiate model
        model = model_class(
            x_dim=x_dim,
            h_dim=h_dim,
            n_conv_blocks=n_conv_blocks,
            dropout=dropout,
            task_type=task_type,
        )
        model.to(device)

        # Run k-fold CV
        results = train_kfold(
            model=model,
            data_list=data_list,
            task_type=task_type,
            loss_fn=loss_fn,
            lr=lr,
            epochs=epochs,
            batch_size=batch_size,
            n_splits=n_splits,
            n_repeats=n_repeats,
            split_strategy=split_strategy,
            device=device,
            early_stopping_patience=early_stopping_patience,
            early_stopping_metric=early_stopping_metric,
            class_weight=class_weight,
            smiles_list=smiles_list,
            seed=seed,
            n_bins=n_bins,
        )

        # Store stopped epochs for final training epoch budget
        stopped_epochs = results.get("fold_stopped_epochs", [])
        if stopped_epochs:
            trial.set_user_attr("stopped_epochs", stopped_epochs)

        # Return the metric to optimise
        if task_type == "classification":
            # Optimise validation accuracy (higher is better, negate for minimisation)
            fold_final_accs = results["fold_final_val_accuracy"]
            metric = float(np.mean(fold_final_accs))
            result = -metric  # Optuna minimises by default
        else:
            # Optimise validation RMSE (lower is better)
            fold_final_rmses = results["fold_final_val_rmse"]
            result = float(np.mean(fold_final_rmses))

        # Free GPU memory between trials to prevent fragmentation
        del model, results
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return result

    return objective


def run_study(
    model_class: Type[nn.Module],
    data_list: list,
    task_type: str,
    loss_fn: nn.Module,
    x_dim: int,
    n_trials: int = 50,
    n_splits: int = 5,
    epochs: int = 50,
    device: torch.device = torch.device("cpu"),
    split_strategy: str = "kfold",
    search_space: Optional[Dict[str, Any]] = None,
    study_name: Optional[str] = None,
    storage: Optional[str] = None,
    early_stopping_patience: Optional[int] = None,
    early_stopping_metric: Optional[str] = None,
    n_repeats: int = 1,
    class_weight: Optional[Union[str, float]] = None,
    smiles_list: Optional[List[str]] = None,
    seed: int = 42,
    n_bins: int = 5,
) -> "optuna.Study":
    """
    Run a complete Optuna hyperparameter search.

    Parameters
    ----------
    model_class : type
        GNN model class.
    data_list : list of Data
        Dataset.
    task_type : str
        ``"classification"`` or ``"regression"``.
    loss_fn : nn.Module
        Loss function.
    x_dim : int
        Input feature dimension.
    n_trials : int
        Number of Optuna trials.
    n_splits : int
        CV folds.
    epochs : int
        Epochs per fold.
    device : torch.device
        Device.
    split_strategy : str
        Splitting strategy name.
    search_space : dict, optional
        Custom search space.
    study_name : str, optional
        Name for the study.
    storage : str, optional
        Optuna storage URL (e.g. ``"sqlite:///study.db"``).
    early_stopping_patience : int, optional
        Number of epochs with no improvement before stopping a fold
        early. ``None`` disables early stopping (default).
    early_stopping_metric : str, optional
        Validation metric to monitor for early stopping. Defaults to
        ``"val_loss"``. See ``train_kfold`` for valid options.
    n_repeats : int
        Number of repetitions for repeated k-fold strategies.
    class_weight : str, float, or None
        Strategy for handling class imbalance (classification only).
        See :func:`~nfml.train.kfold.train_kfold` for details.
    smiles_list : list of str, optional
        SMILES strings for scaffold splitting. Required when
        ``split_strategy="scaffold"``.
    seed : int
        Random seed for splitting reproducibility.
    n_bins : int
        Number of quantile bins for stratifying regression targets in
        scaffold splitting (default 5).

    Returns
    -------
    optuna.Study
        The completed study with results.
    """
    _check_optuna()

    objective = create_objective(
        model_class=model_class,
        data_list=data_list,
        task_type=task_type,
        loss_fn=loss_fn,
        x_dim=x_dim,
        n_splits=n_splits,
        epochs=epochs,
        device=device,
        split_strategy=split_strategy,
        search_space=search_space,
        early_stopping_patience=early_stopping_patience,
        early_stopping_metric=early_stopping_metric,
        n_repeats=n_repeats,
        class_weight=class_weight,
        smiles_list=smiles_list,
        seed=seed,
        n_bins=n_bins,
    )

    study = optuna.create_study(
        study_name=study_name or f"{model_class.__name__}_{task_type}",
        direction="minimize",
        storage=storage,
        load_if_exists=True,
    )

    study.optimize(objective, n_trials=n_trials)

    logger.info("Best trial: %s", study.best_trial.params)
    logger.info("Best value: %.4f", study.best_value)

    return study


def best_params_to_config(
    study: "optuna.Study",
    model_class_name: str,
    x_dim: int,
    task_type: str,
) -> "GNNConfig":
    """
    Convert the best Optuna trial parameters to a GNNConfig.

    Parameters
    ----------
    study : optuna.Study
        Completed study.
    model_class_name : str
        Name of the model class (e.g. ``"GATModel"``).
    x_dim : int
        Input feature dimension.
    task_type : str
        ``"classification"`` or ``"regression"``.

    Returns
    -------
    GNNConfig
        Configuration dataclass populated from the best trial.
    """
    _check_optuna()
    from nfml.models.config import GNNConfig

    params = study.best_trial.params
    return GNNConfig(
        architecture=model_class_name,
        x_dim=x_dim,
        h_dim=params["h_dim"],
        n_conv_blocks=params["n_conv_blocks"],
        dropout=params["dropout"],
        task_type=task_type,
    )


# ---------------------------------------------------------------------------
# VAE hyperparameter optimisation
# ---------------------------------------------------------------------------


def create_vae_objective(
    model_class: Type[nn.Module],
    data_list: list,
    x_dim: int,
    out_dim: int,
    n_splits: int = 5,
    epochs: int = 50,
    device: torch.device = torch.device("cpu"),
    split_strategy: str = "kfold",
    search_space: Optional[Dict[str, Any]] = None,
    early_stopping_patience: Optional[int] = None,
    n_repeats: int = 1,
) -> Callable:
    """Create an Optuna objective for VAE hyperparameter optimisation.

    The returned callable runs inner k-fold CV and returns the mean
    validation VAE loss (BCE + KLD).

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
    n_splits : int
        Number of cross-validation folds.
    epochs : int
        Training epochs per fold.
    device : torch.device
        Device.
    split_strategy : str
        One of ``"kfold"``, ``"repeated_kfold"``. Stratified strategies
        are not applicable to unsupervised VAE training.
    search_space : dict, optional
        Custom search space overrides. Keys can include:
        ``h_dim1``, ``h_dim2``, ``z_dim``, ``lr``, ``batch_size``.
    early_stopping_patience : int, optional
        Number of epochs with no improvement before stopping a fold
        early. ``None`` disables early stopping (default). VAE early
        stopping always monitors validation loss.
    n_repeats : int
        Number of repetitions for repeated k-fold strategies.

    Returns
    -------
    callable
        Objective function suitable for ``optuna.study.optimize()``.
    """
    _check_optuna()
    from nfml.train.kfold import train_vae_kfold

    defaults = {
        "h_dim1": {"low": 128, "high": 512, "step": 64},
        "h_dim2": {"low": 64, "high": 256, "step": 64},
        "z_dim": {"low": 32, "high": 256, "step": 32},
        "lr": {"low": 1e-4, "high": 1e-2, "log": True},
        "batch_size": {"choices": [32, 64, 128]},
    }

    if search_space:
        defaults.update(search_space)

    def objective(trial: "optuna.Trial") -> float:
        h_dim1 = trial.suggest_int("h_dim1", **defaults["h_dim1"])
        h_dim2 = trial.suggest_int("h_dim2", **defaults["h_dim2"])
        z_dim = trial.suggest_int("z_dim", **defaults["z_dim"])
        lr = trial.suggest_float("lr", **defaults["lr"])
        batch_size = trial.suggest_categorical(
            "batch_size", defaults["batch_size"]["choices"]
        )

        logger.info(
            "Trial %d: h_dim1=%d, h_dim2=%d, z_dim=%d, lr=%.5f, bs=%d",
            trial.number,
            h_dim1,
            h_dim2,
            z_dim,
            lr,
            batch_size,
        )

        model = model_class(
            x_dim=x_dim,
            h_dim1=h_dim1,
            h_dim2=h_dim2,
            z_dim=z_dim,
        )
        model.to(device)

        results = train_vae_kfold(
            model=model,
            data_list=data_list,
            out_dim=out_dim,
            lr=lr,
            epochs=epochs,
            batch_size=batch_size,
            n_splits=n_splits,
            n_repeats=n_repeats,
            split_strategy=split_strategy,
            device=device,
            early_stopping_patience=early_stopping_patience,
        )

        # Store stopped epochs for final training epoch budget
        stopped_epochs = results.get("fold_stopped_epochs", [])
        if stopped_epochs:
            trial.set_user_attr("stopped_epochs", stopped_epochs)

        fold_final_losses = results["fold_final_val_loss"]
        mean_loss = float(np.mean(fold_final_losses))

        # Free GPU memory between trials to prevent fragmentation
        del model, results
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return mean_loss

    return objective


def run_vae_study(
    model_class: Type[nn.Module],
    data_list: list,
    x_dim: int,
    out_dim: int,
    n_trials: int = 50,
    n_splits: int = 5,
    epochs: int = 50,
    device: torch.device = torch.device("cpu"),
    split_strategy: str = "kfold",
    search_space: Optional[Dict[str, Any]] = None,
    study_name: Optional[str] = None,
    storage: Optional[str] = None,
    early_stopping_patience: Optional[int] = None,
    n_repeats: int = 1,
) -> "optuna.Study":
    """Run a complete Optuna hyperparameter search for VAE models.

    Parameters
    ----------
    model_class : type
        VAE model class.
    data_list : list of Tensor
        Flattened molecular representations.
    x_dim : int
        Flattened input dimension.
    out_dim : int
        Output dimension for VAE loss computation.
    n_trials : int
        Number of Optuna trials.
    n_splits : int
        CV folds.
    epochs : int
        Epochs per fold.
    device : torch.device
        Device.
    split_strategy : str
        Splitting strategy name.
    search_space : dict, optional
        Custom search space.
    study_name : str, optional
        Name for the study.
    storage : str, optional
        Optuna storage URL.
    early_stopping_patience : int, optional
        Number of epochs with no improvement before stopping a fold
        early. ``None`` disables early stopping (default). VAE early
        stopping always monitors validation loss.
    n_repeats : int
        Number of repetitions for repeated k-fold strategies.

    Returns
    -------
    optuna.Study
        The completed study with results.
    """
    _check_optuna()

    objective = create_vae_objective(
        model_class=model_class,
        data_list=data_list,
        x_dim=x_dim,
        out_dim=out_dim,
        n_splits=n_splits,
        epochs=epochs,
        device=device,
        split_strategy=split_strategy,
        search_space=search_space,
        early_stopping_patience=early_stopping_patience,
        n_repeats=n_repeats,
    )

    study = optuna.create_study(
        study_name=study_name or f"{model_class.__name__}_generation",
        direction="minimize",
        storage=storage,
        load_if_exists=True,
    )

    study.optimize(objective, n_trials=n_trials)

    logger.info("Best trial: %s", study.best_trial.params)
    logger.info("Best value: %.4f", study.best_value)

    return study


def vae_best_params_to_config(
    study: "optuna.Study",
    x_dim: int,
) -> "VAEConfig":
    """Convert the best Optuna trial parameters to a VAEConfig.

    Parameters
    ----------
    study : optuna.Study
        Completed study.
    x_dim : int
        Flattened input dimension.

    Returns
    -------
    VAEConfig
        Configuration dataclass populated from the best trial.
    """
    _check_optuna()
    from nfml.models.config import VAEConfig

    params = study.best_trial.params
    return VAEConfig(
        x_dim=x_dim,
        h_dim1=params["h_dim1"],
        h_dim2=params["h_dim2"],
        z_dim=params["z_dim"],
    )
