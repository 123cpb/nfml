"""Training loops, cross-validation, and metric computation."""

from nfml.train.engine import (
    classifier_val_step,
    classifier_train_step,
    predict_batch,
    predictor_val_step,
    predictor_train_step,
    vae_loss,
    vae_val_step,
    vae_train_step,
)
from nfml.train.kfold import evaluate_holdout, train_final_model, train_kfold
from nfml.train.metrics import (
    classification_metrics,
    expected_calibration_error,
    regression_metrics,
)

__all__ = [
    "classifier_val_step",
    "classifier_train_step",
    "classification_metrics",
    "evaluate_holdout",
    "expected_calibration_error",
    "predict_batch",
    "predictor_val_step",
    "predictor_train_step",
    "regression_metrics",
    "train_final_model",
    "train_kfold",
    "vae_loss",
    "vae_val_step",
    "vae_train_step",
    # Optuna (optional)
    "create_objective",
    "run_study",
    "best_params_to_config",
    # Workflow (optional — requires Optuna)
    "WorkflowResult",
    "run_full_workflow",
    "run_full_vae_workflow",
    # XGBoost training
    "train_xgboost_kfold",
    "train_xgboost_final_model",
    "evaluate_xgboost_holdout",
    "create_xgboost_objective",
    "run_xgboost_study",
    "xgboost_best_params_to_config",
    "train_xgboost_fingerprint_ensemble",
    "run_xgboost_ensemble_workflow",
]

# Lazy imports for optional Optuna dependency
_OPTUNA_NAMES = {
    "create_objective", "run_study", "best_params_to_config",
}

_WORKFLOW_NAMES = {
    "WorkflowResult", "run_full_workflow", "run_full_vae_workflow",
}

_XGBOOST_NAMES = {
    "train_xgboost_kfold", "train_xgboost_final_model",
    "evaluate_xgboost_holdout", "create_xgboost_objective",
    "run_xgboost_study", "xgboost_best_params_to_config",
    "train_xgboost_fingerprint_ensemble", "run_xgboost_ensemble_workflow",
}


def __getattr__(name):
    if name in _OPTUNA_NAMES:
        from nfml.train import optuna as _optuna
        return getattr(_optuna, name)
    if name in _WORKFLOW_NAMES:
        from nfml.train import workflow as _workflow
        return getattr(_workflow, name)
    if name in _XGBOOST_NAMES:
        from nfml.train import xgboost as _xgboost
        return getattr(_xgboost, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
