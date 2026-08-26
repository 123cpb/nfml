"""XGBoost model wrapper for molecular property prediction.

Provides a thin wrapper around ``xgboost.XGBClassifier`` and
``xgboost.XGBRegressor`` that exposes ``model_family = "xgboost"``
for dispatch compatibility with the existing training and inference
pipeline.
"""

import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
from xgboost import XGBClassifier, XGBRegressor

from nfml.models.config import XGBoostConfig

logger = logging.getLogger(__name__)


@contextmanager
def _legacy_module_aliases():
    """Make bundles saved under the old ``lcdl`` package name unpicklable here.

    ``save`` pickles the whole wrapper object, so a ``model.joblib`` written
    before the rename records ``lcdl.models.xgboost`` / ``lcdl.models.config``
    as the class paths. Unpickling resolves those by importing them, which
    fails in this package. Alias them onto their ``nfml`` equivalents for the
    duration of the load only — the classes are the same code, so the restored
    object is identical.

    Aliases already present in ``sys.modules`` (i.e. a real ``lcdl`` install)
    are left untouched.
    """
    import sys

    import nfml
    import nfml.models
    import nfml.models.config
    import nfml.models.xgboost

    aliases = {
        "lcdl": nfml,
        "lcdl.models": nfml.models,
        "lcdl.models.config": nfml.models.config,
        "lcdl.models.xgboost": nfml.models.xgboost,
    }
    injected = [name for name in aliases if name not in sys.modules]
    for name in injected:
        sys.modules[name] = aliases[name]
    try:
        yield
    finally:
        for name in injected:
            sys.modules.pop(name, None)


class XGBoostModel:
    """Wrapper around XGBoost classifiers and regressors.

    Exposes ``model_family = "xgboost"`` so that the training engine,
    inference functions, and model bundle utilities can dispatch to the
    correct code paths automatically.

    Parameters
    ----------
    config : XGBoostConfig
        Model configuration.
    random_state : int, optional
        Random seed for reproducibility.
    """

    model_family: str = "xgboost"

    def __init__(
        self,
        config: XGBoostConfig,
        random_state: int = 42,
    ) -> None:
        self.config = config
        self.random_state = random_state

        xgb_params: Dict[str, Any] = {
            "n_estimators": config.n_estimators,
            "max_depth": config.max_depth,
            "learning_rate": config.learning_rate,
            "subsample": config.subsample,
            "colsample_bytree": config.colsample_bytree,
            "min_child_weight": config.min_child_weight,
            "gamma": config.gamma,
            "reg_alpha": config.reg_alpha,
            "reg_lambda": config.reg_lambda,
            "random_state": random_state,
            "verbosity": 0,
            **config.extra_kwargs,
        }

        if config.task_type == "classification":
            xgb_params["scale_pos_weight"] = config.scale_pos_weight
            xgb_params["eval_metric"] = "logloss"
            self._model = XGBClassifier(**xgb_params)
        elif config.task_type == "regression":
            xgb_params["eval_metric"] = "rmse"
            self._model = XGBRegressor(**xgb_params)
        else:
            raise ValueError(
                f"task_type must be 'classification' or 'regression', "
                f"got '{config.task_type}'"
            )

    @property
    def task_type(self) -> str:
        """Return the task type from the config."""
        return self.config.task_type

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        eval_set: Optional[list] = None,
        early_stopping_rounds: Optional[int] = None,
        verbose: bool = False,
    ) -> "XGBoostModel":
        """Fit the XGBoost model.

        Parameters
        ----------
        X : np.ndarray
            Training features (fingerprints).
        y : np.ndarray
            Training targets.
        eval_set : list of (X, y) tuples, optional
            Validation sets for early stopping.
        early_stopping_rounds : int, optional
            Stop training if validation metric does not improve for this
            many rounds. Set via the model constructor (XGBoost >=2.0).
        verbose : bool
            Whether to print training progress.

        Returns
        -------
        XGBoostModel
            Self, for chaining.
        """
        # In XGBoost >=2.0, early_stopping_rounds is a constructor param
        if early_stopping_rounds is not None and eval_set is not None:
            self._model.set_params(early_stopping_rounds=early_stopping_rounds)

        fit_kwargs: Dict[str, Any] = {"verbose": verbose}
        if eval_set is not None:
            fit_kwargs["eval_set"] = eval_set
        self._model.fit(X, y, **fit_kwargs)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict targets.

        For classification, returns class labels (0 or 1).
        For regression, returns continuous values.

        Parameters
        ----------
        X : np.ndarray
            Feature matrix (fingerprints).

        Returns
        -------
        np.ndarray
            Predictions.
        """
        return self._model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities (classification only).

        Parameters
        ----------
        X : np.ndarray
            Feature matrix (fingerprints).

        Returns
        -------
        np.ndarray
            Probability estimates, shape ``(n_samples, 2)``.

        Raises
        ------
        AttributeError
            If the model is a regressor.
        """
        if self.config.task_type != "classification":
            raise AttributeError(
                "predict_proba is only available for classification models"
            )
        return self._model.predict_proba(X)

    @property
    def best_iteration(self) -> int:
        """Return the best boosting iteration from early stopping.

        Returns ``n_estimators`` if early stopping was not used.
        """
        return getattr(self._model, "best_iteration", self.config.n_estimators)

    @property
    def feature_importances_(self) -> np.ndarray:
        """Return feature importances from the underlying model."""
        return self._model.feature_importances_

    @property
    def booster_model(self):
        """Return the underlying ``XGBClassifier``/``XGBRegressor`` instance.

        Exposes the raw scikit-learn-style estimator so that external
        tooling such as ``shap.TreeExplainer`` can read the booster
        directly without reaching into a private attribute.
        """
        return self._model

    def save(self, path: Path) -> None:
        """Save the model to disk using joblib.

        Parameters
        ----------
        path : Path
            File path to save to (typically ``model.joblib``).
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        logger.info("Saved XGBoost model to %s", path)

    @classmethod
    def load(cls, path: Path) -> "XGBoostModel":
        """Load a model from disk.

        Parameters
        ----------
        path : Path
            File path to load from.

        Returns
        -------
        XGBoostModel
            Loaded model wrapper.
        """
        path = Path(path)
        with _legacy_module_aliases():
            model = joblib.load(path)
        logger.info("Loaded XGBoost model from %s", path)
        return model
