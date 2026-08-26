"""Tests for XGBoost models, config, training, and model bundles."""
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from sklearn.preprocessing import StandardScaler

from nfml.models.config import XGBoostConfig
from nfml.models.xgboost import XGBoostModel


# ---------------------------------------------------------------------------
# XGBoostConfig
# ---------------------------------------------------------------------------


class TestXGBoostConfig:
    def test_roundtrip_json(self, tmp_path):
        cfg = XGBoostConfig(
            task_type="regression",
            fp_type="maccs",
            fp_size=1024,
            n_estimators=200,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.7,
            colsample_bytree=0.9,
            min_child_weight=3,
            gamma=1.0,
            reg_alpha=0.1,
            reg_lambda=2.0,
            scale_pos_weight=1.5,
        )
        path = tmp_path / "config.json"
        cfg.to_json(path)

        loaded = XGBoostConfig.from_json(path)
        assert loaded.task_type == "regression"
        assert loaded.fp_type == "maccs"
        assert loaded.fp_size == 1024
        assert loaded.n_estimators == 200
        assert loaded.max_depth == 8
        assert loaded.learning_rate == 0.05
        assert loaded.subsample == 0.7
        assert loaded.colsample_bytree == 0.9
        assert loaded.min_child_weight == 3
        assert loaded.gamma == 1.0
        assert loaded.reg_alpha == 0.1
        assert loaded.reg_lambda == 2.0
        assert loaded.scale_pos_weight == 1.5

    def test_config_type_in_json(self, tmp_path):
        cfg = XGBoostConfig()
        path = tmp_path / "config.json"
        cfg.to_json(path)

        with open(path) as f:
            data = json.load(f)
        assert data["config_type"] == "xgboost"

    def test_defaults(self):
        cfg = XGBoostConfig()
        assert cfg.task_type == "classification"
        assert cfg.fp_type == "ecfp"
        assert cfg.n_estimators == 500


# ---------------------------------------------------------------------------
# XGBoostModel
# ---------------------------------------------------------------------------


class TestXGBoostModel:
    def test_model_family(self):
        cfg = XGBoostConfig(task_type="classification")
        model = XGBoostModel(cfg)
        assert model.model_family == "xgboost"

    def test_classification_fit_predict(self):
        cfg = XGBoostConfig(task_type="classification", n_estimators=10)
        model = XGBoostModel(cfg)

        X = np.random.randn(50, 64).astype(np.float32)
        y = np.random.randint(0, 2, size=50).astype(np.float32)

        model.fit(X, y)
        preds = model.predict(X)
        assert preds.shape == (50,)
        assert set(np.unique(preds)).issubset({0, 1})

    def test_classification_predict_proba(self):
        cfg = XGBoostConfig(task_type="classification", n_estimators=10)
        model = XGBoostModel(cfg)

        X = np.random.randn(30, 32).astype(np.float32)
        y = np.random.randint(0, 2, size=30).astype(np.float32)

        model.fit(X, y)
        proba = model.predict_proba(X)
        assert proba.shape == (30, 2)
        assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)

    def test_regression_fit_predict(self):
        cfg = XGBoostConfig(task_type="regression", n_estimators=10)
        model = XGBoostModel(cfg)

        X = np.random.randn(50, 64).astype(np.float32)
        y = np.random.randn(50).astype(np.float32)

        model.fit(X, y)
        preds = model.predict(X)
        assert preds.shape == (50,)

    def test_regression_predict_proba_raises(self):
        cfg = XGBoostConfig(task_type="regression", n_estimators=10)
        model = XGBoostModel(cfg)

        X = np.random.randn(20, 32).astype(np.float32)
        y = np.random.randn(20).astype(np.float32)
        model.fit(X, y)

        with pytest.raises(AttributeError, match="classification"):
            model.predict_proba(X)

    def test_early_stopping(self):
        cfg = XGBoostConfig(task_type="classification", n_estimators=100)
        model = XGBoostModel(cfg)

        X_train = np.random.randn(40, 32).astype(np.float32)
        y_train = np.random.randint(0, 2, size=40).astype(np.float32)
        X_val = np.random.randn(10, 32).astype(np.float32)
        y_val = np.random.randint(0, 2, size=10).astype(np.float32)

        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            early_stopping_rounds=5,
        )
        # Should stop before 100 (or at 100)
        assert model.best_iteration <= 100

    def test_invalid_task_type(self):
        cfg = XGBoostConfig(task_type="invalid")
        with pytest.raises(ValueError, match="task_type"):
            XGBoostModel(cfg)


# ---------------------------------------------------------------------------
# Model bundle save/load
# ---------------------------------------------------------------------------


class TestXGBoostBundle:
    def test_bundle_roundtrip(self, tmp_path):
        from nfml.utils.io import load_model_bundle, save_model_bundle

        cfg = XGBoostConfig(
            task_type="classification", n_estimators=10, fp_type="ecfp",
        )
        model = XGBoostModel(cfg)

        X = np.random.randn(30, 64).astype(np.float32)
        y = np.random.randint(0, 2, size=30).astype(np.float32)
        model.fit(X, y)

        bundle_dir = save_model_bundle(
            model, str(tmp_path), "test_xgb", config=cfg,
        )

        # Check files exist
        assert (bundle_dir / "model.joblib").exists()
        assert (bundle_dir / "config.json").exists()
        assert not (bundle_dir / "weights.pth").exists()

        loaded = load_model_bundle(str(bundle_dir))
        assert loaded["model"] is not None
        assert loaded["model"].model_family == "xgboost"
        assert loaded["config"].task_type == "classification"
        assert loaded["config"].fp_type == "ecfp"

        # Verify predictions match
        preds_orig = model.predict(X)
        preds_loaded = loaded["model"].predict(X)
        np.testing.assert_array_equal(preds_orig, preds_loaded)

    def test_bundle_with_scaler(self, tmp_path):
        from nfml.utils.io import load_model_bundle, save_model_bundle

        cfg = XGBoostConfig(task_type="regression", n_estimators=10)
        model = XGBoostModel(cfg)

        X = np.random.randn(30, 64).astype(np.float32)
        y = np.random.randn(30).astype(np.float32)
        scaler = StandardScaler().fit(y.reshape(-1, 1))
        y_scaled = scaler.transform(y.reshape(-1, 1)).flatten()
        model.fit(X, y_scaled)

        bundle_dir = save_model_bundle(
            model, str(tmp_path), "test_xgb_reg",
            config=cfg, scaler=scaler,
        )

        loaded = load_model_bundle(str(bundle_dir))
        assert loaded["scaler"] is not None
        assert loaded["model"] is not None

    def test_bundle_with_training_smiles(self, tmp_path):
        from nfml.utils.io import load_model_bundle, save_model_bundle

        cfg = XGBoostConfig(task_type="classification", n_estimators=10)
        model = XGBoostModel(cfg)

        X = np.random.randn(20, 32).astype(np.float32)
        y = np.random.randint(0, 2, size=20).astype(np.float32)
        model.fit(X, y)

        smiles = ["CCO", "CC(=O)O", "c1ccccc1"]
        bundle_dir = save_model_bundle(
            model, str(tmp_path), "test_xgb_smiles",
            config=cfg, training_smiles=smiles,
        )

        loaded = load_model_bundle(str(bundle_dir))
        assert loaded["training_smiles"] == smiles


# ---------------------------------------------------------------------------
# K-fold cross-validation
# ---------------------------------------------------------------------------


class TestXGBoostKfold:
    def test_classification_kfold(self):
        from nfml.train.xgboost import train_xgboost_kfold

        cfg = XGBoostConfig(task_type="classification", n_estimators=10)
        fps = np.random.randn(60, 64).astype(np.float32)
        targets = np.random.randint(0, 2, size=60).astype(np.float32)

        results = train_xgboost_kfold(
            config=cfg,
            fingerprints=fps,
            targets=targets,
            n_splits=3,
            early_stopping_rounds=5,
        )

        assert "fold_final_val_accuracy" in results
        assert "fold_final_val_balanced_accuracy" in results
        assert "fold_final_val_f1" in results
        assert "fold_stopped_epochs" in results
        assert len(results["fold_final_val_accuracy"]) == 3

    def test_regression_kfold(self):
        from nfml.train.xgboost import train_xgboost_kfold

        cfg = XGBoostConfig(task_type="regression", n_estimators=10)
        fps = np.random.randn(60, 64).astype(np.float32)
        targets = np.random.randn(60).astype(np.float32) * 100

        results = train_xgboost_kfold(
            config=cfg,
            fingerprints=fps,
            targets=targets,
            n_splits=3,
            early_stopping_rounds=5,
        )

        assert "fold_final_val_rmse" in results
        assert "fold_final_val_mae" in results
        assert "fold_final_val_r2" in results
        assert len(results["fold_final_val_rmse"]) == 3

    def test_balanced_class_weight(self):
        from nfml.train.xgboost import train_xgboost_kfold

        cfg = XGBoostConfig(task_type="classification", n_estimators=10)
        fps = np.random.randn(60, 64).astype(np.float32)
        # Imbalanced: 50 negative, 10 positive
        targets = np.array([0.0] * 50 + [1.0] * 10)

        results = train_xgboost_kfold(
            config=cfg,
            fingerprints=fps,
            targets=targets,
            n_splits=3,
            class_weight="balanced",
        )
        assert len(results["fold_final_val_accuracy"]) == 3


# ---------------------------------------------------------------------------
# Final model training
# ---------------------------------------------------------------------------


class TestXGBoostKfoldScaffold:
    """Tests for scaffold-based k-fold splitting in XGBoost training."""

    SMILES = [
        # Benzene scaffold
        "c1ccccc1", "c1ccccc1C", "c1ccccc1CC", "c1ccccc1O",
        "c1ccccc1N", "c1ccccc1F",
        # Naphthalene scaffold
        "c1ccc2ccccc2c1", "c1ccc2ccccc2c1C", "c1ccc2ccccc2c1O",
        "c1ccc2ccccc2c1N", "c1ccc2ccccc2c1F", "c1ccc2ccccc2c1CC",
        # Cyclohexane scaffold
        "C1CCCCC1", "C1CCCCC1C", "C1CCCCC1CC", "C1CCCCC1O",
        "C1CCCCC1N", "C1CCCCC1F",
        # Pyridine scaffold
        "c1ccncc1", "c1ccncc1C", "c1ccncc1CC", "c1ccncc1O",
        "c1ccncc1N", "c1ccncc1F",
    ]

    def test_scaffold_requires_smiles(self):
        from nfml.train.xgboost import train_xgboost_kfold

        cfg = XGBoostConfig(task_type="classification", n_estimators=10)
        fps = np.random.randn(24, 64).astype(np.float32)
        targets = np.random.randint(0, 2, size=24).astype(np.float32)

        with pytest.raises(ValueError, match="smiles_list is required"):
            train_xgboost_kfold(
                config=cfg,
                fingerprints=fps,
                targets=targets,
                n_splits=3,
                split_strategy="scaffold",
            )

    def test_scaffold_classification(self):
        from nfml.train.xgboost import train_xgboost_kfold

        cfg = XGBoostConfig(task_type="classification", n_estimators=10)
        rng = np.random.RandomState(42)
        fps = rng.randn(24, 64).astype(np.float32)
        targets = rng.randint(0, 2, size=24).astype(np.float32)

        results = train_xgboost_kfold(
            config=cfg,
            fingerprints=fps,
            targets=targets,
            n_splits=3,
            split_strategy="scaffold",
            smiles_list=self.SMILES,
            early_stopping_rounds=5,
        )

        assert "fold_final_val_accuracy" in results
        assert "fold_stopped_epochs" in results
        assert len(results["fold_final_val_accuracy"]) == 3

    def test_scaffold_regression(self):
        from nfml.train.xgboost import train_xgboost_kfold

        cfg = XGBoostConfig(task_type="regression", n_estimators=10)
        rng = np.random.RandomState(42)
        fps = rng.randn(24, 64).astype(np.float32)
        targets = rng.randn(24).astype(np.float32) * 100

        results = train_xgboost_kfold(
            config=cfg,
            fingerprints=fps,
            targets=targets,
            n_splits=3,
            split_strategy="scaffold",
            smiles_list=self.SMILES,
            early_stopping_rounds=5,
            n_bins=3,
        )

        assert "fold_final_val_rmse" in results
        assert len(results["fold_final_val_rmse"]) == 3


class TestXGBoostFinalModel:
    def test_classification_final(self):
        from nfml.train.xgboost import train_xgboost_final_model

        cfg = XGBoostConfig(task_type="classification", n_estimators=10)
        fps = np.random.randn(50, 64).astype(np.float32)
        targets = np.random.randint(0, 2, size=50).astype(np.float32)

        model, scaler = train_xgboost_final_model(cfg, fps, targets)
        assert model.model_family == "xgboost"
        assert scaler is None  # No scaler for classification
        assert model.predict(fps).shape == (50,)

    def test_regression_final(self):
        from nfml.train.xgboost import train_xgboost_final_model

        cfg = XGBoostConfig(task_type="regression", n_estimators=10)
        fps = np.random.randn(50, 64).astype(np.float32)
        targets = np.random.randn(50).astype(np.float32) * 100

        model, scaler = train_xgboost_final_model(cfg, fps, targets)
        assert model.model_family == "xgboost"
        assert scaler is not None  # Regression uses scaler
        assert model.predict(fps).shape == (50,)


# ---------------------------------------------------------------------------
# Holdout evaluation
# ---------------------------------------------------------------------------


class TestXGBoostHoldout:
    def test_classification_holdout(self):
        from nfml.train.xgboost import evaluate_xgboost_holdout

        cfg = XGBoostConfig(task_type="classification", n_estimators=10)
        model = XGBoostModel(cfg)

        X_train = np.random.randn(40, 32).astype(np.float32)
        y_train = np.random.randint(0, 2, size=40).astype(np.float32)
        X_test = np.random.randn(10, 32).astype(np.float32)
        y_test = np.random.randint(0, 2, size=10).astype(np.float32)

        model.fit(X_train, y_train)
        metrics = evaluate_xgboost_holdout(
            model, X_test, y_test, "classification",
        )

        assert "accuracy" in metrics
        assert "f1" in metrics
        assert "auroc" in metrics

    def test_regression_holdout(self):
        from nfml.train.xgboost import evaluate_xgboost_holdout

        cfg = XGBoostConfig(task_type="regression", n_estimators=10)
        model = XGBoostModel(cfg)

        X_train = np.random.randn(40, 32).astype(np.float32)
        y_train = np.random.randn(40).astype(np.float32)
        X_test = np.random.randn(10, 32).astype(np.float32)
        y_test = np.random.randn(10).astype(np.float32)

        scaler = StandardScaler().fit(y_train.reshape(-1, 1))
        y_scaled = scaler.transform(y_train.reshape(-1, 1)).flatten()
        model.fit(X_train, y_scaled)

        metrics = evaluate_xgboost_holdout(
            model, X_test, y_test, "regression", scaler=scaler,
        )

        assert "mae" in metrics
        assert "rmse" in metrics
        assert "r2" in metrics


# ---------------------------------------------------------------------------
# Fingerprint-diverse ensemble
# ---------------------------------------------------------------------------


class TestXGBoostFingerprintEnsemble:
    """Tests for heterogeneous fingerprint ensemble prediction and training."""

    def test_predict_ensemble_uses_per_model_fp_type(self):
        """predict_ensemble reads fp_type from each model's config."""
        from nfml.predict.inference import predict_ensemble

        cfg_a = XGBoostConfig(
            task_type="classification", n_estimators=10,
            fp_type="ecfp", fp_size=64,
        )
        cfg_b = XGBoostConfig(
            task_type="classification", n_estimators=10,
            fp_type="maccs", fp_size=32,
        )

        model_a = XGBoostModel(cfg_a)
        model_b = XGBoostModel(cfg_b)

        X_a = np.random.randn(50, 64).astype(np.float32)
        X_b = np.random.randn(50, 32).astype(np.float32)
        y = np.random.randint(0, 2, size=50).astype(np.float32)
        model_a.fit(X_a, y)
        model_b.fit(X_b, y)

        smiles = ["CCO", "c1ccccc1", "CC(=O)O"]

        # Track which fp_types are requested (batched call)
        called_fp_types = []
        # Map fp_type -> native size so the mock returns correct dimensions
        type_to_size = {"ecfp": 64, "maccs": 32}

        def mock_compute(smiles_list, fp_types=None, fp_type=None,
                         fp_size=1024, return_valid_mask=False, **kwargs):
            types = fp_types if fp_types is not None else ([fp_type] if fp_type else [])
            called_fp_types.extend(types)
            n = len(smiles_list)
            fp_dict = {
                t: np.random.randn(n, type_to_size.get(t, fp_size)).astype(np.float32)
                for t in types
            }
            if return_valid_mask:
                return fp_dict, [True] * n
            return fp_dict

        with patch(
            "nfml.data.fingerprints.compute_fingerprints",
            side_effect=mock_compute,
        ):
            preds = predict_ensemble(
                [model_a, model_b],
                smiles,
                device=torch.device("cpu"),
                task_type="classification",
            )

        assert "ecfp" in called_fp_types
        assert "maccs" in called_fp_types
        assert preds.shape == (3, 1)

    def test_predict_ensemble_fallback_for_models_without_config(self):
        """Models without a config attribute use the function-level fp_type."""
        from nfml.predict.inference import predict_ensemble

        # Train a model on 128-dim features to match the fallback fp_size
        cfg = XGBoostConfig(
            task_type="classification", n_estimators=10,
            fp_type="rdkit", fp_size=128,
        )
        model = XGBoostModel(cfg)
        X = np.random.randn(50, 128).astype(np.float32)
        y = np.random.randint(0, 2, size=50).astype(np.float32)
        model.fit(X, y)

        # Wrap model without config attribute — only exposes model_family
        class BareModel:
            model_family = "xgboost"
            def predict(self, X):
                return model.predict(X)
            def predict_proba(self, X):
                return model.predict_proba(X)

        bare = BareModel()
        smiles = ["CCO", "c1ccccc1"]

        called_fp_types = []

        def mock_compute(smiles_list, fp_types=None, fp_type=None,
                         fp_size=1024, return_valid_mask=False, **kwargs):
            types = fp_types if fp_types is not None else ([fp_type] if fp_type else [])
            called_fp_types.extend(types)
            n = len(smiles_list)
            fp_dict = {t: np.random.randn(n, fp_size).astype(np.float32) for t in types}
            if return_valid_mask:
                return fp_dict, [True] * n
            return fp_dict

        with patch(
            "nfml.data.fingerprints.compute_fingerprints",
            side_effect=mock_compute,
        ):
            predict_ensemble(
                [bare],
                smiles,
                device=torch.device("cpu"),
                task_type="classification",
                fp_type="rdkit",
                fp_size=128,
            )

        # Should use the function-level default "rdkit"
        assert called_fp_types == ["rdkit"]

    def test_train_xgboost_fingerprint_ensemble(self):
        """train_xgboost_fingerprint_ensemble trains one model per fp type."""
        from nfml.train.xgboost import train_xgboost_fingerprint_ensemble

        smiles = [
            "CCO", "c1ccccc1", "CC(=O)O", "CCCC", "c1ccc(O)cc1",
            "CCN", "CC=O", "CCCO", "c1ccc(N)cc1", "CCC",
            "CCCN", "CC(C)O", "c1ccc(F)cc1", "CCCC(=O)O", "CCCl",
            "c1ccccc1O", "CCOC", "CC(N)C", "c1ccc(Cl)cc1", "CCOCC",
            "CCCCN", "CCC(=O)O", "c1ccc(C)cc1", "CCCCCC",
            "c1ccc(CC)cc1", "CC(=O)N", "CCCCO", "CCCCCO",
            "c1ccc(OC)cc1", "CC(C)(C)O",
        ]
        targets = np.random.randint(0, 2, size=len(smiles)).astype(np.float32)

        # Use only 2 fast fingerprint types
        fp_types = ["ecfp", "maccs"]

        members = train_xgboost_fingerprint_ensemble(
            smiles_list=smiles,
            targets=targets,
            task_type="classification",
            fp_types=fp_types,
            n_splits=2,
            early_stopping_rounds=5,
        )

        assert len(members) == 2
        assert members[0]["fp_type"] == "ecfp"
        assert members[1]["fp_type"] == "maccs"
        assert members[0]["config"].fp_type == "ecfp"
        assert members[1]["config"].fp_type == "maccs"
        assert "cv_results" in members[0]
        assert len(members[0]["cv_results"]["fold_stopped_epochs"]) == 2

        # Models should be usable
        for m in members:
            assert m["model"].model_family == "xgboost"

    def test_train_fingerprint_ensemble_save_load_predict(self, tmp_path):
        """Roundtrip: train -> save bundles -> load -> ensemble predict."""
        from nfml.train.xgboost import train_xgboost_fingerprint_ensemble
        from nfml.utils.io import load_model_bundle
        from nfml.predict.inference import predict_ensemble

        smiles = [
            "CCO", "c1ccccc1", "CC(=O)O", "CCCC", "c1ccc(O)cc1",
            "CCN", "CC=O", "CCCO", "c1ccc(N)cc1", "CCC",
            "CCCN", "CC(C)O", "c1ccc(F)cc1", "CCCC(=O)O", "CCCl",
            "c1ccccc1O", "CCOC", "CC(N)C", "c1ccc(Cl)cc1", "CCOCC",
            "CCCCN", "CCC(=O)O", "c1ccc(C)cc1", "CCCCCC",
            "c1ccc(CC)cc1", "CC(=O)N", "CCCCO", "CCCCCO",
            "c1ccc(OC)cc1", "CC(C)(C)O",
        ]
        targets = np.random.randint(0, 2, size=len(smiles)).astype(np.float32)

        members = train_xgboost_fingerprint_ensemble(
            smiles_list=smiles,
            targets=targets,
            task_type="classification",
            fp_types=["ecfp", "maccs"],
            n_splits=2,
            early_stopping_rounds=5,
            output_dir=str(tmp_path),
        )

        # Verify bundles were saved
        assert members[0]["bundle_dir"] is not None
        assert members[1]["bundle_dir"] is not None
        assert (members[0]["bundle_dir"] / "config.json").exists()
        assert (members[1]["bundle_dir"] / "model.joblib").exists()

        # Load bundles and verify fp_type persisted
        loaded_models = []
        for m in members:
            bundle = load_model_bundle(str(m["bundle_dir"]))
            assert bundle["config"].fp_type == m["fp_type"]
            loaded_models.append(bundle["model"])

        # Ensemble predict with loaded models
        test_smiles = ["CCO", "c1ccccc1", "CC(=O)O"]
        preds = predict_ensemble(
            loaded_models,
            test_smiles,
            device=torch.device("cpu"),
            task_type="classification",
        )

        assert preds.shape == (3, 1)
        assert not np.any(np.isnan(preds))

    @pytest.mark.skipif(
        not hasattr(__import__("nfml.train.xgboost", fromlist=["optuna"]), "optuna")
        or __import__("nfml.train.xgboost", fromlist=["optuna"]).optuna is None,
        reason="Optuna not installed",
    )
    def test_train_fingerprint_ensemble_per_fp_tuning(self):
        """Per-FP tuning runs independent Optuna studies and selects top N."""
        from nfml.train.xgboost import train_xgboost_fingerprint_ensemble

        smiles = [
            "CCO", "c1ccccc1", "CC(=O)O", "CCCC", "c1ccc(O)cc1",
            "CCN", "CC=O", "CCCO", "c1ccc(N)cc1", "CCC",
            "CCCN", "CC(C)O", "c1ccc(F)cc1", "CCCC(=O)O", "CCCl",
            "c1ccccc1O", "CCOC", "CC(N)C", "c1ccc(Cl)cc1", "CCOCC",
            "CCCCN", "CCC(=O)O", "c1ccc(C)cc1", "CCCCCC",
            "c1ccc(CC)cc1", "CC(=O)N", "CCCCO", "CCCCCO",
            "c1ccc(OC)cc1", "CC(C)(C)O",
        ]
        targets = np.random.randint(0, 2, size=len(smiles)).astype(np.float32)

        # Screen 3 candidates, keep top 2
        members = train_xgboost_fingerprint_ensemble(
            smiles_list=smiles,
            targets=targets,
            task_type="classification",
            fp_types=["ecfp", "maccs", "rdkit"],
            n_splits=2,
            early_stopping_rounds=5,
            per_fp_tuning=True,
            n_trials=3,
            top_n=2,
        )

        # Only top 2 of 3 candidates should be returned
        assert len(members) == 2

        # Each member should have per-FP tuning fields populated
        for m in members:
            assert m["study"] is not None
            assert m["best_params"] is not None
            assert isinstance(m["best_params"], dict)
            assert m["screening_metric"] is not None
            assert m["screening_rank"] is not None
            assert m["model"].model_family == "xgboost"
            # cv_results should be None in per-FP tuning path
            assert m["cv_results"] is None

        # Ranks should be 1 and 2
        ranks = {m["screening_rank"] for m in members}
        assert ranks == {1, 2}

        # Members should have independent configs (different fp_types)
        fp_types = {m["fp_type"] for m in members}
        assert len(fp_types) == 2
