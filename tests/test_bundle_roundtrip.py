"""Bundle save/load round-trips for all three model families.

The bundle is the interface between training and inference, and Stage 2
changed its dispatch: the MLP branch was removed and a VAE branch added.
These tests pin down that ``config_type`` still routes correctly, and that the
legacy architecture aliases keep older bundles loadable.
"""
import json

import numpy as np
import pytest
import torch

from nfml.models.config import GNNConfig, VAEConfig, XGBoostConfig
from nfml.models.gnn import GATModel, GCNModel
from nfml.models.vae import VAE
from nfml.models.xgboost import XGBoostModel
from nfml.utils.io import (
    _LEGACY_ARCHITECTURE_ALIASES,
    load_model_bundle,
    resolve_model_class,
    save_model_bundle,
)


class TestGNNBundle:
    def _save(self, tmp_path, task_type="classification", scaler=None):
        model = GCNModel(x_dim=79, h_dim=16, n_conv_blocks=2, task_type=task_type)
        config = GNNConfig(
            architecture="GCNModel", x_dim=79, h_dim=16,
            n_conv_blocks=2, task_type=task_type,
        )
        save_model_bundle(
            model, str(tmp_path), "gnn", config=config, scaler=scaler,
            training_smiles=["CCO", "CCN"],
        )
        return model

    def test_roundtrip_restores_weights(self, tmp_path):
        original = self._save(tmp_path)
        loaded = load_model_bundle(str(tmp_path / "gnn"))
        assert isinstance(loaded["config"], GNNConfig)
        assert isinstance(loaded["model"], GCNModel)
        for key, tensor in original.state_dict().items():
            assert torch.equal(loaded["model"].state_dict()[key], tensor)

    def test_config_type_is_gnn(self, tmp_path):
        self._save(tmp_path)
        raw = json.loads((tmp_path / "gnn" / "config.json").read_text())
        assert raw["config_type"] == "gnn"

    def test_training_smiles_restored(self, tmp_path):
        self._save(tmp_path)
        assert load_model_bundle(str(tmp_path / "gnn"))["training_smiles"] == [
            "CCO", "CCN"
        ]

    def test_scaler_restored(self, tmp_path):
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler().fit(np.array([[1.0], [2.0], [3.0]]))
        self._save(tmp_path, task_type="regression", scaler=scaler)
        loaded = load_model_bundle(str(tmp_path / "gnn"))
        assert loaded["scaler"] is not None
        assert np.allclose(loaded["scaler"].mean_, scaler.mean_)

    def test_architecture_auto_resolves(self, tmp_path):
        """No model_class argument: the class comes from config.architecture."""
        self._save(tmp_path)
        assert isinstance(load_model_bundle(str(tmp_path / "gnn"))["model"], GCNModel)

    def test_loaded_model_predicts_identically(self, tmp_path):
        import pandas as pd

        from nfml.data.featurisation import create_graph_dataset

        torch.manual_seed(0)
        original = self._save(tmp_path)
        original.eval()
        restored = load_model_bundle(str(tmp_path / "gnn"))["model"]
        restored.eval()

        df = pd.DataFrame({"SMILES": ["CCO", "c1ccccc1", "CCN"], "Y": [0.0, 1.0, 0.0]})
        batch = create_graph_dataset(df, prop_col="Y")[0]
        with torch.no_grad():
            a = original(batch.x, batch.edge_index, torch.zeros(batch.x.shape[0], dtype=torch.long))
            b = restored(batch.x, batch.edge_index, torch.zeros(batch.x.shape[0], dtype=torch.long))
        assert torch.allclose(a, b)


class TestVAEBundle:
    def test_roundtrip(self, tmp_path):
        model = VAE(x_dim=120, h_dim1=32, h_dim2=16, z_dim=4)
        save_model_bundle(
            model, str(tmp_path), "vae",
            config=VAEConfig(x_dim=120, h_dim1=32, h_dim2=16, z_dim=4),
        )
        loaded = load_model_bundle(str(tmp_path / "vae"))
        assert isinstance(loaded["config"], VAEConfig)
        assert isinstance(loaded["model"], VAE)
        for key, tensor in model.state_dict().items():
            assert torch.equal(loaded["model"].state_dict()[key], tensor)


class TestXGBoostBundle:
    def _fitted(self, task_type="classification"):
        model = XGBoostModel(
            XGBoostConfig(task_type=task_type, n_estimators=5, max_depth=2)
        )
        rng = np.random.default_rng(0)
        X = rng.normal(size=(40, 8))
        y = (
            rng.integers(0, 2, 40).astype(float)
            if task_type == "classification"
            else rng.normal(size=40)
        )
        model.fit(X, y)
        return model, X

    def test_roundtrip_predicts_identically(self, tmp_path):
        model, X = self._fitted()
        save_model_bundle(
            model, str(tmp_path), "xgb",
            config=XGBoostConfig(task_type="classification", n_estimators=5, max_depth=2),
        )
        loaded = load_model_bundle(str(tmp_path / "xgb"))
        assert isinstance(loaded["config"], XGBoostConfig)
        assert isinstance(loaded["model"], XGBoostModel)
        assert np.allclose(model.predict(X), loaded["model"].predict(X))

    def test_saves_joblib_not_weights(self, tmp_path):
        """XGBoost bundles carry model.joblib; torch models carry weights.pth."""
        model, _ = self._fitted()
        save_model_bundle(
            model, str(tmp_path), "xgb",
            config=XGBoostConfig(task_type="classification", n_estimators=5, max_depth=2),
        )
        assert (tmp_path / "xgb" / "model.joblib").exists()
        assert not (tmp_path / "xgb" / "weights.pth").exists()

    def test_config_type_is_xgboost(self, tmp_path):
        model, _ = self._fitted()
        save_model_bundle(
            model, str(tmp_path), "xgb",
            config=XGBoostConfig(task_type="classification", n_estimators=5, max_depth=2),
        )
        raw = json.loads((tmp_path / "xgb" / "config.json").read_text())
        assert raw["config_type"] == "xgboost"


class TestLegacyArchitectureAliases:
    """The dropped alias layer, preserved for deserialisation only.

    300 of the 1,020 GNN bundles behind the NF paper record a ``*Predictor``
    name in config.architecture. Those names no longer exist as classes, so
    resolve_model_class maps them onto the canonical ones.
    """

    @pytest.mark.parametrize(
        "alias,expected",
        [
            ("GCNPredictor", "GCNModel"),
            ("GINPredictor", "GINModel"),
            ("GatedGraphPredictor", "GatedGraphModel"),
            ("TransformerPredictor", "TransformerModel"),
            ("EnhancedPredictor", "EnhancedModel"),
            ("GCNClassifier", "GCNModel"),
            ("Classifier", "GATModel"),
            ("Predictor", "GATPredictor"),
        ],
    )
    def test_alias_resolves(self, alias, expected):
        assert resolve_model_class(alias).__name__ == expected

    def test_canonical_names_still_resolve(self):
        for name in ("GATModel", "GCNModel", "GINModel", "GatedGraphModel",
                     "TransformerModel", "EnhancedModel", "GATPredictor"):
            assert resolve_model_class(name).__name__ == name

    def test_every_alias_maps_to_a_real_class(self):
        for alias, target in _LEGACY_ARCHITECTURE_ALIASES.items():
            assert resolve_model_class(alias).__name__ == target

    def test_unknown_name_raises(self):
        with pytest.raises(ValueError, match="Unknown model class"):
            resolve_model_class("NoSuchModel")

    def test_alias_bundle_loads(self, tmp_path):
        """A bundle written with an alias name loads to the canonical class."""
        model = GCNModel(x_dim=79, h_dim=16, n_conv_blocks=2, task_type="regression")
        config = GNNConfig(
            architecture="GCNPredictor", x_dim=79, h_dim=16,
            n_conv_blocks=2, task_type="regression",
        )
        save_model_bundle(model, str(tmp_path), "legacy", config=config)
        loaded = load_model_bundle(str(tmp_path / "legacy"))
        assert isinstance(loaded["model"], GCNModel)
        for key, tensor in model.state_dict().items():
            assert torch.equal(loaded["model"].state_dict()[key], tensor)


class TestNoMLPDispatch:
    def test_mlp_config_type_falls_back_to_gnn(self, tmp_path):
        """An MLP bundle would now load as GNN rather than crashing.

        No MLP bundles exist — a census of all 1,097 config.json files under
        runs/ found 1,020 gnn, 75 xgboost, 2 vae and zero mlp — so this only
        documents the fallback, it is not a supported path.
        """
        bundle = tmp_path / "mlpish"
        bundle.mkdir()
        (bundle / "config.json").write_text(json.dumps({
            "config_type": "mlp", "architecture": "GCNModel", "x_dim": 79,
            "h_dim": 16, "n_conv_blocks": 2, "task_type": "classification",
            "dropout": 0.1, "extra_kwargs": {},
        }))
        torch.save(
            GCNModel(x_dim=79, h_dim=16, n_conv_blocks=2).state_dict(),
            bundle / "weights.pth",
        )
        assert isinstance(load_model_bundle(str(bundle))["config"], GNNConfig)
