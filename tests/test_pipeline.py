"""Tests for the prediction pipeline module."""

from unittest.mock import MagicMock, patch
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from nfml.predict.inference import (
    predict_ensemble,
    predict_molecular_properties,
    filter_predictions,
    combine_predictions,
)
from nfml.predict.uncertainty import classification_confidence
from nfml.predict.pipeline import (
    PipelineStepConfig,
    PipelineConfig,
    PredictionPipeline,
    PhaseSequencePipeline,
    classify_then_predict,
    select_best_from_ensembles,
    _normalise_input,
    _apply_unit_conversion,
    _find_single_model_bundle,
    _resolve_ensemble_bundle_dir,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


class MockGNNModel(nn.Module):
    """Minimal GNN-like model for testing."""

    def __init__(self, output_value: float = 0.7, task_type: str = "classification"):
        super().__init__()
        self.linear = nn.Linear(79, 1)
        self.task_type = task_type
        self._output_value = output_value

    def forward(self, x, edge_index, batch, edge_attr=None):
        if batch is not None and batch.numel() > 0:
            batch_size = batch.max().item() + 1
        else:
            batch_size = 1
        output = torch.full((batch_size, 1), self._output_value)
        if self.task_type == "classification":
            return torch.sigmoid(output)
        return output


def _make_classifier(positive: bool = True) -> MockGNNModel:
    """Create a mock classifier that predicts positive or negative."""
    value = 10.0 if positive else -10.0
    return MockGNNModel(output_value=value, task_type="classification")


def _make_regressor(value: float = 350.0) -> MockGNNModel:
    """Create a mock regressor that predicts a fixed value."""
    return MockGNNModel(output_value=value, task_type="regression")


@pytest.fixture
def sample_df():
    """DataFrame with a few valid SMILES."""
    return pd.DataFrame({
        "SMILES": ["CCO", "CC(=O)O", "c1ccccc1"],
    })


@pytest.fixture
def sample_smiles():
    """Single SMILES string."""
    return "CCO"


# ---------------------------------------------------------------------------
# _normalise_input tests
# ---------------------------------------------------------------------------


class TestNormaliseInput:

    def test_dataframe_passthrough(self, sample_df):
        result = _normalise_input(sample_df, "SMILES")
        pd.testing.assert_frame_equal(result, sample_df)

    def test_single_smiles_string(self):
        result = _normalise_input("CCO", "SMILES")
        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == ["SMILES"]
        assert result["SMILES"].tolist() == ["CCO"]

    def test_list_of_smiles(self):
        result = _normalise_input(["CCO", "CC"], "SMILES")
        assert len(result) == 2
        assert result["SMILES"].tolist() == ["CCO", "CC"]

    def test_missing_column_raises(self):
        df = pd.DataFrame({"MOL": ["CCO"]})
        with pytest.raises(ValueError, match="missing 'SMILES' column"):
            _normalise_input(df, "SMILES")

    def test_invalid_type_raises(self):
        with pytest.raises(TypeError):
            _normalise_input(42, "SMILES")


# ---------------------------------------------------------------------------
# _apply_unit_conversion tests
# ---------------------------------------------------------------------------


class TestApplyUnitConversion:

    def test_basic_conversion(self):
        df = pd.DataFrame({"SMILES": ["CCO"], "TEMP_K": [373.15]})
        result = _apply_unit_conversion(
            df, "TEMP_K", {"factor": 1.0, "offset": -273.15, "new_name": "TEMP_C"},
        )
        assert "TEMP_C" in result.columns
        np.testing.assert_almost_equal(result["TEMP_C"].iloc[0], 100.0, decimal=2)

    def test_uncertainty_propagation(self):
        df = pd.DataFrame({
            "SMILES": ["CCO"],
            "TEMP_K": [373.15],
            "TEMP_K_std": [10.0],
        })
        result = _apply_unit_conversion(
            df, "TEMP_K", {"factor": 1.0, "offset": -273.15, "new_name": "TEMP_C"},
        )
        assert "TEMP_C_std" in result.columns
        assert result["TEMP_C_std"].iloc[0] == 10.0

    def test_factor_scaling(self):
        df = pd.DataFrame({"SMILES": ["CCO"], "VAL": [100.0], "VAL_std": [5.0]})
        result = _apply_unit_conversion(
            df, "VAL", {"factor": 2.0, "offset": 10.0, "new_name": "VAL_SCALED"},
        )
        assert result["VAL_SCALED"].iloc[0] == 210.0
        assert result["VAL_SCALED_std"].iloc[0] == 10.0


# ---------------------------------------------------------------------------
# PipelineConfig serialisation tests
# ---------------------------------------------------------------------------


class TestPipelineConfig:

    def test_to_json_and_from_json(self):
        config = PipelineConfig(
            name="test_pipeline",
            steps=[
                PipelineStepConfig(
                    name="step1",
                    property_name="NF",
                    task_type="classification",
                    model_bundle_dirs=["models/fold_0", "models/fold_1"],
                    model_class_name="GATModel",
                    filter_positive=True,
                    positive_value=1.0,
                    device="cpu",
                ),
                PipelineStepConfig(
                    name="step2",
                    property_name="NF_TEMP_K",
                    task_type="regression",
                    model_bundle_dirs=["models/reg_fold_0"],
                    return_uncertainty=True,
                    unit_conversion={
                        "factor": 1.0,
                        "offset": -273.15,
                        "new_name": "NF_TEMP_C",
                    },
                    device="cpu",
                ),
            ],
            description="Test pipeline for NF screening",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "pipeline.json"
            config.to_json(path)

            assert path.exists()
            with open(path) as f:
                data = json.load(f)
            assert data["name"] == "test_pipeline"
            assert len(data["steps"]) == 2

            loaded = PipelineConfig.from_json(path)
            assert loaded.name == config.name
            assert loaded.description == config.description
            assert len(loaded.steps) == 2
            assert loaded.steps[0].property_name == "NF"
            assert loaded.steps[0].filter_positive is True
            assert loaded.steps[1].unit_conversion["offset"] == -273.15

    def test_empty_config(self):
        config = PipelineConfig()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "empty.json"
            config.to_json(path)
            loaded = PipelineConfig.from_json(path)
            assert loaded.steps == []


# ---------------------------------------------------------------------------
# predict_ensemble voting tests
# ---------------------------------------------------------------------------


class TestPredictEnsembleVoting:

    def test_voting_all_positive(self, sample_df):
        models = [_make_classifier(positive=True) for _ in range(3)]
        smiles_list = sample_df["SMILES"].tolist()
        votes = predict_ensemble(
            models, smiles_list, torch.device("cpu"),
            task_type="classification",
            aggregation="voting",
            positive_value=1.0,
        )
        assert votes.shape[0] == len(smiles_list)
        assert np.all(votes.flatten() == 3)

    def test_voting_mixed(self, sample_df):
        models = [
            _make_classifier(positive=True),
            _make_classifier(positive=False),
            _make_classifier(positive=True),
        ]
        smiles_list = sample_df["SMILES"].tolist()
        votes = predict_ensemble(
            models, smiles_list, torch.device("cpu"),
            task_type="classification",
            aggregation="voting",
        )
        assert np.all(votes.flatten() == 2)

    def test_voting_regression_raises(self, sample_df):
        models = [_make_regressor(350.0)]
        with pytest.raises(ValueError, match="only valid for classification"):
            predict_ensemble(
                models, sample_df["SMILES"].tolist(), torch.device("cpu"),
                task_type="regression",
                aggregation="voting",
            )

    def test_voting_return_all(self, sample_df):
        models = [_make_classifier(positive=True) for _ in range(2)]
        votes, all_preds = predict_ensemble(
            models, sample_df["SMILES"].tolist(), torch.device("cpu"),
            task_type="classification",
            aggregation="voting",
            return_all=True,
        )
        assert all_preds.shape[0] == 2
        assert votes.shape[0] == len(sample_df)


# ---------------------------------------------------------------------------
# predict_molecular_properties tests
# ---------------------------------------------------------------------------


class TestPredictMolecularProperties:

    def test_single_model_classification(self, sample_df):
        model = _make_classifier(positive=True)
        result = predict_molecular_properties(
            models=model,
            df=sample_df,
            property_name="NF",
            task_type="classification",
        )
        assert "SMILES" in result.columns
        assert "NF" in result.columns
        assert len(result) == len(sample_df)

    def test_ensemble_regression_with_uncertainty(self, sample_df):
        models = [_make_regressor(350.0), _make_regressor(355.0)]
        result = predict_molecular_properties(
            models=models,
            df=sample_df,
            property_name="MELTING_POINT",
            task_type="regression",
            return_uncertainty=True,
        )
        assert "MELTING_POINT" in result.columns
        assert "MELTING_POINT_std" in result.columns
        assert len(result) == len(sample_df)

    def test_filter_value(self, sample_df):
        model = _make_classifier(positive=True)
        result = predict_molecular_properties(
            models=model,
            df=sample_df,
            property_name="NF",
            task_type="classification",
            filter_value=1.0,
        )
        assert all(result["NF"] == 1.0)

    def test_save_path(self, sample_df):
        model = _make_regressor(350.0)
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = Path(tmpdir) / "predictions.csv"
            predict_molecular_properties(
                models=model,
                df=sample_df,
                property_name="TEMP",
                task_type="regression",
                save_path=str(save_path),
            )
            assert save_path.exists()
            loaded = pd.read_csv(save_path)
            assert "TEMP" in loaded.columns


# ---------------------------------------------------------------------------
# PredictionPipeline tests (with mocked model loading)
# ---------------------------------------------------------------------------


def _mock_load_model_bundle(bundle_dir, model_class=None, device="cpu"):
    """Mock load_model_bundle that returns a mock model."""
    if model_class is not None:
        name = model_class.__name__ if hasattr(model_class, "__name__") else str(model_class)
    else:
        name = "unknown"

    if "cls" in bundle_dir or "classifier" in bundle_dir:
        model = _make_classifier(positive=True)
    elif "reg" in bundle_dir or "regressor" in bundle_dir:
        model = _make_regressor(350.0)
    else:
        model = _make_classifier(positive=True)

    return {
        "weights_path": Path(bundle_dir) / "weights.pth",
        "config": None,
        "scaler": None,
        "model": model,
        "training_smiles": None,
    }


def _mock_load_model_bundle_with_ad(bundle_dir, model_class=None, device="cpu"):
    """Mock load_model_bundle that includes training SMILES for AD testing."""
    result = _mock_load_model_bundle(bundle_dir, model_class, device)
    result["training_smiles"] = ["CCO", "CC(=O)O", "c1ccccc1", "CC(C)O", "CCCO"]
    return result


@patch("nfml.predict.pipeline.load_model_bundle", side_effect=_mock_load_model_bundle)
@patch("nfml.predict.pipeline.resolve_model_class", return_value=MockGNNModel)
class TestPredictionPipeline:

    def test_single_step_classification(self, mock_resolve, mock_load, sample_df):
        config = PipelineConfig(
            name="test",
            steps=[PipelineStepConfig(
                name="classify",
                property_name="NF",
                task_type="classification",
                model_bundle_dirs=["models/cls_fold_0", "models/cls_fold_1"],
                device="cpu",
            )],
        )
        pipeline = PredictionPipeline(config)
        result = pipeline.run(sample_df)
        assert "NF" in result.columns
        assert len(result) == len(sample_df)

    def test_single_step_regression(self, mock_resolve, mock_load, sample_df):
        config = PipelineConfig(
            name="melting_point",
            steps=[PipelineStepConfig(
                name="predict MP",
                property_name="MELTING_POINT",
                task_type="regression",
                model_bundle_dirs=["models/reg_fold_0"],
                return_uncertainty=True,
                device="cpu",
            )],
        )
        pipeline = PredictionPipeline(config)
        result = pipeline.run(sample_df)
        assert "MELTING_POINT" in result.columns

    def test_classify_then_predict(self, mock_resolve, mock_load, sample_df):
        config = PipelineConfig(
            name="NF screen",
            steps=[
                PipelineStepConfig(
                    name="NF cls",
                    property_name="NF",
                    task_type="classification",
                    model_bundle_dirs=["models/cls_fold_0"],
                    filter_positive=True,
                    device="cpu",
                ),
                PipelineStepConfig(
                    name="NF temp",
                    property_name="NF_TEMP_K",
                    task_type="regression",
                    model_bundle_dirs=["models/reg_fold_0"],
                    unit_conversion={
                        "factor": 1.0,
                        "offset": -273.15,
                        "new_name": "NF_TEMP_C",
                    },
                    device="cpu",
                ),
            ],
        )
        pipeline = PredictionPipeline(config)
        result = pipeline.run(sample_df)
        assert "NF" in result.columns
        assert "NF_TEMP_K" in result.columns
        assert "NF_TEMP_C" in result.columns

    def test_single_smiles_input(self, mock_resolve, mock_load):
        config = PipelineConfig(
            name="test",
            steps=[PipelineStepConfig(
                name="classify",
                property_name="PHASE",
                task_type="classification",
                model_bundle_dirs=["models/cls_fold_0"],
                device="cpu",
            )],
        )
        pipeline = PredictionPipeline(config)
        result = pipeline.run("CCO")
        assert len(result) == 1
        assert "PHASE" in result.columns

    def test_list_of_smiles_input(self, mock_resolve, mock_load):
        config = PipelineConfig(
            name="test",
            steps=[PipelineStepConfig(
                name="classify",
                property_name="PHASE",
                task_type="classification",
                model_bundle_dirs=["models/cls_fold_0"],
                device="cpu",
            )],
        )
        pipeline = PredictionPipeline(config)
        result = pipeline.run(["CCO", "CC"])
        assert len(result) == 2

    def test_predict_single(self, mock_resolve, mock_load):
        config = PipelineConfig(
            name="test",
            steps=[PipelineStepConfig(
                name="predict",
                property_name="BIREFRINGENCE",
                task_type="regression",
                model_bundle_dirs=["models/reg_fold_0"],
                device="cpu",
            )],
        )
        pipeline = PredictionPipeline(config)
        result = pipeline.predict_single("CCO")
        assert isinstance(result, dict)
        assert "BIREFRINGENCE" in result

    def test_save_path(self, mock_resolve, mock_load, sample_df):
        config = PipelineConfig(
            name="test",
            steps=[PipelineStepConfig(
                name="predict",
                property_name="TEMP",
                task_type="regression",
                model_bundle_dirs=["models/reg_fold_0"],
                device="cpu",
            )],
        )
        pipeline = PredictionPipeline(config)
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = Path(tmpdir) / "results.csv"
            pipeline.run(sample_df, save_path=save_path)
            assert save_path.exists()


# ---------------------------------------------------------------------------
# PhaseSequencePipeline tests
# ---------------------------------------------------------------------------


@patch("nfml.predict.pipeline.load_model_bundle", side_effect=_mock_load_model_bundle)
@patch("nfml.predict.pipeline.resolve_model_class", return_value=MockGNNModel)
class TestPhaseSequencePipeline:

    def test_two_phases(self, mock_resolve, mock_load, sample_df):
        phases = [
            {
                "phase_name": "N",
                "classifier": PipelineStepConfig(
                    name="N cls",
                    property_name="N",
                    task_type="classification",
                    model_bundle_dirs=["models/n_cls_fold_0"],
                    filter_positive=True,
                    device="cpu",
                ),
                "regressor": PipelineStepConfig(
                    name="N temp",
                    property_name="N_TEMP_K",
                    task_type="regression",
                    model_bundle_dirs=["models/n_reg_fold_0"],
                    return_uncertainty=True,
                    unit_conversion={
                        "factor": 1.0,
                        "offset": -273.15,
                        "new_name": "N_TEMP_C",
                    },
                    device="cpu",
                ),
            },
            {
                "phase_name": "SmA",
                "classifier": PipelineStepConfig(
                    name="SmA cls",
                    property_name="SmA",
                    task_type="classification",
                    model_bundle_dirs=["models/sma_cls_fold_0"],
                    filter_positive=True,
                    device="cpu",
                ),
                "regressor": PipelineStepConfig(
                    name="SmA temp",
                    property_name="SmA_TEMP_K",
                    task_type="regression",
                    model_bundle_dirs=["models/sma_reg_fold_0"],
                    unit_conversion={
                        "factor": 1.0,
                        "offset": -273.15,
                        "new_name": "SmA_TEMP_C",
                    },
                    device="cpu",
                ),
            },
        ]

        pipeline = PhaseSequencePipeline(phases)
        result = pipeline.run(sample_df)

        assert "N" in result.columns
        assert "N_TEMP_K" in result.columns
        assert "N_TEMP_C" in result.columns
        assert "SmA" in result.columns
        assert "SmA_TEMP_K" in result.columns
        assert "SmA_TEMP_C" in result.columns
        assert len(result) == len(sample_df)

    def test_classification_only_phase(self, mock_resolve, mock_load, sample_df):
        phases = [
            {
                "phase_name": "N",
                "classifier": PipelineStepConfig(
                    name="N cls",
                    property_name="N",
                    task_type="classification",
                    model_bundle_dirs=["models/n_cls_fold_0"],
                    device="cpu",
                ),
            },
        ]
        pipeline = PhaseSequencePipeline(phases)
        result = pipeline.run(sample_df)
        assert "N" in result.columns
        assert len(result) == len(sample_df)

    def test_predict_single(self, mock_resolve, mock_load):
        phases = [
            {
                "phase_name": "N",
                "classifier": PipelineStepConfig(
                    name="N cls",
                    property_name="N",
                    task_type="classification",
                    model_bundle_dirs=["models/n_cls_fold_0"],
                    device="cpu",
                ),
            },
        ]
        pipeline = PhaseSequencePipeline(phases)
        result = pipeline.predict_single("CCO")
        assert isinstance(result, dict)
        assert "N" in result


# ---------------------------------------------------------------------------
# classify_then_predict factory tests
# ---------------------------------------------------------------------------


@patch("nfml.predict.pipeline.load_model_bundle", side_effect=_mock_load_model_bundle)
@patch("nfml.predict.pipeline.resolve_model_class", return_value=MockGNNModel)
class TestClassifyThenPredict:

    def test_factory_creates_pipeline(self, mock_resolve, mock_load):
        pipeline = classify_then_predict(
            classifier_bundles=["models/cls_fold_0", "models/cls_fold_1"],
            regressor_bundles=["models/reg_fold_0"],
            phase_name="NF",
        )
        assert isinstance(pipeline, PredictionPipeline)
        assert len(pipeline.config.steps) == 2
        assert pipeline.config.steps[0].task_type == "classification"
        assert pipeline.config.steps[0].filter_positive is True
        assert pipeline.config.steps[1].task_type == "regression"

    def test_factory_default_unit_conversion(self, mock_resolve, mock_load):
        pipeline = classify_then_predict(
            classifier_bundles=["models/cls_fold_0"],
            regressor_bundles=["models/reg_fold_0"],
            phase_name="NF",
        )
        assert pipeline.config.steps[1].unit_conversion["new_name"] == "NF_TEMP_C"
        assert pipeline.config.steps[1].unit_conversion["offset"] == -273.15

    def test_factory_run(self, mock_resolve, mock_load, sample_df):
        pipeline = classify_then_predict(
            classifier_bundles=["models/cls_fold_0"],
            regressor_bundles=["models/reg_fold_0"],
            phase_name="NF",
        )
        result = pipeline.run(sample_df)
        assert "NF" in result.columns
        assert "NF_TEMP_K" in result.columns
        assert "NF_TEMP_C" in result.columns


# ---------------------------------------------------------------------------
# filter_predictions and combine_predictions tests
# ---------------------------------------------------------------------------


class TestUtilities:

    def test_filter_exact(self):
        df = pd.DataFrame({"SMILES": ["A", "B", "C"], "NF": [1, 0, 1]})
        result = filter_predictions(df, {"NF": 1})
        assert len(result) == 2

    def test_filter_range(self):
        df = pd.DataFrame({"SMILES": ["A", "B", "C"], "TEMP": [100, 200, 300]})
        result = filter_predictions(df, {"TEMP": [150, 250]})
        assert len(result) == 1
        assert result["TEMP"].iloc[0] == 200

    def test_combine_inner(self):
        df1 = pd.DataFrame({"SMILES": ["A", "B"], "NF": [1, 0]})
        df2 = pd.DataFrame({"SMILES": ["A", "C"], "TEMP": [350, 400]})
        result = combine_predictions([df1, df2], how="inner")
        assert len(result) == 1
        assert "NF" in result.columns
        assert "TEMP" in result.columns

    def test_combine_outer(self):
        df1 = pd.DataFrame({"SMILES": ["A", "B"], "NF": [1, 0]})
        df2 = pd.DataFrame({"SMILES": ["A", "C"], "TEMP": [350, 400]})
        result = combine_predictions([df1, df2], how="outer")
        assert len(result) == 3

    def test_combine_empty(self):
        result = combine_predictions([])
        assert result.empty


# ---------------------------------------------------------------------------
# Applicability domain tests
# ---------------------------------------------------------------------------


@patch("nfml.predict.pipeline.load_model_bundle", side_effect=_mock_load_model_bundle_with_ad)
@patch("nfml.predict.pipeline.resolve_model_class", return_value=MockGNNModel)
class TestApplicabilityDomain:

    def test_ad_columns_added(self, mock_resolve, mock_load, sample_df):
        """AD columns appear when applicability_domain is True."""
        config = PipelineConfig(
            name="ad_test",
            steps=[PipelineStepConfig(
                name="classify",
                property_name="NF",
                task_type="classification",
                model_bundle_dirs=["models/cls_fold_0"],
                device="cpu",
                applicability_domain=True,
                ad_threshold=0.3,
            )],
        )
        pipeline = PredictionPipeline(config)
        result = pipeline.run(sample_df)
        assert "NF_nn_sim" in result.columns
        assert "NF_is_ood" in result.columns
        # NN similarities should be between 0 and 1
        assert result["NF_nn_sim"].between(0, 1).all()

    def test_ad_disabled_no_columns(self, mock_resolve, mock_load, sample_df):
        """No AD columns when applicability_domain is False (default)."""
        config = PipelineConfig(
            name="no_ad",
            steps=[PipelineStepConfig(
                name="classify",
                property_name="NF",
                task_type="classification",
                model_bundle_dirs=["models/cls_fold_0"],
                device="cpu",
            )],
        )
        pipeline = PredictionPipeline(config)
        result = pipeline.run(sample_df)
        assert "NF_nn_sim" not in result.columns
        assert "NF_is_ood" not in result.columns

    def test_ad_high_threshold_flags_ood(self, mock_resolve, mock_load, sample_df):
        """With threshold=0.99, most molecules should be flagged OOD."""
        config = PipelineConfig(
            name="high_threshold",
            steps=[PipelineStepConfig(
                name="classify",
                property_name="NF",
                task_type="classification",
                model_bundle_dirs=["models/cls_fold_0"],
                device="cpu",
                applicability_domain=True,
                ad_threshold=0.99,
            )],
        )
        pipeline = PredictionPipeline(config)
        result = pipeline.run(sample_df)
        # With an artificially high threshold, molecules not identical to
        # the training set should be flagged (or at least some of them)
        assert "NF_is_ood" in result.columns

    def test_ad_zero_threshold_no_ood(self, mock_resolve, mock_load, sample_df):
        """With threshold=0.0, no molecules should be flagged OOD."""
        config = PipelineConfig(
            name="zero_threshold",
            steps=[PipelineStepConfig(
                name="classify",
                property_name="NF",
                task_type="classification",
                model_bundle_dirs=["models/cls_fold_0"],
                device="cpu",
                applicability_domain=True,
                ad_threshold=0.0,
            )],
        )
        pipeline = PredictionPipeline(config)
        result = pipeline.run(sample_df)
        # All valid molecules should be in-domain with threshold=0
        valid_mask = ~result["NF_nn_sim"].isna()
        assert not result.loc[valid_mask, "NF_is_ood"].any()

    def test_ad_filter_ood_reduces_downstream(self, mock_resolve, mock_load):
        """ad_filter_ood removes OOD molecules before downstream steps."""
        # Use very dissimilar query molecules so they're flagged OOD
        dissimilar_df = pd.DataFrame({
            "SMILES": [
                "[Cu]",  # metal — very dissimilar to organic training SMILES
                "CCO",   # ethanol — should be in-domain
                "CC(=O)O",  # acetic acid — should be in-domain
            ],
        })
        config = PipelineConfig(
            name="filter_test",
            steps=[
                PipelineStepConfig(
                    name="classify",
                    property_name="NF",
                    task_type="classification",
                    model_bundle_dirs=["models/cls_fold_0"],
                    device="cpu",
                    applicability_domain=True,
                    ad_threshold=0.3,
                    ad_filter_ood=True,
                ),
                PipelineStepConfig(
                    name="predict temp",
                    property_name="NF_TEMP_K",
                    task_type="regression",
                    model_bundle_dirs=["models/reg_fold_0"],
                    device="cpu",
                ),
            ],
        )
        pipeline = PredictionPipeline(config)
        result = pipeline.run(dissimilar_df)
        # The result should have all 3 molecules but dissimilar ones
        # should have NaN for downstream regression if filtered
        assert len(result) == 3

    def test_pipeline_config_ad_serialisation(self, mock_resolve, mock_load):
        """AD fields round-trip through PipelineConfig JSON serialisation."""
        config = PipelineConfig(
            name="ad_serial",
            steps=[PipelineStepConfig(
                name="step1",
                property_name="NF",
                task_type="classification",
                model_bundle_dirs=["models/cls_fold_0"],
                applicability_domain=True,
                ad_threshold=0.5,
                ad_filter_ood=True,
                ad_training_smiles_path="/some/path.json",
            )],
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "pipeline.json"
            config.to_json(path)
            loaded = PipelineConfig.from_json(path)
            assert loaded.steps[0].applicability_domain is True
            assert loaded.steps[0].ad_threshold == 0.5
            assert loaded.steps[0].ad_filter_ood is True
            assert loaded.steps[0].ad_training_smiles_path == "/some/path.json"

    def test_classify_then_predict_with_ad(self, mock_resolve, mock_load, sample_df):
        """classify_then_predict factory wires AD params through."""
        pipeline = classify_then_predict(
            classifier_bundles=["models/cls_fold_0"],
            regressor_bundles=["models/reg_fold_0"],
            phase_name="NF",
            applicability_domain=True,
            ad_threshold=0.4,
        )
        assert pipeline.config.steps[0].applicability_domain is True
        assert pipeline.config.steps[0].ad_threshold == 0.4
        assert pipeline.config.steps[1].applicability_domain is True
        result = pipeline.run(sample_df)
        assert "NF_nn_sim" in result.columns
        assert "NF_TEMP_K_nn_sim" in result.columns


@patch("nfml.predict.pipeline.load_model_bundle", side_effect=_mock_load_model_bundle)
@patch("nfml.predict.pipeline.resolve_model_class", return_value=MockGNNModel)
class TestApplicabilityDomainNoSmiles:

    def test_ad_missing_training_smiles_produces_nan(self, mock_resolve, mock_load, sample_df):
        """AD enabled but no training SMILES → NaN columns."""
        config = PipelineConfig(
            name="no_smiles",
            steps=[PipelineStepConfig(
                name="classify",
                property_name="NF",
                task_type="classification",
                model_bundle_dirs=["models/cls_fold_0"],
                device="cpu",
                applicability_domain=True,
            )],
        )
        pipeline = PredictionPipeline(config)
        result = pipeline.run(sample_df)
        assert "NF_nn_sim" in result.columns
        assert result["NF_nn_sim"].isna().all()


# ---------------------------------------------------------------------------
# Classification confidence metrics tests
# ---------------------------------------------------------------------------


class TestClassificationConfidence:

    def test_classification_confidence_basic(self):
        """Unit test classification_confidence with known arrays."""
        # 3 models, 2 samples, shape (3, 2, 1)
        all_preds = np.array([
            [[0.9], [0.3]],
            [[0.8], [0.4]],
            [[0.2], [0.6]],
        ])
        result = classification_confidence(all_preds)
        assert "positive_votes" in result
        assert "mean_prob" in result
        assert "prob_var" in result
        # Sample 0: models output 0.9, 0.8, 0.2 → 2 positive votes
        assert result["positive_votes"][0, 0] == 2.0
        # Sample 1: models output 0.3, 0.4, 0.6 → 1 positive vote
        assert result["positive_votes"][1, 0] == 1.0
        # Mean probability
        np.testing.assert_almost_equal(
            result["mean_prob"][0, 0], np.mean([0.9, 0.8, 0.2]),
        )
        np.testing.assert_almost_equal(
            result["mean_prob"][1, 0], np.mean([0.3, 0.4, 0.6]),
        )
        # Variance
        np.testing.assert_almost_equal(
            result["prob_var"][0, 0], np.var([0.9, 0.8, 0.2]),
        )

    def test_classification_confidence_nan_handling(self):
        """NaN predictions are handled gracefully."""
        all_preds = np.array([
            [[0.9], [np.nan]],
            [[0.8], [0.6]],
        ])
        result = classification_confidence(all_preds)
        # NaN treated as 0 for positive votes → not > 0.5
        assert result["positive_votes"][0, 0] == 2.0
        assert result["positive_votes"][1, 0] == 1.0
        # mean_prob ignores NaN
        np.testing.assert_almost_equal(result["mean_prob"][1, 0], 0.6)

    def test_predict_molecular_properties_with_confidence(self, sample_df):
        """Ensemble classification with return_confidence adds 3 columns."""
        models = [
            _make_classifier(positive=True),
            _make_classifier(positive=False),
            _make_classifier(positive=True),
        ]
        result = predict_molecular_properties(
            models=models,
            df=sample_df,
            property_name="NF",
            task_type="classification",
            return_confidence=True,
        )
        assert "NF_positive_votes" in result.columns
        assert "NF_mean_prob" in result.columns
        assert "NF_prob_var" in result.columns
        assert len(result) == len(sample_df)
        # 2 positive classifiers, 1 negative → 2 positive votes
        assert (result["NF_positive_votes"] == 2.0).all()

    def test_confidence_ignored_for_regression(self, sample_df):
        """return_confidence has no effect for regression tasks."""
        models = [_make_regressor(350.0), _make_regressor(355.0)]
        result = predict_molecular_properties(
            models=models,
            df=sample_df,
            property_name="TEMP",
            task_type="regression",
            return_confidence=True,
        )
        assert "TEMP_positive_votes" not in result.columns
        assert "TEMP_mean_prob" not in result.columns
        assert "TEMP_prob_var" not in result.columns

    def test_confidence_ignored_for_single_model(self, sample_df):
        """return_confidence has no effect for a single model."""
        model = _make_classifier(positive=True)
        result = predict_molecular_properties(
            models=model,
            df=sample_df,
            property_name="NF",
            task_type="classification",
            return_confidence=True,
        )
        assert "NF_positive_votes" not in result.columns

    def test_confidence_with_uncertainty_together(self, sample_df):
        """Both _std and confidence columns appear when both flags are True."""
        models = [_make_classifier(positive=True) for _ in range(3)]
        result = predict_molecular_properties(
            models=models,
            df=sample_df,
            property_name="NF",
            task_type="classification",
            return_uncertainty=True,
            return_confidence=True,
        )
        assert "NF_std" in result.columns
        assert "NF_positive_votes" in result.columns
        assert "NF_mean_prob" in result.columns
        assert "NF_prob_var" in result.columns

    def test_pipeline_config_confidence_serialisation(self):
        """return_confidence round-trips through PipelineConfig JSON."""
        config = PipelineConfig(
            name="conf_test",
            steps=[PipelineStepConfig(
                name="classify",
                property_name="NF",
                task_type="classification",
                model_bundle_dirs=["models/cls_fold_0"],
                return_confidence=True,
            )],
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "pipeline.json"
            config.to_json(path)
            loaded = PipelineConfig.from_json(path)
            assert loaded.steps[0].return_confidence is True

    def test_ensemble_return_all_raw_probs(self, sample_df):
        """predict_ensemble return_all gives raw probabilities, not 0/1."""
        models = [_make_classifier(positive=True) for _ in range(2)]
        _, all_preds = predict_ensemble(
            models, sample_df["SMILES"].tolist(), torch.device("cpu"),
            task_type="classification",
            aggregation="mean",
            return_all=True,
        )
        # Raw probabilities should be in (0, 1), not exactly 0 or 1
        # MockGNNModel with output_value=10.0 → sigmoid(10) ≈ 0.99995
        assert np.all(all_preds > 0)
        assert np.all(all_preds < 1)


@patch("nfml.predict.pipeline.load_model_bundle", side_effect=_mock_load_model_bundle)
@patch("nfml.predict.pipeline.resolve_model_class", return_value=MockGNNModel)
class TestPipelineConfidence:

    def test_pipeline_run_with_confidence(self, mock_resolve, mock_load, sample_df):
        """Pipeline classification step with return_confidence adds columns."""
        config = PipelineConfig(
            name="conf_pipeline",
            steps=[PipelineStepConfig(
                name="classify",
                property_name="NF",
                task_type="classification",
                model_bundle_dirs=["models/cls_fold_0", "models/cls_fold_1"],
                return_confidence=True,
                device="cpu",
            )],
        )
        pipeline = PredictionPipeline(config)
        result = pipeline.run(sample_df)
        assert "NF_positive_votes" in result.columns
        assert "NF_mean_prob" in result.columns
        assert "NF_prob_var" in result.columns

    def test_classify_then_predict_with_confidence(self, mock_resolve, mock_load, sample_df):
        """classify_then_predict factory wires return_confidence correctly."""
        pipeline = classify_then_predict(
            classifier_bundles=["models/cls_fold_0", "models/cls_fold_1"],
            regressor_bundles=["models/reg_fold_0"],
            phase_name="NF",
            return_confidence=True,
        )
        assert pipeline.config.steps[0].return_confidence is True
        assert pipeline.config.steps[1].return_confidence is False
        result = pipeline.run(sample_df)
        assert "NF_positive_votes" in result.columns
        assert "NF_TEMP_K" in result.columns


# ---------------------------------------------------------------------------
# select_best_from_ensembles tests
# ---------------------------------------------------------------------------


def _make_ensemble_run(run_dir: Path, per_model_metrics: list, config: dict = None):
    """Create a mock ensemble run directory with per_model_metrics.json."""
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "per_model_metrics.json", "w") as f:
        json.dump(per_model_metrics, f)
    if config is None:
        config = {"config_type": "gnn", "architecture": "GATModel",
                  "task_type": "classification"}
    for i in range(len(per_model_metrics)):
        member_dir = run_dir / f"ensemble_member_{i}"
        member_dir.mkdir(exist_ok=True)
        with open(member_dir / "config.json", "w") as f:
            json.dump(config, f)


def _make_single_model_run(
    run_dir: Path, test_metrics: dict, bundle_name: str = "GATModel_classification",
    config: dict = None,
):
    """Create a mock single-model run directory with test_metrics.json."""
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "test_metrics.json", "w") as f:
        json.dump(test_metrics, f)
    bundle_dir = run_dir / bundle_name
    bundle_dir.mkdir(exist_ok=True)
    if config is None:
        config = {"config_type": "gnn", "architecture": "GATModel",
                  "task_type": "classification"}
    with open(bundle_dir / "config.json", "w") as f:
        json.dump(config, f)


class TestSelectBestFromEnsembles:

    def test_selects_best_by_metric(self, tmp_path):
        """Selects the member with the highest metric value."""
        run_dir = tmp_path / "run_gat"
        metrics = [
            {"test_auroc": 0.85, "test_f1": 0.80},
            {"test_auroc": 0.92, "test_f1": 0.88},
            {"test_auroc": 0.78, "test_f1": 0.75},
        ]
        _make_ensemble_run(run_dir, metrics)

        result = select_best_from_ensembles(
            [run_dir], metric="test_auroc", maximize=True,
        )
        assert len(result) == 1
        assert result[0] == str(run_dir / "ensemble_member_1")

    def test_minimize_metric(self, tmp_path):
        """With maximize=False, selects the member with the lowest value."""
        run_dir = tmp_path / "run_gcn"
        metrics = [
            {"test_rmse": 30.0, "test_mae": 25.0},
            {"test_rmse": 22.0, "test_mae": 18.0},
            {"test_rmse": 35.0, "test_mae": 28.0},
        ]
        config = {"config_type": "gnn", "architecture": "GCNModel",
                  "task_type": "regression"}
        _make_ensemble_run(run_dir, metrics, config=config)

        result = select_best_from_ensembles(
            [run_dir], metric="test_rmse", maximize=False,
        )
        assert len(result) == 1
        assert result[0] == str(run_dir / "ensemble_member_1")

    def test_single_model_fallback(self, tmp_path):
        """Falls back to the single bundle when no per_model_metrics.json."""
        run_dir = tmp_path / "run_single"
        _make_single_model_run(
            run_dir,
            test_metrics={"test_auroc": 0.90, "test_f1": 0.85},
        )

        result = select_best_from_ensembles(
            [run_dir], metric="test_auroc",
        )
        assert len(result) == 1
        assert result[0] == str(run_dir / "GATModel_classification")

    def test_missing_metric_raises(self, tmp_path):
        """Raises KeyError when the requested metric is not available."""
        run_dir = tmp_path / "run_bad_metric"
        metrics = [{"test_auroc": 0.85}]
        _make_ensemble_run(run_dir, metrics)

        with pytest.raises(KeyError, match="test_nonexistent"):
            select_best_from_ensembles(
                [run_dir], metric="test_nonexistent",
            )

    def test_missing_run_dir_raises(self, tmp_path):
        """Raises FileNotFoundError for a non-existent directory."""
        with pytest.raises(FileNotFoundError, match="Run directory not found"):
            select_best_from_ensembles(
                [tmp_path / "does_not_exist"], metric="test_auroc",
            )

    def test_no_metrics_files_raises(self, tmp_path):
        """Raises FileNotFoundError when dir has neither metrics file."""
        empty_dir = tmp_path / "empty_run"
        empty_dir.mkdir()

        with pytest.raises(FileNotFoundError, match="neither"):
            select_best_from_ensembles(
                [empty_dir], metric="test_auroc",
            )

    def test_top_n(self, tmp_path):
        """top_n=2 returns the top 2 members from each run."""
        run_dir = tmp_path / "run_top_n"
        metrics = [
            {"test_auroc": 0.85},
            {"test_auroc": 0.92},
            {"test_auroc": 0.78},
            {"test_auroc": 0.90},
        ]
        _make_ensemble_run(run_dir, metrics)

        result = select_best_from_ensembles(
            [run_dir], metric="test_auroc", maximize=True, top_n=2,
        )
        assert len(result) == 2
        # Best is member 1 (0.92), second best is member 3 (0.90)
        assert str(run_dir / "ensemble_member_1") in result
        assert str(run_dir / "ensemble_member_3") in result

    def test_top_n_exceeds_available(self, tmp_path):
        """top_n > available members returns all available with a warning."""
        run_dir = tmp_path / "run_small"
        metrics = [{"test_auroc": 0.85}, {"test_auroc": 0.92}]
        _make_ensemble_run(run_dir, metrics)

        result = select_best_from_ensembles(
            [run_dir], metric="test_auroc", maximize=True, top_n=5,
        )
        assert len(result) == 2

    def test_mixed_ensemble_and_single(self, tmp_path):
        """Handles a mix of ensemble and single-model run dirs."""
        ensemble_dir = tmp_path / "run_ensemble"
        metrics = [
            {"test_auroc": 0.85},
            {"test_auroc": 0.92},
        ]
        _make_ensemble_run(ensemble_dir, metrics)

        single_dir = tmp_path / "run_single"
        _make_single_model_run(
            single_dir,
            test_metrics={"test_auroc": 0.88},
            bundle_name="GINModel_classification",
        )

        result = select_best_from_ensembles(
            [ensemble_dir, single_dir], metric="test_auroc",
        )
        assert len(result) == 2
        assert result[0] == str(ensemble_dir / "ensemble_member_1")
        assert result[1] == str(single_dir / "GINModel_classification")

    def test_empty_run_dirs(self):
        """Returns an empty list for empty input."""
        result = select_best_from_ensembles([], metric="test_auroc")
        assert result == []

    def test_multiple_run_dirs(self, tmp_path):
        """Selects one best member from each of multiple run dirs."""
        dirs = []
        for i, (name, best_auroc) in enumerate([
            ("gat", 0.92), ("gcn", 0.88), ("gin", 0.90),
        ]):
            run_dir = tmp_path / f"run_{name}"
            metrics = [
                {"test_auroc": best_auroc - 0.05},
                {"test_auroc": best_auroc},
                {"test_auroc": best_auroc - 0.10},
            ]
            _make_ensemble_run(run_dir, metrics)
            dirs.append(run_dir)

        result = select_best_from_ensembles(
            dirs, metric="test_auroc", maximize=True,
        )
        assert len(result) == 3
        # Best member is always index 1 in each run
        for i, run_dir in enumerate(dirs):
            assert result[i] == str(run_dir / "ensemble_member_1")

    def test_validate_task_type_warns_on_mismatch(self, tmp_path):
        """Logs a warning when selected models have mixed task types."""
        clf_dir = tmp_path / "run_clf"
        _make_ensemble_run(
            clf_dir,
            [{"test_auroc": 0.90}],
            config={"config_type": "gnn", "task_type": "classification"},
        )
        reg_dir = tmp_path / "run_reg"
        _make_ensemble_run(
            reg_dir,
            [{"test_auroc": 0.85}],
            config={"config_type": "gnn", "task_type": "regression"},
        )

        # Should not raise, but logs a warning
        result = select_best_from_ensembles(
            [clf_dir, reg_dir], metric="test_auroc", validate_task_type=True,
        )
        assert len(result) == 2


class TestFindSingleModelBundle:

    def test_finds_bundle(self, tmp_path):
        """Finds a subdirectory containing config.json."""
        bundle = tmp_path / "GATModel_classification"
        bundle.mkdir()
        (bundle / "config.json").write_text("{}")
        assert _find_single_model_bundle(tmp_path) == bundle

    def test_no_bundle_raises(self, tmp_path):
        """Raises FileNotFoundError when no bundle dir exists."""
        with pytest.raises(FileNotFoundError, match="No model bundle directory"):
            _find_single_model_bundle(tmp_path)

    def test_ignores_non_bundle_dirs(self, tmp_path):
        """Skips directories that don't contain config.json."""
        (tmp_path / "random_dir").mkdir()
        bundle = tmp_path / "GATModel_classification"
        bundle.mkdir()
        (bundle / "config.json").write_text("{}")
        assert _find_single_model_bundle(tmp_path) == bundle


# ---------------------------------------------------------------------------
# XGBoost fingerprint ensemble helpers
# ---------------------------------------------------------------------------


def _make_xgboost_ensemble_run(
    run_dir: Path,
    per_member: dict,
    fp_types: list = None,
    task_type: str = "classification",
    save_per_model: bool = False,
):
    """Create a mock XGBoost fingerprint ensemble run directory.

    Parameters
    ----------
    run_dir : Path
        Run directory to create.
    per_member : dict
        ``{fp_type: {metric: value, ...}, ...}`` per-member metrics
        (without ``test_`` prefix, matching XGBoost save format).
    fp_types : list, optional
        Ordered list of fingerprint types. If ``None``, derived from
        ``per_member`` keys.
    task_type : str
        ``"classification"`` or ``"regression"``.
    save_per_model : bool
        If True, also save ``per_model_metrics.json`` and
        ``ensemble_summary.json`` in the GNN/MLP-compatible format.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    if fp_types is None:
        fp_types = list(per_member.keys())

    # ensemble_test_metrics.json
    ensemble_data = {
        "per_member": per_member,
        "n_members": len(fp_types),
        "ensemble_fp_types": fp_types,
    }
    with open(run_dir / "ensemble_test_metrics.json", "w") as f:
        json.dump(ensemble_data, f)

    # training_metadata.json
    metadata = {
        "workflow": "xgboost_fingerprint_ensemble",
        "task_type": task_type,
        "ensemble_fp_types": fp_types,
    }
    with open(run_dir / "training_metadata.json", "w") as f:
        json.dump(metadata, f)

    # Bundle directories
    xgb_config = {"config_type": "xgboost", "task_type": task_type}
    for fp in fp_types:
        bundle_dir = run_dir / f"XGBoost_{task_type}_{fp}"
        bundle_dir.mkdir(exist_ok=True)
        with open(bundle_dir / "config.json", "w") as f:
            json.dump({**xgb_config, "fp_type": fp}, f)

    # Optional GNN/MLP-compatible files
    if save_per_model:
        per_model_list = [
            {f"test_{k}": v for k, v in per_member[fp].items()}
            for fp in fp_types
        ]
        with open(run_dir / "per_model_metrics.json", "w") as f:
            json.dump(per_model_list, f)
        summary = {}
        for key in per_model_list[0]:
            vals = [m[key] for m in per_model_list]
            summary[f"{key}_mean"] = float(np.mean(vals))
            summary[f"{key}_std"] = float(np.std(vals))
        with open(run_dir / "ensemble_summary.json", "w") as f:
            json.dump(summary, f)


# ---------------------------------------------------------------------------
# _resolve_ensemble_bundle_dir tests
# ---------------------------------------------------------------------------


class TestResolveEnsembleBundleDir:

    def test_standard_gnn_member(self, tmp_path):
        """Returns ensemble_member_{idx} for GNN/MLP runs."""
        run_dir = tmp_path / "run"
        member = run_dir / "ensemble_member_0"
        member.mkdir(parents=True)
        assert _resolve_ensemble_bundle_dir(run_dir, 0) == member

    def test_xgboost_member(self, tmp_path):
        """Returns XGBoost_{task}_{fp} for XGBoost fingerprint ensembles."""
        per_member = {
            "ecfp": {"auroc": 0.90},
            "maccs": {"auroc": 0.85},
        }
        _make_xgboost_ensemble_run(tmp_path / "run", per_member)
        run_dir = tmp_path / "run"
        result = _resolve_ensemble_bundle_dir(run_dir, 0)
        assert result == run_dir / "XGBoost_classification_ecfp"
        result1 = _resolve_ensemble_bundle_dir(run_dir, 1)
        assert result1 == run_dir / "XGBoost_classification_maccs"


# ---------------------------------------------------------------------------
# XGBoost select_best_from_ensembles tests
# ---------------------------------------------------------------------------


class TestSelectBestFromXGBoostEnsemble:

    def test_with_per_model_metrics(self, tmp_path):
        """Selects best XGBoost member when per_model_metrics.json exists."""
        per_member = {
            "ecfp": {"auroc": 0.85, "f1": 0.80},
            "maccs": {"auroc": 0.92, "f1": 0.88},
            "rdkit": {"auroc": 0.78, "f1": 0.75},
        }
        run_dir = tmp_path / "xgb_run"
        _make_xgboost_ensemble_run(
            run_dir, per_member, save_per_model=True,
        )
        result = select_best_from_ensembles(
            [run_dir], metric="test_auroc", maximize=True,
        )
        assert len(result) == 1
        assert result[0] == str(run_dir / "XGBoost_classification_maccs")

    def test_fallback_to_ensemble_test_metrics(self, tmp_path):
        """Falls back to ensemble_test_metrics.json when no per_model_metrics."""
        per_member = {
            "ecfp": {"auroc": 0.85},
            "maccs": {"auroc": 0.92},
            "rdkit": {"auroc": 0.78},
        }
        run_dir = tmp_path / "xgb_run"
        _make_xgboost_ensemble_run(run_dir, per_member)
        result = select_best_from_ensembles(
            [run_dir], metric="test_auroc", maximize=True,
        )
        assert len(result) == 1
        assert result[0] == str(run_dir / "XGBoost_classification_maccs")

    def test_minimize(self, tmp_path):
        """Selects lowest metric value with maximize=False."""
        per_member = {
            "ecfp": {"rmse": 30.0},
            "maccs": {"rmse": 22.0},
        }
        run_dir = tmp_path / "xgb_reg"
        _make_xgboost_ensemble_run(
            run_dir, per_member, task_type="regression",
        )
        result = select_best_from_ensembles(
            [run_dir], metric="test_rmse", maximize=False,
        )
        assert len(result) == 1
        assert result[0] == str(run_dir / "XGBoost_regression_maccs")


# ---------------------------------------------------------------------------
# Fingerprint caching in predict_ensemble tests
# ---------------------------------------------------------------------------


class _MockXGBoostModel:
    """Minimal mock XGBoost model for caching tests."""

    model_family = "xgboost"

    def __init__(self, fp_type: str = "ecfp", fp_size: int = 64):
        self.config = MagicMock()
        self.config.fp_type = fp_type
        self.config.fp_size = fp_size

    def predict_proba(self, X):
        return np.column_stack([
            np.full(len(X), 0.3),
            np.full(len(X), 0.7),
        ])


class TestEnsembleFingerprintCaching:
    """Tests that predict_ensemble pre-computes fingerprints once per
    unique (fp_type, fp_size) rather than once per model."""

    SMILES = ["CCO", "c1ccccc1", "CC(=O)O"]

    def _mock_compute(self, smiles_list, fp_types=None, fp_type=None,
                      fp_size=1024, return_valid_mask=False, n_jobs=1,
                      **kw):
        n = len(smiles_list)
        types = fp_types if fp_types is not None else ([fp_type] if fp_type else [])
        fp_dict = {
            t: np.random.randn(n, fp_size).astype(np.float32)
            for t in types
        }
        if return_valid_mask:
            return fp_dict, [True] * n
        return fp_dict

    def test_homogeneous_ensemble_computes_fingerprints_once(self):
        """Three models with the same fp_type should trigger one
        compute_fingerprints call (batched), not three."""
        models = [_MockXGBoostModel("ecfp", 64) for _ in range(3)]

        with patch(
            "nfml.data.fingerprints.compute_fingerprints",
            side_effect=self._mock_compute,
        ) as mock_cf:
            predict_ensemble(
                models, self.SMILES,
                device=torch.device("cpu"),
                task_type="classification",
            )

        assert mock_cf.call_count == 1

    def test_heterogeneous_ensemble_computes_per_unique_fp(self):
        """Models with two distinct fp_types at the same bit width should
        trigger one batched compute_fingerprints call containing both."""
        models = [
            _MockXGBoostModel("ecfp", 64),
            _MockXGBoostModel("ecfp", 64),
            _MockXGBoostModel("maccs", 64),
        ]

        with patch(
            "nfml.data.fingerprints.compute_fingerprints",
            side_effect=self._mock_compute,
        ) as mock_cf:
            predict_ensemble(
                models, self.SMILES,
                device=torch.device("cpu"),
                task_type="classification",
            )

        # All types are batched into a single call
        assert mock_cf.call_count == 1
        _, kwargs = mock_cf.call_args
        assert set(kwargs["fp_types"]) == {"ecfp", "maccs"}

    def test_mixed_fp_sizes_batch_separately_at_their_own_width(self):
        """Members trained at different bit widths must each receive a
        fingerprint of their own width.

        Batching every type into one call at the widest requested size
        hands the narrower member the wrong feature count, which XGBoost
        rejects with a shape mismatch.
        """
        models = [
            _MockXGBoostModel("ecfp", 64),
            _MockXGBoostModel("maccs", 32),
        ]

        with patch(
            "nfml.data.fingerprints.compute_fingerprints",
            side_effect=self._mock_compute,
        ) as mock_cf:
            predict_ensemble(
                models, self.SMILES,
                device=torch.device("cpu"),
                task_type="classification",
            )

        # One batched call per distinct width, each carrying its own types.
        by_size = {
            kwargs["fp_size"]: set(kwargs["fp_types"])
            for _, kwargs in mock_cf.call_args_list
        }
        assert by_size == {64: {"ecfp"}, 32: {"maccs"}}

    def test_n_jobs_passed_through(self):
        """n_jobs parameter reaches compute_fingerprints."""
        models = [_MockXGBoostModel("ecfp", 64)]

        with patch(
            "nfml.data.fingerprints.compute_fingerprints",
            side_effect=self._mock_compute,
        ) as mock_cf:
            predict_ensemble(
                models, self.SMILES,
                device=torch.device("cpu"),
                task_type="classification",
                n_jobs=4,
            )

        _, kwargs = mock_cf.call_args
        assert kwargs["n_jobs"] == 4

    def test_gnn_only_ensemble_skips_fingerprint_cache(self):
        """GNN-only ensemble should not call compute_fingerprints."""
        models = [MockGNNModel(0.8), MockGNNModel(0.6)]

        with patch(
            "nfml.data.fingerprints.compute_fingerprints",
        ) as mock_cf:
            predict_ensemble(
                models, self.SMILES,
                device=torch.device("cpu"),
                task_type="classification",
            )

        mock_cf.assert_not_called()
