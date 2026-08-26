"""Guards on configs/*.yaml.

Stage 3 generated these from each published run's ``training_metadata.json``
rather than from lcdl's script constants, because the constants had drifted
away from the runs they supposedly produced. That check should not have been a
one-off: these tests re-verify the correspondence whenever the reference runs
are available.
"""
import json

import pytest
import yaml

from conftest import REFERENCE_RUNS, requires_reference_runs
from nfml.utils.io import resolve_model_class
from train_nf import DEFAULTS, REQUIRED, load_config

CONFIG_DIR = None  # set below from repo_root at collection time


def _config_files():
    from conftest import REPO_ROOT
    return sorted((REPO_ROOT / "configs").glob("*.yaml"))


CONFIG_FILES = _config_files()
TRAIN_CONFIGS = [f for f in CONFIG_FILES if f.name != "vae_nf.yaml"]

# Regression architectures were saved under the alias names that Stage 2
# dropped from the package namespace; resolve_model_class maps them back.
CANONICAL = {
    "EnhancedPredictor": "EnhancedModel",
    "GCNPredictor": "GCNModel",
    "GINPredictor": "GINModel",
    "GatedGraphPredictor": "GatedGraphModel",
    "TransformerPredictor": "TransformerModel",
}


def test_configs_exist():
    assert len(TRAIN_CONFIGS) == 28, f"expected 28 training configs, got {len(TRAIN_CONFIGS)}"


@pytest.mark.parametrize("path", TRAIN_CONFIGS, ids=lambda p: p.stem)
class TestConfigValidity:
    def test_loads(self, path):
        assert load_config(path)

    def test_required_keys_present(self, path):
        raw = yaml.safe_load(path.read_text())
        assert REQUIRED <= set(raw), f"missing {REQUIRED - set(raw)}"

    def test_model_resolves(self, path):
        cfg = load_config(path)
        if cfg["model"] == "XGBoost":
            pytest.skip("XGBoost is not a class in nfml.models")
        assert resolve_model_class(cfg["model"])

    def test_task_type_valid(self, path):
        assert load_config(path)["task_type"] in ("classification", "regression")

    def test_regression_drops_missing_targets(self, path):
        """Regression must set dropna_target — only some molecules have a
        transition temperature, and training on NaN silently poisons the loss."""
        cfg = load_config(path)
        if cfg["task_type"] == "regression":
            assert cfg["dropna_target"] is True
            assert cfg["target_col"] == "TRANS_TEMP"
        else:
            assert cfg["target_col"] == "PHASE_PRESENCE"

    def test_gnn_configs_set_loss_and_metric(self, path):
        cfg = load_config(path)
        if cfg["model"] == "XGBoost":
            return
        expected_loss = "BCELoss" if cfg["task_type"] == "classification" else "MSELoss"
        expected_metric = (
            "val_auroc" if cfg["task_type"] == "classification" else "val_loss"
        )
        assert cfg["loss"] == expected_loss
        assert cfg["early_stopping_metric"] == expected_metric

    def test_names_its_reference_run(self, path):
        """Each config records the published run it reproduces."""
        header = path.read_text()
        assert "# Reproduces: runs/nf_paper_final/" in header


class TestConfigValidation:
    def test_unknown_key_raises(self, tmp_path):
        """A typo must fail loudly rather than silently taking a default."""
        bad = tmp_path / "bad.yaml"
        bad.write_text(
            "model: GCNModel\ntask_type: classification\n"
            "target_col: PHASE_PRESENCE\nsplit_strategy: random\n"
            "cv_split_strategy: stratified\nn_trials: 5\nn_trails: 5\n"
        )
        with pytest.raises(ValueError, match="unknown config key"):
            load_config(bad)

    def test_missing_required_key_raises(self, tmp_path):
        bad = tmp_path / "bad.yaml"
        bad.write_text("model: GCNModel\ntask_type: classification\n")
        with pytest.raises(ValueError, match="missing required key"):
            load_config(bad)

    def test_invalid_task_type_raises(self, tmp_path):
        bad = tmp_path / "bad.yaml"
        bad.write_text(
            "model: GCNModel\ntask_type: nonsense\ntarget_col: X\n"
            "split_strategy: random\ncv_split_strategy: stratified\nn_trials: 5\n"
        )
        with pytest.raises(ValueError, match="task_type must be"):
            load_config(bad)

    def test_stratify_split_defaults_false(self):
        """Every published run used stratify_split=False.

        lcdl's six '_no_stratify' scripts passed it explicitly, which was a
        no-op against the library default. Flipping this default would
        silently change every config's behaviour.
        """
        assert DEFAULTS["stratify_split"] is False


def _run_metadata(path):
    """The training_metadata.json for the run a config names."""
    run_name = next(
        line.split("/")[-1].strip()
        for line in path.read_text().splitlines()
        if line.startswith("# Reproduces:")
    )
    return json.loads((REFERENCE_RUNS / run_name / "training_metadata.json").read_text())


@requires_reference_runs
@pytest.mark.parametrize("path", TRAIN_CONFIGS, ids=lambda p: p.stem)
def test_config_matches_published_run(path):
    """Each config still reproduces the run it claims to."""
    cfg, meta = load_config(path), _run_metadata(path)

    assert cfg["task_type"] == meta["task_type"]
    assert cfg["split_strategy"] == meta["split_strategy"]
    assert cfg["n_splits"] == meta["n_splits"]

    if cfg["model"] == "XGBoost":
        assert cfg["n_trials"] == meta["n_trials_per_fp"]
        assert cfg["top_n"] == meta["top_n"]
        assert cfg["fp_size"] == meta["fp_size"]
        assert cfg["candidate_fp_types"] == meta["candidate_fp_types"]
        assert cfg["class_weight"] == meta.get("class_weight")
    else:
        recorded = meta["model_class"]
        assert cfg["model"] == CANONICAL.get(recorded, recorded)
        assert cfg["n_trials"] == meta["n_trials"]
        assert cfg["n_repeats"] == meta["n_repeats"]
        assert cfg["n_ensemble"] == meta["n_ensemble"]
        assert cfg["early_stopping_metric"] == meta["early_stopping_metric"]
        assert cfg["early_stopping_patience"] == meta["early_stopping_patience"]


@requires_reference_runs
def test_every_published_run_has_a_config():
    """No published run is left without a config to reproduce it."""
    claimed = {
        line.split("/")[-1].strip()
        for path in TRAIN_CONFIGS
        for line in path.read_text().splitlines()
        if line.startswith("# Reproduces:")
    }
    published = {
        d.name for d in REFERENCE_RUNS.iterdir()
        if d.is_dir() and (d / "training_metadata.json").exists()
        and json.loads((d / "training_metadata.json").read_text()).get("task_type")
        != "generation"
    }
    assert published - claimed == set(), f"runs without a config: {published - claimed}"
