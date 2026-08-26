"""Numerical parity against the published NF results.

The port's central claim is that it changed no numerics. These tests prove it
by **replay**: every published run saved its held-out test SMILES alongside the
raw per-member predictions, so the ported code can be run over the same inputs
and compared against the same outputs — no retraining, no training
stochasticity, no dependence on Optuna's sampler or CUDA determinism.

That is both cheaper and far more sensitive than retraining and comparing
aggregate metrics: each run contributes thousands of individual predictions
rather than five summary numbers.

Tolerances reflect JSON's ~7 significant digits, not expected drift. Measured
worst case at the time of writing: 1.5e-06 (classification probabilities) and
3.1e-05 on regression values of order 350 K.

Requires the reference run archive; see tests/conftest.py.
"""
import json
import os

import numpy as np
import pytest
import torch

from conftest import REFERENCE_RUNS, reference_run_dirs, requires_reference_runs
from nfml.predict.inference import predict_single_model
from nfml.utils.io import load_model_bundle

pytestmark = pytest.mark.parity

RUN_DIRS = reference_run_dirs()

# JSON round-trip of float32 costs ~1e-7 relative; regression values are of
# order 1e2-1e3, so an absolute floor is needed alongside the relative one.
ATOL = 1e-4
RTOL = 1e-5

# How many ensemble members to replay per run. The archive holds ~720 bundles
# and the weights are read over a slow mount, so checking every one takes
# ~15 minutes — too slow to sit in the default test run. Three members per run
# still covers all 28 runs and every architecture; set NFML_PARITY_MEMBERS=all
# for the exhaustive sweep.
_MEMBERS_ENV = os.environ.get("NFML_PARITY_MEMBERS", "3")
PARITY_MEMBERS = None if _MEMBERS_ENV.lower() == "all" else int(_MEMBERS_ENV)


def _saved(run_dir):
    return json.loads((run_dir / "test_predictions.json").read_text())


def _member_dirs(run_dir):
    """Bundle directories for a run, in the order predictions were saved."""
    from nfml.predict.pipeline import _discover_ensemble_bundle_dirs

    return _discover_ensemble_bundle_dirs(run_dir)


def _predict(bundle_dir, smiles, task_type):
    """Replay one bundle over the saved test SMILES.

    ``_skip_round=True`` matters: without it classification returns rounded
    class labels while the artifacts store probabilities, which looks like a
    total mismatch and is merely a different representation.

    XGBoost members each carry their own fingerprint type and width, so those
    must come from the model's config rather than the function defaults —
    ``predict_ensemble`` reads them per member, ``predict_single_model`` does
    not.
    """
    bundle = load_model_bundle(str(bundle_dir))
    model, config = bundle["model"], bundle["config"]
    kwargs = {}
    fp_type = getattr(config, "fp_type", None)
    if fp_type is not None:
        kwargs = {"fp_type": fp_type, "fp_size": getattr(config, "fp_size", 2048)}
    return predict_single_model(
        model, smiles, torch.device("cpu"),
        task_type=task_type, scaler=bundle["scaler"], _skip_round=True, **kwargs,
    ).flatten()


@requires_reference_runs
@pytest.mark.parametrize("run_dir", RUN_DIRS, ids=lambda d: d.name[:48])
class TestPredictionParity:
    def test_saved_artifacts_are_well_formed(self, run_dir):
        saved = _saved(run_dir)
        n = saved["n_samples"]
        assert len(saved["smiles"]) == n
        assert len(saved["actuals"]) == n
        assert len(saved["predictions"]) == n
        per_member = np.array(saved["per_member_predictions"])
        assert per_member.shape[1] == n

    def test_bundle_count_matches_saved_rows(self, run_dir):
        """One saved prediction row per ensemble member."""
        reference = np.array(_saved(run_dir)["per_member_predictions"])
        assert len(_member_dirs(run_dir)) == reference.shape[0]

    def test_per_member_predictions_reproduce(self, run_dir):
        """Ensemble members reproduce their published predictions.

        Checks the first ``PARITY_MEMBERS`` members by default; set
        NFML_PARITY_MEMBERS=all to replay every one.
        """
        saved = _saved(run_dir)
        reference = np.array(saved["per_member_predictions"])
        smiles, task_type = saved["smiles"], saved["task_type"]
        bundle_dirs = _member_dirs(run_dir)
        if PARITY_MEMBERS is not None:
            bundle_dirs = bundle_dirs[:PARITY_MEMBERS]

        for i, bundle_dir in enumerate(bundle_dirs):
            got = _predict(bundle_dir, smiles, task_type)
            # allclose combines atol and rtol; the relative term is what
            # carries regression values of order 1e3, where float32's own
            # quantum (~1.5e-4) already exceeds any sensible absolute bound.
            assert np.allclose(got, reference[i], atol=ATOL, rtol=RTOL), (
                f"member {i} diverged: max|diff|="
                f"{np.nanmax(np.abs(got - reference[i])):.3e}"
            )

    def test_ensemble_aggregate_reproduces(self, run_dir):
        """The aggregation over members matches the published values too.

        The two families aggregate classification differently, and both are
        reproduced here:

        * GNN (``run_full_workflow``) stores ``round(mean(probabilities))``.
        * XGBoost (``run_xgboost_ensemble_workflow``) stores a **majority
          vote** — each member's probability is rounded first, then thresholded
          at ``ceil(n/2)``. Stage 3 moved that logic into the library, so it is
          worth pinning.

        Regression stores the mean, equal to the mean of the individually
        inverse-transformed members because StandardScaler's inverse is affine.
        """
        saved = _saved(run_dir)
        per_member = np.array(saved["per_member_predictions"])
        predictions = np.array(saved["predictions"])
        is_xgboost = "XGBoost" in run_dir.name

        if saved["task_type"] == "classification":
            assert np.allclose(
                np.array(saved["probabilities"]), per_member.mean(axis=0),
                atol=ATOL, rtol=RTOL,
            )
            if is_xgboost:
                votes = np.sum(np.round(per_member) == 1.0, axis=0)
                expected = (votes >= np.ceil(per_member.shape[0] / 2)).astype(float)
            else:
                expected = np.round(per_member.mean(axis=0))
            assert np.allclose(predictions, expected, atol=ATOL, rtol=RTOL)
        else:
            assert np.allclose(
                predictions, per_member.mean(axis=0), atol=ATOL, rtol=RTOL
            )

    def test_metrics_recompute_from_saved_predictions(self, run_dir):
        """test_metrics.json is reproducible from the saved predictions.

        This exercises the ported metric functions against the published
        numbers, independently of the models.
        """
        from nfml.train.metrics import classification_metrics, regression_metrics

        saved = _saved(run_dir)
        metrics_path = run_dir / "test_metrics.json"
        if not metrics_path.exists():
            pytest.skip("run has no test_metrics.json")
        published = json.loads(metrics_path.read_text())

        actuals = np.array(saved["actuals"])
        predictions = np.array(saved["predictions"])

        if saved["task_type"] == "classification":
            recomputed = classification_metrics(
                actuals, predictions, y_prob=np.array(saved["probabilities"])
            )
        else:
            recomputed = regression_metrics(actuals, predictions)

        compared = 0
        for key, value in recomputed.items():
            published_value = published.get(f"test_{key}")
            if published_value is None:
                continue
            assert np.isclose(value, published_value, atol=1e-4, rtol=1e-4), (
                f"{key}: recomputed {value} vs published {published_value}"
            )
            compared += 1
        assert compared > 0, "no overlapping metrics to compare"


@requires_reference_runs
def test_all_families_covered():
    """Parity spans GNN classification, GNN regression and XGBoost."""
    task_types, families = set(), set()
    for run_dir in RUN_DIRS:
        saved = _saved(run_dir)
        task_types.add(saved["task_type"])
        families.add("xgboost" if "XGBoost" in run_dir.name else "gnn")
    assert task_types == {"classification", "regression"}
    assert families == {"gnn", "xgboost"}


@requires_reference_runs
class TestGenerationSmoke:
    """Load the published VAE and sample from it.

    Valid molecules are rare — roughly 1% of draws — which is why the original
    sampler ran with 10,000,000 loops. The assertion is therefore that
    everything returned is valid, never that something is returned.
    """

    def _vae_bundle(self):
        bundle = REFERENCE_RUNS / "nf_vae" / "VAE_generation"
        if not bundle.is_dir():
            pytest.skip("no VAE run in the reference archive")
        return bundle

    def test_vae_bundle_loads(self):
        from nfml.models.vae import VAE

        loaded = load_model_bundle(str(self._vae_bundle()))
        assert isinstance(loaded["model"], VAE)
        assert loaded["config"].x_dim > 0

    def test_sampled_smiles_are_valid(self):
        from rdkit import Chem

        from nfml.data.vae_featurisation import coders, vae_featurise
        from nfml.data.loading import process_exp_data
        from nfml.predict.inference import sample_vae_latent_space

        data_path = REFERENCE_RUNS.parent.parent / "data" / "nf_db.xlsx"
        if not data_path.exists():
            pytest.skip("nf_db.xlsx not available alongside the reference runs")

        loaded = load_model_bundle(str(self._vae_bundle()))
        vae, config = loaded["model"], loaded["config"]

        df = process_exp_data(str(data_path), transition="NF", deduplicate=True)
        _, _, bond_encoder, bond_decoder = coders(
            [m for m in df["RDKIT_MOL"].tolist() if m is not None]
        )
        _, atom_decoder, _, _ = coders(
            [m for m in df["RDKIT_MOL"].tolist() if m is not None]
        )
        _, row_dim, col_dim, out_dim, atom_labels = vae_featurise(
            df, bond_encoder, max_length=120
        )
        # The featurisation must reproduce the shape the VAE was trained at.
        assert out_dim == config.x_dim

        torch.manual_seed(0)
        sampled = sample_vae_latent_space(
            vae=vae, n_samples=100, z_dim=config.z_dim, max_size=120,
            atom_labels=atom_labels, row_dim=row_dim,
            col_dim=config.x_dim // row_dim,
            atom_decoder=atom_decoder, bond_decoder=bond_decoder,
            device=torch.device("cpu"),
        )
        assert list(sampled.columns) == ["SMILES"]
        for smiles in sampled["SMILES"]:
            assert Chem.MolFromSmiles(smiles) is not None, f"invalid: {smiles}"
            assert "." not in smiles, f"fragmented: {smiles}"
