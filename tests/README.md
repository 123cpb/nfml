# Tests

```bash
pytest tests/                  # everything
pytest tests/ -m "not parity"  # skip the replay checks (what a fresh clone runs)
pytest tests/ -q -rs           # show why anything skipped
```

## Layout

| File | Covers |
|---|---|
| `test_splitting.py` | random / scaffold / stratified splitting |
| `test_featurisation.py` | GNN graph featurisation |
| `test_conformer_cache.py` | 3D conformer caching |
| `test_kfold.py` | k-fold CV, early stopping, class weighting |
| `test_xgboost.py` | XGBoost wrapper, k-fold, ensembles |
| `test_pipeline.py` | inference pipelines, applicability domain |
| `test_vae.py` | VAE featurisation, loss, training, bundles |
| `test_bundle_roundtrip.py` | save/load for GNN, VAE, XGBoost; legacy aliases |
| `test_configs.py` | every `configs/*.yaml` matches the run it reproduces |
| `test_import_hygiene.py` | no plotting stack, lazy root import, no MLP |
| `test_parity.py` | replay of published predictions |

`test_vae.py`, `test_import_hygiene.py`, `test_configs.py`,
`test_bundle_roundtrip.py` and `test_parity.py` are new — the rest were ported
from lcdl.

## Reference runs

`test_parity.py`, and the strictest checks in `test_configs.py`, replay the
published NF results. Those live in the ~25 GB run archive, which is not part of
this repository, so the tests **skip** when it is absent:

```
SKIPPED [1] reference runs not available at ... (set NFML_REFERENCE_RUNS to enable parity checks)
```

Point them somewhere else with:

```bash
NFML_REFERENCE_RUNS=/path/to/nf_paper_final pytest tests/
```

The default location is set in `conftest.py`.

## How parity is checked

Each published run saved its held-out test SMILES **and** the raw per-member
predictions. Parity replays those SMILES through the ported bundles and compares
against the saved values — no retraining.

This is deliberate. Retraining a single run costs days (100–200 Optuna trials ×
15 fold-trainings × 500 epochs), and any divergence would be ambiguous between a
port bug and ordinary run-to-run variation from Optuna's sampler, CUDA
nondeterminism, or dependency drift. Replay isolates the port: same inputs, same
weights, so any difference is the code.

It is also more sensitive. A run contributes thousands of individual predictions
rather than five aggregate metrics.

Tolerances (`atol=1e-4`, `rtol=1e-5`) are set by float32's precision as it
survives a JSON round trip, not by expected drift. The relative term is what
matters for regression: at transition temperatures of order 10³, float32's own
quantum is already ~1.5e-4, which no absolute bound could sit below.

By default each run replays its **first three** ensemble members. The archive
holds ~720 bundles whose weights are read over a slow mount, so the exhaustive
sweep takes ~15 minutes against ~2 for the sampled one, while covering the same
28 runs and the same architectures. For the full sweep:

```bash
NFML_PARITY_MEMBERS=all pytest tests/test_parity.py
```

Two details matter when reading these tests:

- `predict_single_model` is called with `_skip_round=True`. Without it,
  classification returns rounded class labels while the artifacts store
  probabilities — which looks like a total mismatch and is only a difference of
  representation.
- XGBoost members each carry their own fingerprint type and width, so those come
  from `model.config`. `predict_ensemble` reads them per member automatically;
  `predict_single_model` does not, and defaults to 2048-bit ECFP.
