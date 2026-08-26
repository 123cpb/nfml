# Configs

One YAML per published NF run. Each file states only what differs from the
constants in `scripts/train_nf.py`'s `DEFAULTS`; the header comment names the run
under `runs/nf_paper_final/` that it reproduces.

```bash
python scripts/train_nf.py --config configs/gat_classification_random.yaml
```

Naming is `{architecture}_{task}_{split}.yaml`, giving 24 GNN configs
(`gat`, `gat2`, `gcn`, `gg`, `gin`, `transformer` × `classification`, `regression`
× `random`, `scaffold`) plus 4 `xgb_*`.

## Shared constants

Identical across every published run, so they live in `DEFAULTS` rather than in
28 files:

| Key | Value |
|---|---|
| `data_path` | `data/nf_db.xlsx` |
| `transition` | `NF` |
| `deduplicate` | `false` |
| `seed` | `42` |
| `test_ratio` | `0.1` |
| `n_splits` | `5` |
| `n_repeats` | `3` |
| `epochs_search` / `epochs_final` | `500` (GNN) |
| `early_stopping_patience` | `35` (GNN) |
| `n_ensemble` | `30` (GNN) |
| `stratify_split` | `false` |

## The per-task pattern

| task | split | `cv_split_strategy` | `target_col` | `loss` | `early_stopping_metric` |
|---|---|---|---|---|---|
| classification | random | `stratified` | `PHASE_PRESENCE` | `BCELoss` | `val_auroc` |
| classification | scaffold | `scaffold` | `PHASE_PRESENCE` | `BCELoss` | `val_auroc` |
| regression | random | `repeated_kfold` | `TRANS_TEMP` | `MSELoss` | `val_loss` |
| regression | scaffold | `scaffold` | `TRANS_TEMP` | `MSELoss` | `val_loss` |

Regression sets `dropna_target: true` — only molecules that actually show the
transition carry a `TRANS_TEMP`.

`cv_split_strategy: stratified` is written as the training scripts had it;
`run_full_workflow` upgrades it to `repeated_stratified` at `n_repeats: 3`, which
is what the run metadata records.

## Deliberate outliers

These are reproduced as published rather than normalised, so that every config
reruns its paper counterpart faithfully:

- **`gcn_regression_random`** — `n_trials: 200`, where the other five
  regression+random runs used 100.
- **`xgb_classification_scaffold`** — `n_trials: 300`, where the other three
  XGBoost runs used 100.
- **`xgb_regression_scaffold`** — screens 28 candidate fingerprints; the other
  three screen 12.
- **Regression + scaffold (GNN)** — `n_trials: 200` for all six architectures,
  against 100 for their classification counterparts.

## A note on `stratify_split`

lcdl carried six scripts suffixed `_no_stratify` which passed
`stratify_split=False` explicitly. That is the library default, so those scripts
behaved identically to their unsuffixed siblings apart from the trial count. The
name is misleading and is not carried over: no config sets `stratify_split`, and
every published run used `false`.

## Overrides

Any budget knob can be overridden on the command line, which is how the smoke
tests run in seconds instead of days:

```bash
python scripts/train_nf.py --config configs/gcn_classification_random.yaml \
    --n-trials 1 --epochs-search 2 --epochs-final 2 --n-ensemble 2 \
    --output-dir runs/smoke
```

Unknown keys in a config are an error, not a warning — a typo that silently fell
back to a default would cost a full training run.
