# nfml

Machine learning for the computational discovery of **ferroelectric nematic
(N<sub>F</sub>)** liquid crystals.

The package does two things. It **predicts N<sub>F</sub> properties** — whether a
molecule exhibits the N<sub>F</sub> phase (classification) and at what
temperature it transitions (regression) — using graph neural networks and
XGBoost fingerprint ensembles. And it **generates candidate molecules** by
sampling the latent space of a variational autoencoder trained on known
liquid crystals.

## Installation

Requires Python 3.10 or newer.

```bash
git clone https://github.com/123cpb/nfml.git
cd nfml
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

`torch` and `torch-geometric` dominate the download. For GPU training, install
the PyTorch build matching your CUDA version first (see
[pytorch.org](https://pytorch.org)), then run the command above.

## Data

`data/` contains:

| File | What it is |
|---|---|
| `nf_list_shareable.csv` | 816 liquid crystals with literature phase-transition annotations |
| `Set_A_random_split.xlsx` | candidate molecules with predicted N<sub>F</sub> temperatures, per architecture |
| `set_B_scaffold_split.xlsx` | candidates with ensemble predictions, uncertainty and applicability-domain flags |

**The full training set used for the published models is not redistributable and
is not included here.** The configs default to `data/nf_db.xlsx`, which you will
need to supply. Point them at the shareable list instead with:

```bash
python scripts/train_nf.py --config configs/gat_classification_random.yaml \
    --data-path data/nf_list_shareable.csv
```

Any source works provided it has a `SMILES` column and a phase-transition
column; `nfml.data.process_exp_data` parses the transition strings into the
`PHASE_PRESENCE` and `TRANS_TEMP` columns the models train on. Models trained on
the shareable list will not reproduce the published numbers exactly, since it is
a smaller set.

## Usage

Three entry points, all driven by YAML configs.

### Training

```bash
# GNN classifier — does the molecule show the NF phase?
python scripts/train_nf.py --config configs/gat_classification_random.yaml

# GNN regressor — at what temperature does it transition?
python scripts/train_nf.py --config configs/gcn_regression_scaffold.yaml

# XGBoost fingerprint ensemble
python scripts/train_nf.py --config configs/xgb_classification_random.yaml
```

Each run writes a timestamped directory under `runs/` containing one model
bundle per ensemble member, the held-out test metrics and predictions, the
best hyperparameters, and the full training metadata.

A full run is a large job — up to 200 Optuna trials of 5-fold cross-validation
at 500 epochs, then a 30-member ensemble. Every budget knob can be overridden,
which is how you check a config end to end in seconds:

```bash
python scripts/train_nf.py --config configs/gat_classification_random.yaml \
    --n-trials 1 --epochs-search 2 --epochs-final 2 --n-ensemble 2 \
    --output-dir runs/smoke
```

### Generation

```bash
# train a VAE on the dataset
python scripts/generate_nf.py train --config configs/vae_nf.yaml

# sample candidate molecules from a trained VAE
python scripts/generate_nf.py sample --config configs/vae_nf.yaml \
    --bundle runs/<vae_run>/VAE_generation
```

Chemically valid molecules are a small fraction of draws, so sampling runs are
long. Results are checkpointed every `flush_every` iterations, so a run can be
interrupted without losing work.

### Prediction

```bash
# every member of one trained run, with uncertainty
python scripts/predict_nf.py ensemble \
    --run-dir runs/<training_run> \
    --input candidates.xlsx --output predictions.csv \
    --applicability-domain

# filter with the classifier, then predict temperature for the positives
python scripts/predict_nf.py pipeline \
    --classifier-run runs/<classification_run> \
    --regressor-run runs/<regression_run> \
    --input candidates.xlsx --output predictions.csv
```

`--applicability-domain` flags molecules whose nearest Tanimoto neighbour in the
training set falls below a threshold — a molecule far outside the training
distribution will still receive a prediction, and this is how you know not to
trust it.

## Configs

`configs/` holds one file per model configuration: six GNN architectures
(`gat`, `gat2`, `gcn`, `gg`, `gin`, `transformer`) × two tasks
(`classification`, `regression`) × two splitting strategies (`random`,
`scaffold`), plus four XGBoost variants and one VAE.

Scaffold splitting keeps molecules sharing a Bemis–Murcko scaffold in the same
fold. It is the harder and more honest evaluation: random splits let close
analogues sit on both sides of the split and flatter the model.

Each config states only what differs from the shared defaults in
`scripts/train_nf.py`. See [configs/README.md](configs/README.md) for the full
scheme. Unknown keys are rejected rather than silently ignored.

## Layout

```
nfml/                  the package
  data/                loading, splitting, fingerprints, featurisation
  models/              GNN architectures, VAE, XGBoost wrapper, configs
  train/               k-fold CV, Optuna search, training workflows
  predict/             inference, ensembles, uncertainty, pipelines
  generate/            VAE sampling and generated-molecule storage
  utils/               model bundles, serialisation, experiment tracking
scripts/               three config-driven entry points
configs/               one YAML per model configuration
tests/                 test suite
```

## Model bundles

A trained model is saved as a directory, not a loose weights file:

```
bundle/
  weights.pth           state dict (GNN and VAE) — or model.joblib (XGBoost)
  config.json           architecture and hyperparameters, incl. config_type
  scaler.pkl            fitted target scaler (regression only)
  training_smiles.json  training set, for applicability-domain checks
```

`nfml.utils.io.load_model_bundle` reads the directory and reconstructs the
model, so weights and the configuration that produced them cannot drift apart.

## Tests

```bash
pytest tests/                  # everything
pytest tests/ -m "not parity"  # skip checks needing the reference archive
```

Some tests replay published results and need a run archive that is not part of
this repository; they skip with a clear reason when it is absent. See
[tests/README.md](tests/README.md).

## License

Released under the [MIT License](LICENSE).
