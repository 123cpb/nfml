# nfml

Code accompanying our work on the computational discovery of **ferroelectric
nematic (N<sub>F</sub>)** molecules. The pipeline generates a database of
candidate molecules with a variational autoencoder (VAE) and uses graph
neural-network **classifier** and **predictor** models — in conjunction — to
identify likely N<sub>F</sub> molecules and predict their N<sub>F</sub>
transition temperature.

## Models

Pretrained classifier, predictor and VAE weights are hosted on Hugging Face:
https://huggingface.co/123cpb/nfml_models/tree/main

Download them into a local `models/` directory (this directory is gitignored).

## Installation

Requires Python 3.10+.

```bash
pip install -r requirements.txt
```

`torch` and `torch_geometric` are the heaviest dependencies. If you need GPU
support, install the build of PyTorch that matches your CUDA version first
(see https://pytorch.org and the PyG install guide), then install the rest.

## Repository layout

```
nfml/                 core package
  data.py             SMILES -> graph/tensor processing, dataloaders
  models.py           VAE, classifier and predictor architectures
  engine.py           train/test loops (k-fold, stratified, repeated)
  train.py            hyperparameter grid-search experiment runners
  generate.py         sample new molecules from the VAE
  predict.py          single-model / ensemble property prediction
  attribution.py      substructure attribution analysis
  analysis.py         dataset / substructure analysis helpers
  utils.py            model save/load, plotting, I/O helpers
data/                 example datasets (see below)
generate.ipynb        notebook: generate candidate molecules
training.ipynb        notebook: train the models
predict.ipynb         notebook: run predictions
requirements.txt      pinned dependencies
```

## Data

The `data/` directory contains small example files (the full datasets used in
the paper are not redistributed here):

- `example_exp_db.xlsx` — example experimental records (publicly known molecules)
  with SMILES and phase-transition annotations.
- `example_gen_db.xlsx` — example VAE-generated (theoretical) molecules.
- `fg_frags.xlsx` — functional-group SMARTS patterns used for substructure
  analysis and attribution.

## Usage

The three notebooks are the entry points and mirror the package modules:

- **`training.ipynb`** — process experimental data and train the VAE,
  classifier and predictor models.
- **`generate.ipynb`** — sample candidate molecules from a trained VAE.
- **`predict.ipynb`** — classify molecules and predict transition temperatures
  with single models or ensembles.

The notebooks and `__main__` blocks expect a populated `models/` directory
(see [Models](#models)) and write outputs under `data/`, `runs/`, `models/` and
`predictions/`.

## License

Released under the [MIT License](LICENSE).

## Citation

If you use this code, please cite our paper:
