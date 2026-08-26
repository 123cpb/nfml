#!/usr/bin/env python
"""Train a VAE on the NF database, or sample molecules from a trained one.

Training and sampling are two subcommands of one entry point because they
need exactly the same featurisation. Splitting them across separate scripts
lets the two drift apart, which produces silent shape mismatches rather than
errors.

Usage
-----
    python scripts/generate_nf.py train --config configs/vae_nf.yaml
    python scripts/generate_nf.py sample --config configs/vae_nf.yaml \
        --bundle runs/<vae_run>/VAE_generation
"""

import argparse
import logging
import random
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

logger = logging.getLogger("generate_nf")

DEFAULTS: Dict[str, Any] = {
    "data_path": "data/nf_db.xlsx",
    "transition": "NF",
    "deduplicate": False,
    "max_length": 120,
    "seed": 42,
    "test_ratio": 0.1,
    "cv_split_strategy": "kfold",
    "n_trials": 50,
    "n_splits": 5,
    "epochs_search": 2000,
    "epochs_final": 2000,
    "early_stopping_patience": 50,
    # Sampling
    "n_samples": 1000,
    "n_loops": 1000,
    "flush_every": 50,
    "output_name": "vae_generated_nf",
    "output_dir": None,
}


def load_config(path: Path) -> Dict[str, Any]:
    """Load a YAML config, apply defaults, and reject unknown keys."""
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    unknown = set(raw) - set(DEFAULTS)
    if unknown:
        raise ValueError(
            f"{path}: unknown config key(s): {sorted(unknown)}. "
            f"Valid keys: {sorted(DEFAULTS)}"
        )
    return {**DEFAULTS, **raw}


def set_seeds(seed: int) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def featurise(cfg: Dict[str, Any]):
    """Load the dataset and featurise it for the VAE.

    Returns everything both subcommands need: the dataframe, the four
    encoder/decoder maps, the tensor list, and the shape constants. Sampling
    uses only the decoders and the dims, but the featurisation is the only
    place they can be derived from — they are not recorded in the bundle.
    """
    from nfml.data import coders, detect_duplicates, process_exp_data, summarise_dataset
    from nfml.data.vae_featurisation import vae_featurise

    data_path = Path(cfg["data_path"])
    logger.info("Loading data from %s (transition=%s)", data_path, cfg["transition"])
    df = process_exp_data(
        data_path, transition=cfg["transition"], deduplicate=cfg["deduplicate"]
    )
    logger.info("Loaded %d molecules", len(df))

    for key, value in summarise_dataset(df, smiles_col="SMILES").items():
        logger.info("  %s: %s", key, value)
    dupes = detect_duplicates(df)
    logger.info(
        "Duplicates — canonical SMILES: %d, InChI key: %d",
        dupes["n_canonical_duplicates"], dupes["n_inchi_duplicates"],
    )

    molecules = [mol for mol in df["RDKIT_MOL"].tolist() if mol is not None]
    atom_encoder, atom_decoder, bond_encoder, bond_decoder = coders(molecules)
    logger.info(
        "Encoders built: %d atom types, %d bond types",
        len(atom_encoder), len(bond_encoder),
    )

    logger.info("Featurising (max_length=%d)", cfg["max_length"])
    data_list, row_dim, col_dim, out_dim, atom_labels = vae_featurise(
        df, bond_encoder, max_length=cfg["max_length"],
    )
    logger.info(
        "Created %d tensors (row_dim=%d, col_dim=%d, out_dim=%d)",
        len(data_list), row_dim, col_dim, out_dim,
    )
    return {
        "df": df,
        "atom_decoder": atom_decoder,
        "bond_decoder": bond_decoder,
        "data_list": data_list,
        "row_dim": row_dim,
        "col_dim": col_dim,
        "out_dim": out_dim,
        "atom_labels": atom_labels,
    }


def cmd_train(cfg: Dict[str, Any], args: argparse.Namespace) -> None:
    """Train a VAE with Optuna search and k-fold CV."""
    from nfml.models.vae import VAE
    from nfml.train.workflow import run_full_vae_workflow

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    f = featurise(cfg)
    result = run_full_vae_workflow(
        model_class=VAE,
        data_list=f["data_list"],
        x_dim=f["out_dim"],
        out_dim=f["out_dim"],
        test_ratio=cfg["test_ratio"],
        seed=cfg["seed"],
        n_trials=cfg["n_trials"],
        n_splits=cfg["n_splits"],
        epochs_search=cfg["epochs_search"],
        epochs_final=cfg["epochs_final"],
        cv_split_strategy=cfg["cv_split_strategy"],
        device=device,
        database_source=cfg["data_path"],
        transition=cfg["transition"],
        early_stopping_patience=cfg["early_stopping_patience"],
        output_dir=cfg["output_dir"],
    )

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"\nBest hyperparameters (trial #{result.study.best_trial.number}):")
    for key, value in result.study.best_trial.params.items():
        print(f"  {key}: {value}")
    print("\nHoldout test results:")
    for metric, value in sorted(result.test_metrics.items()):
        print(f"  {metric:.<35} {value:.4f}")
    print(f"\nArtifacts saved to: {result.save_dir}")


def cmd_sample(cfg: Dict[str, Any], args: argparse.Namespace) -> None:
    """Sample molecules from a trained VAE bundle."""
    from nfml.generate import generate_molecules
    from nfml.utils.io import load_model_bundle, remove_dummy_atoms

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    f = featurise(cfg)

    # Load through the bundle API so weights and config cannot drift apart. A
    # raw torch.load paired with a separately-read config allows exactly that.
    logger.info("Loading VAE bundle from %s", args.bundle)
    bundle = load_model_bundle(str(args.bundle), device=str(device))
    vae, config = bundle["model"], bundle["config"]
    if vae is None or config is None:
        raise ValueError(f"{args.bundle} is not a loadable VAE bundle")
    logger.info(
        "VAEConfig: x_dim=%d, h_dim1=%d, h_dim2=%d, z_dim=%d",
        config.x_dim, config.h_dim1, config.h_dim2, config.z_dim,
    )

    # col_dim from featurisation can differ from training time if the dataset
    # gained atom or bond types. The decoder output shape is fixed by the
    # trained x_dim, so derive col_dim from that.
    col_dim = f["col_dim"]
    trained_col_dim = config.x_dim // f["row_dim"]
    if trained_col_dim != col_dim:
        logger.warning(
            "col_dim mismatch: featurisation=%d, VAE x_dim implies=%d; "
            "using the VAE-derived value",
            col_dim, trained_col_dim,
        )
        col_dim = trained_col_dim

    logger.info(
        "Generating: %d samples x %d loops (checkpointing every %d)",
        cfg["n_samples"], cfg["n_loops"], cfg["flush_every"],
    )
    data_dir = Path(cfg["output_dir"]) if cfg["output_dir"] else Path("data")
    output_path = data_dir / (cfg["output_name"] + ".xlsx")

    generated_df = generate_molecules(
        model=vae,
        source_df=f["df"],
        max_length=cfg["max_length"],
        file_name=cfg["output_name"],
        loops=cfg["n_loops"],
        z_dim=config.z_dim,
        samples=cfg["n_samples"],
        device=device,
        atom_labels=f["atom_labels"],
        row_dim=f["row_dim"],
        col_dim=col_dim,
        atom_decoder=f["atom_decoder"],
        bond_decoder=f["bond_decoder"],
        data_dir=data_dir,
        flush_every=cfg["flush_every"],
    )

    # generate_molecules checkpoints the raw frame as it goes, so the file on
    # disk still holds the dummy-atom molecules. Overwrite it with the filtered
    # set — this file is what feeds scripts/predict_nf.py, and a '*' atom there
    # produces either an unparseable SMILES or a meaningless fingerprint.
    n_before = len(generated_df)
    generated_df = remove_dummy_atoms(generated_df)
    if n_before > len(generated_df):
        logger.info(
            "Removed %d molecules with dummy atoms", n_before - len(generated_df)
        )
    generated_df.to_excel(output_path, index=False)
    logger.info("Wrote %d filtered molecules to %s", len(generated_df), output_path)

    print("\n" + "=" * 60)
    print("GENERATION COMPLETE")
    print("=" * 60)
    print(f"\nTotal unique molecules generated: {len(generated_df)}")
    print(f"Written to: {output_path}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", type=Path, required=True, help="YAML config")
    common.add_argument("--data-path", help="Override the dataset path")
    common.add_argument("--output-dir", help="Override the output directory")
    common.add_argument("--seed", type=int, help="Override the random seed")

    t = sub.add_parser("train", parents=[common], help="Train a VAE")
    t.add_argument("--n-trials", type=int, help="Override Optuna trial count")
    t.add_argument("--epochs-search", type=int, help="Override search epochs")
    t.add_argument("--epochs-final", type=int, help="Override final epochs")
    t.add_argument("--n-splits", type=int, help="Override CV folds")

    s = sub.add_parser("sample", parents=[common], help="Sample from a VAE bundle")
    s.add_argument("--bundle", type=Path, required=True, help="Trained VAE bundle dir")
    s.add_argument("--n-samples", type=int, help="Override samples per loop")
    s.add_argument("--n-loops", type=int, help="Override number of loops")
    s.add_argument("--flush-every", type=int, help="Override checkpoint interval")
    s.add_argument("--output-name", help="Override output filename stem")
    return p


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s"
    )

    cfg = load_config(args.config)
    for key in (
        "data_path", "output_dir", "seed", "n_trials", "epochs_search",
        "epochs_final", "n_splits", "n_samples", "n_loops", "flush_every",
        "output_name",
    ):
        value = getattr(args, key, None)
        if value is not None:
            cfg[key] = value

    set_seeds(cfg["seed"])
    logger.info("Config: %s | command: %s", args.config, args.command)

    if args.command == "train":
        cmd_train(cfg, args)
    else:
        cmd_sample(cfg, args)


if __name__ == "__main__":
    main()
