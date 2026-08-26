#!/usr/bin/env python
"""Train an NF (ferroelectric nematic) property model from a config file.

Replaces the 34 near-identical training scripts in lcdl's ``scripts/NFDB/``,
which differed from one another only in a handful of constants. Those
constants now live in ``configs/*.yaml``.

Handles both model families:

* **GNN** — Optuna search with k-fold CV, final training, holdout evaluation,
  and an ensemble of ``n_ensemble`` members (``run_full_workflow``).
* **XGBoost** — per-fingerprint Optuna screening, top-N selection, and a
  fingerprint-diverse ensemble (``run_xgboost_ensemble_workflow``).

Usage
-----
    python scripts/train_nf.py --config configs/gat_classification_random.yaml

    # quick smoke run with the search budget cut down
    python scripts/train_nf.py --config configs/gat_classification_random.yaml \
        --n-trials 1 --epochs-search 2 --epochs-final 2 --n-ensemble 2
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

logger = logging.getLogger("train_nf")

# Values shared by every published NF run. A config only states what differs.
DEFAULTS: Dict[str, Any] = {
    "data_path": "data/nf_db.xlsx",
    "transition": "NF",
    "deduplicate": False,
    "seed": 42,
    "test_ratio": 0.1,
    "n_splits": 5,
    "n_repeats": 3,
    "epochs_search": 500,
    "epochs_final": 500,
    "early_stopping_patience": 35,
    "n_ensemble": 30,
    "class_weight": None,
    "dropna_target": False,
    # Matches nfml.train.workflow.run_full_workflow's own default. Every
    # published NF run used False; the six lcdl scripts named "_no_stratify"
    # passed it explicitly, which was a no-op.
    "stratify_split": False,
    "output_dir": None,
    "loss": None,
    "early_stopping_metric": None,
    # XGBoost only
    "fp_size": 2048,
    "top_n": 5,
    "early_stopping_rounds": 50,
    "use_3d": False,
    "candidate_fp_types": None,
}

REQUIRED = {
    "model", "task_type", "target_col",
    "split_strategy", "cv_split_strategy", "n_trials",
}

LOSSES = {"BCELoss": torch.nn.BCELoss, "MSELoss": torch.nn.MSELoss}


def load_config(path: Path) -> Dict[str, Any]:
    """Load a YAML config, apply defaults, and reject unknown or missing keys.

    A silently-ignored typo in a config costs a whole training run, so unknown
    keys are an error rather than a warning.
    """
    with open(path) as f:
        raw = yaml.safe_load(f) or {}

    known = set(DEFAULTS) | REQUIRED
    unknown = set(raw) - known
    if unknown:
        raise ValueError(
            f"{path}: unknown config key(s): {sorted(unknown)}. "
            f"Valid keys: {sorted(known)}"
        )
    missing = REQUIRED - set(raw)
    if missing:
        raise ValueError(f"{path}: missing required key(s): {sorted(missing)}")

    cfg = {**DEFAULTS, **raw}
    if cfg["task_type"] not in ("classification", "regression"):
        raise ValueError(f"{path}: task_type must be classification or regression")
    return cfg


def apply_overrides(cfg: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    """Apply CLI overrides over the config, for smoke runs and tests."""
    for key in (
        "n_trials", "epochs_search", "epochs_final", "n_ensemble",
        "n_splits", "n_repeats", "top_n", "output_dir", "data_path", "seed",
    ):
        value = getattr(args, key, None)
        if value is not None:
            cfg[key] = value
    if args.candidate_fp_types:
        cfg["candidate_fp_types"] = [
            s.strip() for s in args.candidate_fp_types.split(",") if s.strip()
        ]
    # 3D fingerprints need a conformer for every molecule, which dominates
    # runtime; --no-3d makes smoke runs and tests feasible.
    if args.use_3d is not None:
        cfg["use_3d"] = args.use_3d
    return cfg


def set_seeds(seed: int) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def load_dataset(cfg: Dict[str, Any]):
    """Load, report on, and optionally filter the NF dataset."""
    from nfml.data import detect_duplicates, process_exp_data, summarise_dataset

    data_path = Path(cfg["data_path"])
    logger.info("Loading data from %s (transition=%s)", data_path, cfg["transition"])
    df = process_exp_data(
        data_path, transition=cfg["transition"], deduplicate=cfg["deduplicate"]
    )
    logger.info("Loaded %d molecules", len(df))

    # Regression targets are sparse: only molecules that actually show the
    # transition carry a temperature.
    if cfg["dropna_target"]:
        n_before = len(df)
        df = df.dropna(subset=[cfg["target_col"]]).reset_index(drop=True)
        logger.info(
            "Filtered to molecules with %s: %d -> %d (dropped %d)",
            cfg["target_col"], n_before, len(df), n_before - len(df),
        )

    stats = summarise_dataset(
        df, smiles_col="SMILES",
        target_col=cfg["target_col"], task_type=cfg["task_type"],
    )
    for key, value in stats.items():
        logger.info("  %s: %s", key, value)

    dupes = detect_duplicates(df)
    logger.info(
        "Duplicates — canonical SMILES: %d, InChI key: %d",
        dupes["n_canonical_duplicates"], dupes["n_inchi_duplicates"],
    )
    return df


def run_gnn(cfg: Dict[str, Any], df, device) -> None:
    """Train a GNN ensemble via the full Optuna + k-fold workflow."""
    from nfml.data import create_graph_dataset
    from nfml.train.workflow import run_full_workflow
    from nfml.utils.io import resolve_model_class

    model_class = resolve_model_class(cfg["model"])
    data_list = create_graph_dataset(
        df, prop_col=cfg["target_col"], task_type=cfg["task_type"]
    )
    x_dim = data_list[0].x.shape[1]
    logger.info(
        "Created %d graphs (x_dim=%d, edge_dim=%d)",
        len(data_list), x_dim, data_list[0].edge_attr.shape[1],
    )

    loss_name = cfg["loss"]
    if loss_name not in LOSSES:
        raise ValueError(f"loss must be one of {sorted(LOSSES)}, got {loss_name!r}")
    if not cfg["early_stopping_metric"]:
        raise ValueError("GNN configs must set early_stopping_metric")

    smiles_list = df["SMILES"].tolist()
    result = run_full_workflow(
        model_class=model_class,
        data_list=data_list,
        task_type=cfg["task_type"],
        loss_fn=LOSSES[loss_name](),
        x_dim=x_dim,
        test_ratio=cfg["test_ratio"],
        split_strategy=cfg["split_strategy"],
        smiles_list=smiles_list if cfg["split_strategy"] == "scaffold" else None,
        seed=cfg["seed"],
        n_trials=cfg["n_trials"],
        n_splits=cfg["n_splits"],
        n_repeats=cfg["n_repeats"],
        epochs_search=cfg["epochs_search"],
        epochs_final=cfg["epochs_final"],
        cv_split_strategy=cfg["cv_split_strategy"],
        device=device,
        database_source=cfg["data_path"],
        transition=cfg["transition"],
        early_stopping_patience=cfg["early_stopping_patience"],
        early_stopping_metric=cfg["early_stopping_metric"],
        n_ensemble=cfg["n_ensemble"],
        stratify_split=cfg["stratify_split"],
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


def run_xgboost(cfg: Dict[str, Any], df) -> None:
    """Train a per-fingerprint tuned XGBoost ensemble."""
    from datetime import datetime

    from nfml.data.fingerprints import validate_smiles
    from nfml.train.workflow import _resolve_cv_strategy
    from nfml.train.xgboost import run_xgboost_ensemble_workflow

    if not cfg["candidate_fp_types"]:
        raise ValueError("XGBoost configs must list candidate_fp_types")

    # Drop unparseable SMILES up front so splitting stays aligned with targets,
    # matching the GNN pipeline.
    valid = np.asarray(validate_smiles(df["SMILES"].tolist()), dtype=bool)
    if not valid.all():
        logger.warning(
            "Dropping %d unparseable SMILES at load time; splitting on %d.",
            int((~valid).sum()), int(valid.sum()),
        )
        df = df.loc[valid].reset_index(drop=True)

    smiles_list = df["SMILES"].tolist()
    targets = df[cfg["target_col"]].values.astype(np.float32)

    run_dir = cfg["output_dir"]
    if run_dir is None:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        run_dir = (
            Path("runs")
            / f"{Path(cfg['data_path']).stem}_{cfg['transition']}_XGBoost_ensemble"
              f"_{cfg['task_type']}_{cfg['split_strategy']}_{timestamp}"
        )

    result = run_xgboost_ensemble_workflow(
        smiles_list=smiles_list,
        targets=targets,
        task_type=cfg["task_type"],
        candidate_fp_types=cfg["candidate_fp_types"],
        run_dir=run_dir,
        fp_size=cfg["fp_size"],
        top_n=cfg["top_n"],
        test_ratio=cfg["test_ratio"],
        split_strategy=cfg["split_strategy"],
        cv_split_strategy=_resolve_cv_strategy(
            cfg["cv_split_strategy"], cfg["n_repeats"]
        ),
        n_splits=cfg["n_splits"],
        n_repeats=cfg["n_repeats"],
        n_trials=cfg["n_trials"],
        early_stopping_rounds=cfg["early_stopping_rounds"],
        class_weight=cfg["class_weight"],
        seed=cfg["seed"],
        use_3d=cfg["use_3d"],
        database_source=cfg["data_path"],
        transition=cfg["transition"],
        prop_col=cfg["target_col"],
    )

    print("\n" + "=" * 72)
    print("PER-FP TUNED FINGERPRINT ENSEMBLE TRAINING COMPLETE")
    print("=" * 72)
    print(f"\nScreening: {len(cfg['candidate_fp_types'])} candidates "
          f"→ top {cfg['top_n']}")
    for m in result["ensemble_members"]:
        print(f"  {m['screening_rank']}. {m['fp_type']} "
              f"(CV metric={m['screening_metric']:.4f})")
    print("\nIndividual member test results:")
    for fp_type, metrics in result["per_member_metrics"].items():
        rendered = "  ".join(f"{k}={v:.4f}" for k, v in sorted(metrics.items()))
        print(f"  {fp_type:.<25} {rendered}")
    for name, metrics in result["ensemble_metrics"].items():
        if not isinstance(metrics, dict):
            print(f"\nEnsemble {name}: {metrics:.4f}")
            continue
        print(f"\nEnsemble test results ({name}):")
        for metric, value in sorted(metrics.items()):
            print(f"  {metric:.<35} {value:.4f}")
    print(f"\nArtifacts saved to: {result['run_dir']}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Train an NF property model from a config file.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", type=Path, required=True, help="Path to a YAML config")
    p.add_argument("--data-path", help="Override the dataset path")
    p.add_argument("--output-dir", help="Override the run output directory")
    p.add_argument("--seed", type=int, help="Override the random seed")
    p.add_argument("--n-trials", type=int, help="Override Optuna trial count")
    p.add_argument("--epochs-search", type=int, help="Override search epochs (GNN)")
    p.add_argument("--epochs-final", type=int, help="Override final epochs (GNN)")
    p.add_argument("--n-ensemble", type=int, help="Override ensemble size (GNN)")
    p.add_argument("--n-splits", type=int, help="Override CV folds")
    p.add_argument("--n-repeats", type=int, help="Override CV repeats")
    p.add_argument("--top-n", type=int, help="Override ensemble size (XGBoost)")
    p.add_argument(
        "--candidate-fp-types",
        help="Comma-separated fingerprint types to screen (XGBoost)",
    )
    p.add_argument(
        "--use-3d", dest="use_3d", action="store_true", default=None,
        help="Force 3D conformer generation on (XGBoost)",
    )
    p.add_argument(
        "--no-3d", dest="use_3d", action="store_false",
        help="Skip 3D conformer generation — much faster, for smoke runs",
    )
    return p


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s"
    )

    cfg = apply_overrides(load_config(args.config), args)

    set_seeds(cfg["seed"])
    logger.info("Config: %s", args.config)
    logger.info("Model: %s | task: %s | split: %s",
                cfg["model"], cfg["task_type"], cfg["split_strategy"])
    logger.info("Random seed: %d", cfg["seed"])

    df = load_dataset(cfg)

    if cfg["model"].upper() == "XGBOOST":
        run_xgboost(cfg, df)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("Device: %s", device)
        run_gnn(cfg, df, device)


if __name__ == "__main__":
    main()
