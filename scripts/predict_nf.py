#!/usr/bin/env python
"""Predict NF properties for a set of molecules using trained model bundles.

Two modes:

* **ensemble** — run one trained run directory over a SMILES source and write
  per-molecule predictions, with ensemble uncertainty and optional
  applicability-domain flagging.
* **pipeline** — the classify-then-predict pattern: filter molecules with an
  NF-phase classifier, then predict transition temperature for the positives.

Both take a *run directory* rather than individual bundles; ensemble members
are discovered from the artifacts the training workflows write.

Usage
-----
    python scripts/predict_nf.py ensemble \
        --run-dir runs/nf_db_NF_GAT_classification_random_... \
        --input data/candidates.xlsx --output predictions/gat_class.csv

    python scripts/predict_nf.py pipeline \
        --classifier-run runs/<classification_run> \
        --regressor-run runs/<regression_run> \
        --input data/candidates.xlsx --output predictions/nf_pipeline.csv
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import List

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

logger = logging.getLogger("predict_nf")


def read_smiles(path: Path, column: str) -> List[str]:
    """Read a SMILES column from a .xlsx or .csv file."""
    if path.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported input type {path.suffix!r}; use .xlsx or .csv")
    if column not in df.columns:
        raise ValueError(
            f"{path} has no column {column!r}. Columns: {list(df.columns)}"
        )
    smiles = df[column].dropna().astype(str).tolist()
    logger.info("Read %d SMILES from %s", len(smiles), path)
    return smiles


def discover_bundles(run_dir: Path) -> List[str]:
    """Find every model bundle in a training run directory."""
    from nfml.predict.pipeline import _discover_ensemble_bundle_dirs

    bundles = _discover_ensemble_bundle_dirs(Path(run_dir))
    if not bundles:
        raise ValueError(f"No model bundles found under {run_dir}")
    logger.info("Discovered %d bundle(s) in %s", len(bundles), run_dir)
    return bundles


def write_output(df: pd.DataFrame, path: Path) -> None:
    """Write predictions to .csv or .xlsx, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".csv":
        df.to_csv(path, index=False)
    else:
        df.to_excel(path, index=False)
    logger.info("Wrote %d rows to %s", len(df), path)


def cmd_ensemble(args: argparse.Namespace) -> None:
    """Predict with every member of one trained run."""
    import numpy as np
    import torch

    from nfml.predict.inference import predict_ensemble
    from nfml.predict.uncertainty import ensemble_uncertainty, flag_ood_molecules
    from nfml.utils.io import load_model_bundle

    smiles = read_smiles(Path(args.input), args.smiles_column)
    bundle_dirs = discover_bundles(Path(args.run_dir))
    device = torch.device(args.device)

    bundles = [load_model_bundle(d, device=args.device) for d in bundle_dirs]
    task_type = getattr(bundles[0]["config"], "task_type", "classification")
    logger.info("Task type: %s", task_type)

    models = [{"model": b["model"], "scaler": b["scaler"]} for b in bundles]
    aggregation = "voting" if task_type == "classification" else "mean"

    agg, all_preds = predict_ensemble(
        models=models,
        smiles_list=smiles,
        device=device,
        task_type=task_type,
        aggregation=aggregation,
        return_all=True,
    )

    out = pd.DataFrame({"SMILES": smiles})
    if task_type == "classification":
        n = len(models)
        probs = np.nanmean(all_preds, axis=0).flatten()
        out["votes"] = agg.flatten()
        out["mean_probability"] = probs
        out["prediction"] = (agg.flatten() >= np.ceil(n / 2)).astype(int)
    else:
        out["prediction"] = agg.flatten()
        out["uncertainty"] = ensemble_uncertainty(all_preds).flatten()

    # Applicability domain, when the bundles recorded their training set.
    training_smiles = bundles[0].get("training_smiles")
    if args.applicability_domain and training_smiles:
        is_ood, similarity = flag_ood_molecules(
            smiles, training_smiles, threshold=args.ad_threshold
        )
        out["ood"] = is_ood
        out["nn_similarity"] = similarity
        logger.info("Flagged %d molecules as out of domain", int(out["ood"].sum()))
    elif args.applicability_domain:
        logger.warning(
            "--applicability-domain requested but the bundles carry no "
            "training_smiles.json; skipping."
        )

    write_output(out, Path(args.output))
    print(f"\nPredicted {len(out)} molecules with {len(models)} ensemble members.")


def cmd_pipeline(args: argparse.Namespace) -> None:
    """Filter by the NF classifier, then predict transition temperature."""
    from nfml.predict.pipeline import classify_then_predict

    smiles = read_smiles(Path(args.input), args.smiles_column)
    classifier_bundles = discover_bundles(Path(args.classifier_run))
    regressor_bundles = discover_bundles(Path(args.regressor_run))

    pipeline = classify_then_predict(
        classifier_bundles=classifier_bundles,
        regressor_bundles=regressor_bundles,
        phase_name=args.phase,
        temperature_property_name=args.temperature_property,
        return_uncertainty=True,
        device=args.device,
        applicability_domain=args.applicability_domain,
        ad_threshold=args.ad_threshold,
    )

    df = pipeline.run(smiles, smiles_column=args.smiles_column)
    write_output(df, Path(args.output))

    # run() returns a row per input molecule; those that failed the classifier
    # carry a null temperature rather than being dropped.
    n_passed = (
        int(df[args.temperature_property].notna().sum())
        if args.temperature_property in df.columns
        else 0
    )
    print(f"\nScreened {len(smiles)} molecules; {n_passed} passed the "
          f"{args.phase} classifier and were assigned a temperature.")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--input", required=True, help="SMILES source (.xlsx/.csv)")
    common.add_argument("--output", required=True, help="Output path (.csv/.xlsx)")
    common.add_argument("--smiles-column", default="SMILES", help="SMILES column name")
    common.add_argument("--device", default="cpu", help="Torch device")
    common.add_argument(
        "--applicability-domain", action="store_true",
        help="Flag molecules outside the training set's Tanimoto domain",
    )
    common.add_argument("--ad-threshold", type=float, default=0.3,
                        help="Tanimoto similarity threshold for the domain check")

    e = sub.add_parser("ensemble", parents=[common],
                       help="Predict with one trained run's ensemble")
    e.add_argument("--run-dir", required=True, help="Training run directory")

    pl = sub.add_parser("pipeline", parents=[common],
                        help="Classify, then predict temperature for positives")
    pl.add_argument("--classifier-run", required=True,
                    help="Classification run directory")
    pl.add_argument("--regressor-run", required=True,
                    help="Regression run directory")
    pl.add_argument("--phase", default="NF", help="Phase name for output columns")
    pl.add_argument("--temperature-property", default="TRANS_TEMP",
                    help="Name for the predicted temperature column")
    return p


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s"
    )
    if args.command == "ensemble":
        cmd_ensemble(args)
    else:
        cmd_pipeline(args)


if __name__ == "__main__":
    main()
