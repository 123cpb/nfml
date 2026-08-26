"""
Modular prediction pipelines for molecular property prediction.

Provides configurable, multi-step prediction workflows that chain
classification and regression models. Supports any scalar molecular
property: phase classification, transition temperatures, melting points,
birefringence, dielectric anisotropy, etc.

Classes
-------
PipelineStepConfig
    Configuration for a single prediction step.
PipelineConfig
    Configuration for a complete pipeline (serialisable to JSON).
PredictionPipeline
    Executes a configured pipeline on molecular data.
PhaseSequencePipeline
    Runs independent classify-then-predict pipelines for multiple phases.

Functions
---------
classify_then_predict
    Factory for the common classify-then-regress pattern.
"""

import gc
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
import torch

from nfml.predict.inference import (
    combine_predictions,
    predict_molecular_properties,
)
from nfml.utils.io import load_model_bundle, resolve_model_class

logger = logging.getLogger(__name__)


@dataclass
class PipelineStepConfig:
    """Configuration for a single prediction step.

    Parameters
    ----------
    name : str
        Human-readable step name (e.g., ``"NF classification"``).
    property_name : str
        Column name for predictions (e.g., ``"NF"``, ``"MELTING_POINT_K"``).
    task_type : str
        ``"classification"`` or ``"regression"``.
    model_bundle_dirs : list of str
        Paths to model bundle directories. Multiple paths create an
        ensemble.
    model_class_name : str
        Name of the model class (e.g., ``"GATModel"``). Resolved from
        ``nfml.models`` at load time. If empty, each bundle's
        architecture is auto-detected from its saved config, enabling
        mixed-architecture ensembles.
    ensemble_aggregation : str
        Aggregation method for ensembles: ``"mean"``, ``"median"``,
        or ``"voting"``.
    return_uncertainty : bool
        Whether to compute and return ensemble uncertainty (standard
        deviation across ensemble members).
    return_confidence : bool
        Whether to compute and return classification confidence
        metrics: positive vote count, mean probability, and
        probability variance across ensemble members. Only applies
        to classification tasks with ensembles.
    filter_positive : bool
        If True, downstream pipeline steps only receive molecules
        classified as positive. Molecules that fail classification
        get ``NaN`` for downstream prediction columns.
    positive_value : float
        Value considered as a positive prediction for filtering.
    unit_conversion : dict, optional
        Unit conversion applied to regression outputs. Keys:
        ``"factor"`` (float), ``"offset"`` (float),
        ``"new_name"`` (str for the converted column name).
    device : str
        Device string (``"cpu"`` or ``"cuda"``).
    applicability_domain : bool
        If True, compute Tanimoto nearest-neighbour similarity to the
        training set and flag out-of-domain molecules.
    ad_threshold : float
        Tanimoto NN similarity threshold below which molecules are
        flagged as out-of-domain.
    ad_filter_ood : bool
        If True, out-of-domain molecules are removed from the active
        DataFrame before downstream pipeline steps.
    ad_training_smiles_path : str
        Optional path to a JSON file containing training SMILES. When
        set, overrides training SMILES loaded from model bundles.
        Useful for existing bundles that lack ``training_smiles.json``.
    n_jobs : int
        Number of parallel jobs for fingerprint computation.
    conformer_cache_path : str
        Path to a disk-backed conformer cache file for 3D fingerprints.
        When set, generated conformers are cached to this file and
        reused on subsequent calls.  Empty string means no caching.
    run_dir : str
        Path to a completed run directory. When set, all ensemble
        members are discovered automatically from the directory
        structure (``ensemble_member_N/`` for GNN runs,
        ``XGBoost_{task}_{fp_type}/`` for XGBoost runs). Mutually
        exclusive with ``model_bundle_dirs``; raises ``ValueError``
        if both are non-empty.
    """

    name: str = ""
    property_name: str = ""
    task_type: str = "classification"
    model_bundle_dirs: List[str] = field(default_factory=list)
    run_dir: str = ""
    model_class_name: str = ""
    ensemble_aggregation: str = "mean"
    return_uncertainty: bool = False
    return_confidence: bool = False
    filter_positive: bool = False
    positive_value: float = 1.0
    unit_conversion: Optional[Dict[str, Any]] = None
    device: str = "cpu"
    applicability_domain: bool = False
    ad_threshold: float = 0.3
    ad_filter_ood: bool = False
    ad_training_smiles_path: str = ""
    n_jobs: int = 1
    conformer_cache_path: str = ""


@dataclass
class PipelineConfig:
    """Configuration for a complete prediction pipeline.

    Serialisable to JSON for saving and loading pipeline specifications
    independently of model weights.

    Parameters
    ----------
    name : str
        Pipeline name.
    steps : list of PipelineStepConfig
        Ordered list of pipeline steps.
    description : str
        Human-readable description of what this pipeline does.
    """

    name: str = ""
    steps: List[PipelineStepConfig] = field(default_factory=list)
    description: str = ""

    def to_json(self, path: Union[str, Path]) -> None:
        """Save pipeline configuration to JSON.

        Parameters
        ----------
        path : str or Path
            Output file path.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "PipelineConfig":
        """Load pipeline configuration from JSON.

        Parameters
        ----------
        path : str or Path
            Path to the JSON configuration file.

        Returns
        -------
        PipelineConfig
            Loaded pipeline configuration.
        """
        with open(path) as f:
            data = json.load(f)
        steps = [PipelineStepConfig(**s) for s in data.pop("steps", [])]
        return cls(steps=steps, **data)


class PredictionPipeline:
    """Modular prediction pipeline that chains classification and regression steps.

    Each step runs ``predict_molecular_properties`` from the inference
    module. Classification steps can optionally filter the active
    DataFrame so that downstream regression steps only predict on
    molecules classified as positive.

    Parameters
    ----------
    config : PipelineConfig
        Pipeline configuration describing the steps.

    Examples
    --------
    >>> config = PipelineConfig(
    ...     name="NF screening",
    ...     steps=[classifier_step, regressor_step],
    ... )
    >>> pipeline = PredictionPipeline(config)
    >>> results = pipeline.run(df)
    >>> results = pipeline.run("CCO")  # single molecule
    """

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self._loaded_steps: List[Dict[str, Any]] = []
        self._load_models()

    def _load_models(self) -> None:
        """Load all model bundles for every step."""
        self._loaded_steps = []

        for step_config in self.config.steps:
            # Resolve bundle dirs: expand run_dir if supplied
            if step_config.run_dir and step_config.model_bundle_dirs:
                raise ValueError(
                    f"Step '{step_config.name}': set either 'run_dir' or "
                    f"'model_bundle_dirs', not both."
                )
            if step_config.run_dir:
                bundle_dirs = _discover_ensemble_bundle_dirs(
                    Path(step_config.run_dir)
                )
            else:
                bundle_dirs = step_config.model_bundle_dirs

            # When model_class_name is set, all bundles use that class.
            # When empty, each bundle auto-resolves from its config
            # (enabling mixed-architecture ensembles).
            model_class = (
                resolve_model_class(step_config.model_class_name)
                if step_config.model_class_name
                else None
            )
            device = step_config.device

            models = []
            scaler = None
            model_config = None
            all_training_smiles: set = set()

            for bundle_dir in bundle_dirs:
                bundle = load_model_bundle(
                    bundle_dir=bundle_dir,
                    model_class=model_class,
                    device=device,
                )
                if bundle["model"] is None:
                    raise RuntimeError(
                        f"Failed to load model from bundle '{bundle_dir}'. "
                        f"Check that the directory exists and contains "
                        f"config.json and weights.pth (or model.joblib "
                        f"for XGBoost)."
                    )
                models.append(bundle["model"])
                if model_config is None and bundle.get("config") is not None:
                    model_config = bundle["config"]
                if scaler is None and bundle.get("scaler") is not None:
                    scaler = bundle["scaler"]
                if bundle.get("training_smiles") is not None:
                    all_training_smiles.update(bundle["training_smiles"])

            training_smiles = list(all_training_smiles) if all_training_smiles else None

            # Override training SMILES from explicit path if provided
            if step_config.ad_training_smiles_path:
                with open(Path(step_config.ad_training_smiles_path)) as f:
                    training_smiles = json.load(f)

            if step_config.applicability_domain and training_smiles is None:
                logger.warning(
                    "AD assessment enabled for step '%s' but no training "
                    "SMILES found in bundles or ad_training_smiles_path. "
                    "AD columns will contain NaN.",
                    step_config.name,
                )

            logger.info(
                "Loaded %d model(s) for step '%s' (%s)",
                len(models),
                step_config.name,
                step_config.property_name,
            )

            self._loaded_steps.append({
                "config": step_config,
                "model_config": model_config,
                "models": models if len(models) > 1 else models[0],
                "scaler": scaler,
                "device": torch.device(device),
                "training_smiles": training_smiles,
            })

    def run(
        self,
        input_data: Union[pd.DataFrame, str, List[str]],
        smiles_column: str = "SMILES",
        save_path: Optional[Union[str, Path]] = None,
    ) -> pd.DataFrame:
        """Execute the pipeline on input data.

        Parameters
        ----------
        input_data : pd.DataFrame or str or list of str
            Input molecules. A DataFrame with a SMILES column, a single
            SMILES string, or a list of SMILES strings.
        smiles_column : str
            Name of the SMILES column in the input DataFrame.
        save_path : str or Path, optional
            If provided, save the final result to this path. Format
            inferred from extension (``.xlsx``, ``.csv``, or pickle).

        Returns
        -------
        pd.DataFrame
            DataFrame with all prediction columns accumulated across
            steps. Molecules that fail a classification filter get
            ``NaN`` for downstream regression columns.
        """
        df = _normalise_input(input_data, smiles_column)
        df = df.reset_index(drop=True)
        active_df = df.copy()
        result_df = df[[smiles_column]].copy()

        # Cache pre-computed reference (training) Morgan fingerprints so
        # that multiple pipeline steps sharing the same training set do
        # not redundantly recompute them.
        ref_fps_cache: Dict[int, list] = {}

        for loaded_step in self._loaded_steps:
            step_cfg = loaded_step["config"]
            model_cfg = loaded_step.get("model_config")
            fp_type = getattr(model_cfg, "fp_type", "ecfp")
            fp_size = getattr(model_cfg, "fp_size", 2048)

            pred_df = predict_molecular_properties(
                models=loaded_step["models"],
                df=active_df,
                property_name=step_cfg.property_name,
                task_type=step_cfg.task_type,
                device=loaded_step["device"],
                scaler=loaded_step["scaler"],
                ensemble_aggregation=step_cfg.ensemble_aggregation,
                positive_value=step_cfg.positive_value,
                return_uncertainty=step_cfg.return_uncertainty,
                return_confidence=step_cfg.return_confidence,
                fp_type=fp_type,
                fp_size=fp_size,
                n_jobs=step_cfg.n_jobs,
                conformer_cache_path=(
                    Path(step_cfg.conformer_cache_path)
                    if step_cfg.conformer_cache_path else None
                ),
                smiles_column=smiles_column,
            )

            # --- Applicability domain assessment ---
            if step_cfg.applicability_domain:
                training_smiles = loaded_step.get("training_smiles")
                if training_smiles is not None:
                    from nfml.predict.uncertainty import flag_ood_molecules
                    from nfml.data.fingerprints import compute_morgan_fingerprints

                    # Reuse cached reference fingerprints when possible.
                    cache_key = id(training_smiles)
                    if cache_key not in ref_fps_cache:
                        ref_fps_cache[cache_key], _ = compute_morgan_fingerprints(
                            training_smiles, radius=2, n_bits=2048, as_array=False,
                        )

                    query_smiles = active_df[smiles_column].tolist()
                    is_ood, nn_sims = flag_ood_molecules(
                        query_smiles,
                        training_smiles,
                        threshold=step_cfg.ad_threshold,
                        ref_fps=ref_fps_cache[cache_key],
                    )
                    pred_df[f"{step_cfg.property_name}_nn_sim"] = nn_sims
                    pred_df[f"{step_cfg.property_name}_is_ood"] = is_ood
                else:
                    pred_df[f"{step_cfg.property_name}_nn_sim"] = np.nan
                    pred_df[f"{step_cfg.property_name}_is_ood"] = np.nan

            if step_cfg.unit_conversion is not None:
                pred_df = _apply_unit_conversion(
                    pred_df, step_cfg.property_name, step_cfg.unit_conversion,
                )

            prediction_cols = [c for c in pred_df.columns if c != smiles_column]
            pred_df.index = active_df.index
            for col in prediction_cols:
                result_df[col] = pred_df[col]

            # --- Filter by classification positive ---
            if step_cfg.filter_positive and step_cfg.task_type == "classification":
                if step_cfg.ensemble_aggregation == "voting":
                    positive_mask = (
                        pred_df[step_cfg.property_name] >= step_cfg.positive_value
                    )
                else:
                    positive_mask = (
                        np.round(pred_df[step_cfg.property_name]) == step_cfg.positive_value
                    )
                active_df = active_df.loc[pred_df.index[positive_mask]].copy()

                logger.info(
                    "Step '%s': %d/%d molecules passed filter (positive_value=%.1f)",
                    step_cfg.name,
                    len(active_df),
                    len(df),
                    step_cfg.positive_value,
                )

            # --- Filter OOD molecules ---
            if step_cfg.applicability_domain and step_cfg.ad_filter_ood:
                ood_col = f"{step_cfg.property_name}_is_ood"
                if ood_col in pred_df.columns:
                    in_domain_mask = pred_df[ood_col] == False  # noqa: E712
                    n_before = len(active_df)
                    active_df = active_df.loc[
                        pred_df.index[in_domain_mask]
                    ].copy()
                    logger.info(
                        "Step '%s': AD filter removed %d/%d OOD molecules "
                        "(threshold=%.2f)",
                        step_cfg.name,
                        n_before - len(active_df),
                        n_before,
                        step_cfg.ad_threshold,
                    )

            # Free intermediate step data to reduce peak memory in Jupyter.
            del pred_df
            gc.collect()

        del ref_fps_cache
        gc.collect()

        if save_path is not None:
            path = Path(save_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.suffix == ".xlsx":
                result_df.to_excel(save_path, index=False)
            elif path.suffix == ".csv":
                result_df.to_csv(save_path, index=False)
            else:
                result_df.to_pickle(save_path)

        return result_df

    def predict_single(self, smiles: str) -> Dict[str, float]:
        """Predict all pipeline properties for a single molecule.

        Parameters
        ----------
        smiles : str
            SMILES string of the molecule.

        Returns
        -------
        dict
            Mapping of property names to predicted values.
        """
        result_df = self.run(smiles)
        row = result_df.iloc[0]
        return {
            col: float(row[col])
            for col in result_df.columns
            if col != "SMILES"
        }


class PhaseSequencePipeline:
    """Predict full phase profiles by running classify-then-predict for each phase.

    Each phase gets its own classifier (optionally filtering positives)
    and regressor (predicting transition temperatures). Results
    accumulate into a single DataFrame where each molecule has columns
    for every phase.

    Parameters
    ----------
    phase_configs : list of dict
        Each dict describes one phase with keys:

        - ``"phase_name"``: str (e.g., ``"N"``, ``"SmA"``, ``"SmC"``)
        - ``"classifier"``: PipelineStepConfig for the classification step
        - ``"regressor"``: PipelineStepConfig for the regression step
          (optional; omit for classification-only phases)

    Examples
    --------
    >>> phases = [
    ...     {"phase_name": "N",
    ...      "classifier": PipelineStepConfig(...),
    ...      "regressor": PipelineStepConfig(...)},
    ...     {"phase_name": "SmA",
    ...      "classifier": PipelineStepConfig(...),
    ...      "regressor": PipelineStepConfig(...)},
    ... ]
    >>> pipeline = PhaseSequencePipeline(phases)
    >>> results = pipeline.run(df)
    """

    def __init__(self, phase_configs: List[Dict[str, Any]]) -> None:
        self.phase_configs = phase_configs
        self._phase_pipelines: List[Dict[str, Any]] = []
        self._build_pipelines()

    def _build_pipelines(self) -> None:
        """Build a sub-pipeline for each phase."""
        for phase_cfg in self.phase_configs:
            phase_name = phase_cfg["phase_name"]
            steps = [phase_cfg["classifier"]]
            if "regressor" in phase_cfg:
                steps.append(phase_cfg["regressor"])

            pipeline_config = PipelineConfig(
                name=f"{phase_name}_pipeline",
                steps=steps,
                description=f"Classify-then-predict for {phase_name} phase",
            )
            self._phase_pipelines.append({
                "phase_name": phase_name,
                "pipeline": PredictionPipeline(pipeline_config),
            })

    def run(
        self,
        input_data: Union[pd.DataFrame, str, List[str]],
        smiles_column: str = "SMILES",
        save_path: Optional[Union[str, Path]] = None,
    ) -> pd.DataFrame:
        """Run all phase pipelines and combine results.

        Parameters
        ----------
        input_data : pd.DataFrame or str or list of str
            Input molecules.
        smiles_column : str
            Name of the SMILES column.
        save_path : str or Path, optional
            If provided, save the combined result to this path.

        Returns
        -------
        pd.DataFrame
            Combined DataFrame with columns from all phases.
        """
        phase_results = []

        for phase_info in self._phase_pipelines:
            logger.info("Running pipeline for phase '%s'", phase_info["phase_name"])
            result = phase_info["pipeline"].run(input_data, smiles_column)
            phase_results.append(result)

        combined = combine_predictions(phase_results, on=smiles_column, how="outer")

        if save_path is not None:
            path = Path(save_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.suffix == ".xlsx":
                combined.to_excel(save_path, index=False)
            elif path.suffix == ".csv":
                combined.to_csv(save_path, index=False)
            else:
                combined.to_pickle(save_path)

        return combined

    def predict_single(self, smiles: str) -> Dict[str, float]:
        """Predict all phase properties for a single molecule.

        Parameters
        ----------
        smiles : str
            SMILES string of the molecule.

        Returns
        -------
        dict
            Mapping of property names to predicted values.
        """
        result_df = self.run(smiles)
        row = result_df.iloc[0]
        return {
            col: float(row[col])
            for col in result_df.columns
            if col != "SMILES"
        }


def classify_then_predict(
    classifier_bundles: List[str],
    regressor_bundles: List[str],
    phase_name: str,
    model_class_name: str = "",
    classifier_filter_value: float = 1.0,
    temperature_property_name: Optional[str] = None,
    unit_conversion: Optional[Dict[str, Any]] = None,
    return_uncertainty: bool = True,
    return_confidence: bool = False,
    device: str = "cpu",
    applicability_domain: bool = False,
    ad_threshold: float = 0.3,
    ad_filter_ood: bool = False,
) -> PredictionPipeline:
    """Create a classify-then-predict pipeline for a single phase.

    This is a convenience factory for the common pattern of filtering
    molecules by a binary classifier and then predicting a scalar
    property (e.g., transition temperature) for the positives.

    Parameters
    ----------
    classifier_bundles : list of str
        Paths to classifier model bundle directories.
    regressor_bundles : list of str
        Paths to regressor model bundle directories.
    phase_name : str
        Phase name (e.g., ``"NF"``, ``"N"``, ``"SmA"``).
    model_class_name : str
        Model architecture class name. If empty (default), each bundle's
        architecture is auto-detected from its saved config.
    classifier_filter_value : float
        Classification value to filter on (``1.0`` = positive).
    temperature_property_name : str, optional
        Column name for temperature predictions. Defaults to
        ``"{phase_name}_TEMP_K"``.
    unit_conversion : dict, optional
        Unit conversion for regression output. Defaults to
        Kelvin-to-Celsius conversion.
    return_uncertainty : bool
        Whether to return ensemble uncertainty for regression.
    return_confidence : bool
        Whether to return classification confidence metrics (positive
        vote count, mean probability, probability variance) for the
        classification step.
    device : str
        Device string.
    applicability_domain : bool
        If True, compute AD assessment for both classification and
        regression steps.
    ad_threshold : float
        Tanimoto NN similarity threshold for OOD flagging.
    ad_filter_ood : bool
        If True, OOD molecules are removed before downstream steps.

    Returns
    -------
    PredictionPipeline
        Configured pipeline ready to run.
    """
    if temperature_property_name is None:
        temperature_property_name = f"{phase_name}_TEMP_K"

    if unit_conversion is None:
        unit_conversion = {
            "factor": 1.0,
            "offset": -273.15,
            "new_name": f"{phase_name}_TEMP_C",
        }

    config = PipelineConfig(
        name=f"{phase_name} classify-then-predict",
        steps=[
            PipelineStepConfig(
                name=f"{phase_name} classification",
                property_name=phase_name,
                task_type="classification",
                model_bundle_dirs=classifier_bundles,
                model_class_name=model_class_name,
                return_confidence=return_confidence,
                filter_positive=True,
                positive_value=classifier_filter_value,
                device=device,
                applicability_domain=applicability_domain,
                ad_threshold=ad_threshold,
                ad_filter_ood=ad_filter_ood,
            ),
            PipelineStepConfig(
                name=f"{phase_name} temperature prediction",
                property_name=temperature_property_name,
                task_type="regression",
                model_bundle_dirs=regressor_bundles,
                model_class_name=model_class_name,
                return_uncertainty=return_uncertainty,
                unit_conversion=unit_conversion,
                device=device,
                applicability_domain=applicability_domain,
                ad_threshold=ad_threshold,
                ad_filter_ood=ad_filter_ood,
            ),
        ],
        description=(
            f"Classify molecules for {phase_name} phase, then predict "
            f"transition temperatures for positives."
        ),
    )
    return PredictionPipeline(config)


# ---------------------------------------------------------------------------
# Ensemble member selection
# ---------------------------------------------------------------------------


def select_best_from_ensembles(
    run_dirs: List[Union[str, Path]],
    metric: str = "test_auroc",
    maximize: bool = True,
    top_n: int = 1,
    validate_task_type: bool = True,
) -> List[str]:
    """Select the best model(s) from each architecture's ensemble run directory.

    Reads ``per_model_metrics.json`` from each run directory and selects
    the member(s) with the best value for the specified metric.  For
    single-model runs (no ``per_model_metrics.json``), falls back to the
    sole model bundle in the directory.

    The returned paths are suitable for direct use as
    ``PipelineStepConfig.model_bundle_dirs``, enabling mixed-architecture
    ensembles.

    Parameters
    ----------
    run_dirs : list of str or Path
        Run directories, one per architecture ensemble.  Each should
        contain either ``per_model_metrics.json`` (for multi-model
        ensembles) or ``test_metrics.json`` (for single-model runs).
    metric : str
        Metric key to rank models by (e.g., ``"test_auroc"``,
        ``"test_f1"``, ``"test_rmse"``).
    maximize : bool
        If True, select the member(s) with the highest metric value.
        If False, select the lowest (use for loss, MAE, RMSE).
    top_n : int
        Number of models to select from each run directory.
    validate_task_type : bool
        If True, read ``config.json`` from each selected bundle and
        warn if task types are inconsistent.

    Returns
    -------
    list of str
        Paths to selected model bundle directories.

    Raises
    ------
    FileNotFoundError
        If a run directory is missing or contains neither
        ``per_model_metrics.json`` nor ``test_metrics.json``.
    KeyError
        If *metric* is not found in the per-model metrics.
    """
    selected_bundles: List[str] = []

    for run_dir in run_dirs:
        run_path = Path(run_dir)
        if not run_path.is_dir():
            raise FileNotFoundError(f"Run directory not found: {run_path}")

        per_model_path = run_path / "per_model_metrics.json"
        test_metrics_path = run_path / "test_metrics.json"
        xgb_metrics_path = run_path / "ensemble_test_metrics.json"

        if per_model_path.exists():
            # --- Ensemble run ---
            with open(per_model_path) as f:
                per_model_metrics = json.load(f)

            if not per_model_metrics:
                raise ValueError(
                    f"per_model_metrics.json is empty in {run_path}"
                )

            available_keys = list(per_model_metrics[0].keys())
            if metric not in per_model_metrics[0]:
                raise KeyError(
                    f"Metric '{metric}' not found in per_model_metrics.json. "
                    f"Available: {available_keys}"
                )

            values = [m[metric] for m in per_model_metrics]
            n_available = len(values)
            actual_n = min(top_n, n_available)

            if top_n > n_available:
                logger.warning(
                    "Run '%s': requested top_n=%d but only %d members "
                    "available",
                    run_path.name, top_n, n_available,
                )

            sorted_indices = sorted(
                range(n_available),
                key=lambda i: values[i],
                reverse=maximize,
            )

            for rank, idx in enumerate(sorted_indices[:actual_n]):
                bundle_dir = _resolve_ensemble_bundle_dir(run_path, idx)
                if not bundle_dir.is_dir():
                    raise FileNotFoundError(
                        f"Expected bundle dir not found: {bundle_dir}"
                    )
                selected_bundles.append(str(bundle_dir))
                logger.info(
                    "Run '%s': selected member %d (rank %d, %s=%.4f)",
                    run_path.name, idx, rank + 1, metric, values[idx],
                )

        elif xgb_metrics_path.exists():
            # --- XGBoost fingerprint ensemble (no per_model_metrics) ---
            with open(xgb_metrics_path) as f:
                xgb_data = json.load(f)
            per_member = xgb_data.get("per_member", {})
            raw_key = (
                metric[len("test_"):] if metric.startswith("test_")
                else metric
            )
            member_vals: Dict[str, float] = {}
            for fp_type, metrics in per_member.items():
                if raw_key in metrics:
                    member_vals[fp_type] = metrics[raw_key]
                elif metric in metrics:
                    member_vals[fp_type] = metrics[metric]
            if not member_vals:
                raise KeyError(
                    f"Metric '{metric}' not found in "
                    f"ensemble_test_metrics.json per_member."
                )

            sorted_fps = sorted(
                member_vals, key=member_vals.get, reverse=maximize,
            )
            n_available = len(sorted_fps)
            actual_n = min(top_n, n_available)
            if top_n > n_available:
                logger.warning(
                    "Run '%s': requested top_n=%d but only %d members "
                    "available",
                    run_path.name, top_n, n_available,
                )

            # Read metadata for bundle dir naming
            metadata_path = run_path / "training_metadata.json"
            task_type = "classification"
            if metadata_path.exists():
                with open(metadata_path) as f:
                    md = json.load(f)
                task_type = md.get("task_type", task_type)

            for rank, fp_type in enumerate(sorted_fps[:actual_n]):
                bundle_dir = run_path / f"XGBoost_{task_type}_{fp_type}"
                if not bundle_dir.is_dir():
                    bundle_dir = _find_single_model_bundle(run_path)
                selected_bundles.append(str(bundle_dir))
                logger.info(
                    "Run '%s': selected member %s (rank %d, %s=%.4f)",
                    run_path.name, fp_type, rank + 1, metric,
                    member_vals[fp_type],
                )

        elif test_metrics_path.exists():
            # --- Single-model run ---
            bundle_dir = _find_single_model_bundle(run_path)
            selected_bundles.append(str(bundle_dir))

            with open(test_metrics_path) as f:
                test_metrics = json.load(f)

            metric_val = test_metrics.get(metric)
            if metric_val is not None:
                logger.info(
                    "Run '%s': single model (%s=%.4f)",
                    run_path.name, metric, metric_val,
                )
            else:
                logger.info(
                    "Run '%s': single model (metric '%s' not in "
                    "test_metrics.json)",
                    run_path.name, metric,
                )

            if top_n > 1:
                logger.warning(
                    "Run '%s': top_n=%d requested but only 1 model "
                    "available (single-model run)",
                    run_path.name, top_n,
                )

        else:
            raise FileNotFoundError(
                f"Run directory '{run_path}' contains neither "
                f"'per_model_metrics.json', 'test_metrics.json', "
                f"nor 'ensemble_test_metrics.json'."
            )

    # --- Optional task type validation ---
    if validate_task_type and selected_bundles:
        task_types = set()
        for bundle_str in selected_bundles:
            config_path = Path(bundle_str) / "config.json"
            if config_path.exists():
                with open(config_path) as f:
                    cfg = json.load(f)
                tt = cfg.get("task_type")
                if tt:
                    task_types.add(tt)
        if len(task_types) > 1:
            logger.warning(
                "Selected models have mixed task types: %s. "
                "Ensure this is intentional.",
                task_types,
            )

    logger.info(
        "Selected %d model bundle(s) from %d run(s)",
        len(selected_bundles), len(run_dirs),
    )
    return selected_bundles


def _discover_ensemble_bundle_dirs(run_dir: Path) -> List[str]:
    """Return paths to all ensemble member bundles in a run directory.

    Handles GNN runs (``ensemble_member_{idx}`` directories driven
    by ``per_model_metrics.json``), XGBoost fingerprint ensemble runs
    (``XGBoost_{task}_{fp_type}`` directories driven by
    ``ensemble_test_metrics.json`` and ``training_metadata.json``),
    and single-model runs (``test_metrics.json`` only).

    Parameters
    ----------
    run_dir : Path
        Root run directory produced by a training workflow.

    Returns
    -------
    list of str
        Absolute paths to every bundle directory, in index order.

    Raises
    ------
    FileNotFoundError
        If *run_dir* is not a directory, a required metadata file is
        missing, or an expected bundle subdirectory does not exist.
    """
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    per_model_path = run_dir / "per_model_metrics.json"
    xgb_metrics_path = run_dir / "ensemble_test_metrics.json"
    test_metrics_path = run_dir / "test_metrics.json"

    if per_model_path.exists():
        # GNN ensemble: one member per entry in per_model_metrics.json
        with open(per_model_path) as f:
            per_model_metrics = json.load(f)
        dirs = []
        for idx in range(len(per_model_metrics)):
            bundle_dir = _resolve_ensemble_bundle_dir(run_dir, idx)
            if not bundle_dir.is_dir():
                raise FileNotFoundError(
                    f"Expected bundle dir not found: {bundle_dir}"
                )
            dirs.append(str(bundle_dir))
        return dirs

    elif xgb_metrics_path.exists():
        # XGBoost fingerprint ensemble: member list from training_metadata.json
        metadata_path = run_dir / "training_metadata.json"
        if not metadata_path.exists():
            raise FileNotFoundError(
                f"training_metadata.json not found in {run_dir}"
            )
        with open(metadata_path) as f:
            metadata = json.load(f)
        fp_types = metadata.get("ensemble_fp_types", [])
        task_type = metadata.get("task_type", "classification")
        dirs = []
        for fp_type in fp_types:
            bundle_dir = run_dir / f"XGBoost_{task_type}_{fp_type}"
            if not bundle_dir.is_dir():
                raise FileNotFoundError(
                    f"Expected bundle dir not found: {bundle_dir}"
                )
            dirs.append(str(bundle_dir))
        return dirs

    elif test_metrics_path.exists():
        # Single-model run
        return [str(_find_single_model_bundle(run_dir))]

    else:
        raise FileNotFoundError(
            f"Run directory '{run_dir}' contains neither "
            f"'per_model_metrics.json', 'test_metrics.json', "
            f"nor 'ensemble_test_metrics.json'."
        )


def _resolve_ensemble_bundle_dir(run_dir: Path, idx: int) -> Path:
    """Resolve the bundle directory for ensemble member *idx*.

    Handles both GNN ensembles (``ensemble_member_{idx}``) and
    XGBoost fingerprint ensembles (``XGBoost_{task}_{fp_type}``).

    Parameters
    ----------
    run_dir : Path
        Root run directory.
    idx : int
        Zero-based member index.

    Returns
    -------
    Path
        Path to the bundle directory.
    """
    # Standard GNN naming
    standard = run_dir / f"ensemble_member_{idx}"
    if standard.is_dir():
        return standard

    # XGBoost fingerprint ensemble: read metadata for fp_type ordering
    metadata_path = run_dir / "training_metadata.json"
    if metadata_path.exists():
        with open(metadata_path) as f:
            metadata = json.load(f)
        fp_types = metadata.get("ensemble_fp_types", [])
        task_type = metadata.get("task_type", "classification")
        if idx < len(fp_types):
            xgb_dir = run_dir / f"XGBoost_{task_type}_{fp_types[idx]}"
            if xgb_dir.is_dir():
                return xgb_dir

    # Fallback: return the standard path (will raise if it doesn't exist)
    return standard


def _find_single_model_bundle(run_dir: Path) -> Path:
    """Locate the model bundle subdirectory in a single-model run.

    Parameters
    ----------
    run_dir : Path
        Run directory containing a single model bundle.

    Returns
    -------
    Path
        Path to the model bundle subdirectory.

    Raises
    ------
    FileNotFoundError
        If no bundle subdirectory containing ``config.json`` is found.
    """
    for child in sorted(run_dir.iterdir()):
        if child.is_dir() and (child / "config.json").exists():
            return child
    raise FileNotFoundError(
        f"No model bundle directory (containing config.json) found in "
        f"{run_dir}. Expected a subdirectory like "
        f"'GATModel_classification/' or 'ensemble_member_0/'."
    )


def _normalise_input(
    input_data: Union[pd.DataFrame, str, List[str]],
    smiles_column: str,
) -> pd.DataFrame:
    """Convert input to a DataFrame with a SMILES column.

    Parameters
    ----------
    input_data : pd.DataFrame or str or list of str
        Input molecules.
    smiles_column : str
        Expected name of the SMILES column.

    Returns
    -------
    pd.DataFrame
        DataFrame with the SMILES column.

    Raises
    ------
    ValueError
        If a DataFrame is provided without the expected SMILES column.
    TypeError
        If the input type is not supported.
    """
    if isinstance(input_data, pd.DataFrame):
        if smiles_column not in input_data.columns:
            raise ValueError(
                f"DataFrame missing '{smiles_column}' column. "
                f"Available columns: {list(input_data.columns)}"
            )
        return input_data
    if isinstance(input_data, str):
        return pd.DataFrame({smiles_column: [input_data]})
    if isinstance(input_data, list):
        return pd.DataFrame({smiles_column: input_data})
    raise TypeError(
        f"input_data must be a DataFrame, str, or list of str, "
        f"got {type(input_data).__name__}"
    )


def _apply_unit_conversion(
    df: pd.DataFrame,
    property_name: str,
    conversion: Dict[str, Any],
) -> pd.DataFrame:
    """Apply a linear unit conversion to a prediction column.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with predictions.
    property_name : str
        Name of the column to convert.
    conversion : dict
        Keys: ``"factor"`` (float), ``"offset"`` (float),
        ``"new_name"`` (str).

    Returns
    -------
    pd.DataFrame
        DataFrame with the converted column added.
    """
    factor = conversion.get("factor", 1.0)
    offset = conversion.get("offset", 0.0)
    new_name = conversion.get("new_name", f"{property_name}_converted")

    df[new_name] = df[property_name] * factor + offset

    std_col = f"{property_name}_std"
    if std_col in df.columns:
        df[f"{new_name}_std"] = df[std_col] * abs(factor)

    return df
