"""Prediction and inference pipelines for molecular property prediction."""

from nfml.predict.uncertainty import (
    classification_confidence,
    ensemble_uncertainty,
    flag_ood_molecules,
    tanimoto_nearest_neighbour,
)
from nfml.predict.inference import (
    graph2mol,
    sample_vae_latent_space,
    predict_single_model,
    predict_ensemble,
    predict_molecular_properties,
    filter_predictions,
    combine_predictions,
)
from nfml.predict.pipeline import (
    PipelineStepConfig,
    PipelineConfig,
    PredictionPipeline,
    PhaseSequencePipeline,
    classify_then_predict,
    select_best_from_ensembles,
)

__all__ = [
    # Core inference
    "graph2mol",
    "sample_vae_latent_space",
    "predict_single_model",
    "predict_ensemble",
    "predict_molecular_properties",
    "filter_predictions",
    "combine_predictions",
    # Uncertainty
    "classification_confidence",
    "ensemble_uncertainty",
    "flag_ood_molecules",
    "tanimoto_nearest_neighbour",
    # Pipeline
    "PipelineStepConfig",
    "PipelineConfig",
    "PredictionPipeline",
    "PhaseSequencePipeline",
    "classify_then_predict",
    "select_best_from_ensembles",
]
