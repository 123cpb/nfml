"""Data loading, processing, and featurisation for molecular ML."""

from nfml.data.loading import Molecule, process_exp_data
from nfml.data.splitting import (
    get_split_strategy,
    random_split,
    scaffold_kfold,
    scaffold_split,
    stratify_labels,
)
from nfml.data.curation import detect_duplicates, summarise_dataset
from nfml.data.fingerprints import (
    available_fingerprint_types,
    clean_fingerprints_and_targets,
    compute_fingerprints,
    compute_morgan_fingerprints,
    get_fingerprint_feature_names,
    precompute_conformers,
    validate_smiles,
)
from nfml.data.dataset import FingerprintDataset
from nfml.data.featurisation import create_graph_dataset, smiles_to_graph_data_list
from nfml.data.vae_featurisation import coders, vae_featurise

__all__ = [
    # Loading
    "Molecule",
    "process_exp_data",
    # GNN featurisation
    "create_graph_dataset",
    "smiles_to_graph_data_list",
    # VAE featurisation
    "coders",
    "vae_featurise",
    # Splitting strategies
    "get_split_strategy",
    "random_split",
    "scaffold_kfold",
    "scaffold_split",
    "stratify_labels",
    # Dataset curation
    "detect_duplicates",
    "summarise_dataset",
    # Fingerprints
    "available_fingerprint_types",
    "clean_fingerprints_and_targets",
    "compute_fingerprints",
    "compute_morgan_fingerprints",
    "get_fingerprint_feature_names",
    "precompute_conformers",
    "validate_smiles",
    # Datasets
    "FingerprintDataset",
]
