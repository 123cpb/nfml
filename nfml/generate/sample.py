"""
VAE-based molecular generation.

Provides functions for generating novel molecules by sampling from a trained
VAE latent space and saving results to disk.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import torch

from nfml.generate.mol_db import dedupe_against_source, merge_into_mol_db
from nfml.predict.inference import sample_vae_latent_space

logger = logging.getLogger(__name__)


def generate_molecules(
    model: torch.nn.Module,
    source_df: pd.DataFrame,
    max_length: int,
    file_name: str,
    loops: int,
    z_dim: int,
    samples: int,
    device: torch.device,
    atom_labels: List[int],
    row_dim: int,
    col_dim: int,
    atom_decoder: Dict[int, int],
    bond_decoder: Dict[int, Any],
    data_dir: Optional[Path] = None,
    flush_every: int = 50,
) -> pd.DataFrame:
    """
    Generate molecules using a VAE model and save results to Excel file.

    Sampling accumulates in memory and the output file is rewritten every
    *flush_every* iterations rather than on every one. Valid molecules are
    rare, so this loop is normally run with a very large *loops* and stopped
    by hand; periodic flushing keeps that safe without making disk I/O scale
    with the iteration count. The file is always written on exit, including
    on ``KeyboardInterrupt``.

    Parameters
    ----------
    model : torch.nn.Module
        Trained VAE model.
    source_df : pd.DataFrame
        Source dataframe containing reference data. Molecules already present
        here are discarded from each batch.
    max_length : int
        Maximum length for generated molecules.
    file_name : str
        Name of the output file (without extension).
    loops : int
        Number of generation iterations.
    z_dim : int
        Dimensionality of the latent space.
    samples : int
        Number of samples to generate per iteration.
    device : torch.device
        Device to run the model on.
    atom_labels : list of int
        Labels for atoms used in the model.
    row_dim : int
        Row dimension for the model.
    col_dim : int
        Column dimension for the model.
    atom_decoder : dict
        Decoder for atoms.
    bond_decoder : dict
        Decoder for bonds.
    data_dir : Path, optional
        Directory for reading/writing the output Excel file. Defaults
        to ``Path("data")`` (relative to the current working directory).
    flush_every : int
        Write the accumulated results to disk every this many iterations.
        Set to 1 to write on every iteration.

    Returns
    -------
    pd.DataFrame
        Final dataframe containing all generated molecules.
    """
    data_dir = Path("data") if data_dir is None else Path(data_dir)
    path = data_dir / (file_name + ".xlsx")
    path.parent.mkdir(parents=True, exist_ok=True)

    model.to(device)

    try:
        all_df = pd.read_excel(path)
    except FileNotFoundError:
        all_df = pd.DataFrame({"SMILES": []})

    try:
        for i in range(loops):
            logger.info("Iteration %d: all_df shape = %s", i + 1, all_df.shape)

            vae_df = sample_vae_latent_space(
                vae=model,
                n_samples=samples,
                z_dim=z_dim,
                max_size=max_length,
                atom_labels=atom_labels,
                row_dim=row_dim,
                col_dim=col_dim,
                atom_decoder=atom_decoder,
                bond_decoder=bond_decoder,
                device=device,
            )

            gen_df = dedupe_against_source(vae_df, source_df)
            logger.info("Iteration %d: gen_df shape = %s", i + 1, gen_df.shape)

            all_df = merge_into_mol_db(gen_df, all_df)
            logger.info(
                "Iteration %d: Updated all_df shape = %s", i + 1, all_df.shape
            )

            if flush_every > 0 and (i + 1) % flush_every == 0:
                all_df.to_excel(path, index=False)
                logger.info(
                    "Checkpointed %d molecules to %s", len(all_df), path
                )
    except KeyboardInterrupt:
        logger.warning("Interrupted — writing accumulated results before exit.")
        raise
    finally:
        all_df.to_excel(path, index=False)
        logger.info("Wrote %d molecules to %s", len(all_df), path)

    return all_df
