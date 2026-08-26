"""
Persistence for generated molecules.

Moved here from ``utils/io.py``: these functions are only ever used by the
generation workflow, and keeping them out of the shared I/O module keeps
``pandas``-on-Excel work off the training import path.

Each file-writing helper is a thin wrapper over a pure in-memory core
(:func:`dedupe_against_source`, :func:`merge_into_mol_db`) so that callers
generating in a loop can accumulate results in memory and write once, rather
than re-reading and re-writing a spreadsheet on every iteration.
"""

import logging
from pathlib import Path
from typing import List, Optional

import pandas as pd
from rdkit import Chem

logger = logging.getLogger(__name__)


def _canonicalise(smiles: List[str], warn: bool = False) -> List[str]:
    """Canonicalise SMILES, passing through anything RDKit cannot parse."""
    out = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            if warn:
                logger.warning("Invalid SMILES skipped in deduplication: %s", smi)
            out.append(smi)
        else:
            out.append(Chem.MolToSmiles(mol))
    return out


def dedupe_against_source(
    gen_df: pd.DataFrame,
    source_df: pd.DataFrame,
) -> pd.DataFrame:
    """Canonicalise generated SMILES and drop any already present in *source_df*.

    Parameters
    ----------
    gen_df : pd.DataFrame
        DataFrame with a ``SMILES`` column of generated molecules.
    source_df : pd.DataFrame
        Reference DataFrame; molecules shared with this set are removed.

    Returns
    -------
    pd.DataFrame
        Deduplicated frame of canonical SMILES.
    """
    canon_gen = _canonicalise(gen_df["SMILES"].tolist(), warn=True)
    canon_source = _canonicalise(source_df["SMILES"].tolist())

    common = set(canon_gen).intersection(set(canon_source))
    unique_smiles = [s for s in canon_gen if s not in common]
    return pd.DataFrame({"SMILES": unique_smiles}).drop_duplicates()


def merge_into_mol_db(
    gen_df: pd.DataFrame,
    master_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merge generated molecules into a master database, in memory.

    Parameters
    ----------
    gen_df : pd.DataFrame
        DataFrame of newly generated molecules.
    master_df : pd.DataFrame
        Existing master database.

    Returns
    -------
    pd.DataFrame
        Updated master frame of canonical SMILES.
    """
    canon_all = _canonicalise(master_df["SMILES"].tolist())
    canon_gen = _canonicalise(gen_df["SMILES"].tolist())

    common = set(canon_gen).intersection(set(canon_all))
    new_smiles = [s for s in canon_gen if s not in common]

    combined = canon_all + new_smiles
    return pd.DataFrame({"SMILES": combined}).drop_duplicates()


def save_generated_mols(
    gen_df: pd.DataFrame,
    source_df: Optional[pd.DataFrame] = None,
    remove_duplicates: bool = True,
    file_name: str = "generated_molecules.xlsx",
    data_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Save generated molecules to an Excel file, optionally removing duplicates.

    Parameters
    ----------
    gen_df : pd.DataFrame
        DataFrame with a ``SMILES`` column of generated molecules.
    source_df : pd.DataFrame, optional
        Reference DataFrame; duplicates shared with this set are removed.
    remove_duplicates : bool
        Whether to remove duplicates found in *source_df*.
    file_name : str
        Output filename.
    data_dir : Path, optional
        Directory to write into. Defaults to ``Path("data")``.

    Returns
    -------
    pd.DataFrame
        The (possibly deduplicated) DataFrame that was written to disk.
    """
    target_dir = Path("data") if data_dir is None else Path(data_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    file_path = target_dir / file_name

    if remove_duplicates and source_df is not None:
        result_df = dedupe_against_source(gen_df, source_df)
        result_df.to_excel(file_path, index=False)
        return result_df

    gen_df.to_excel(file_path, index=False)
    return gen_df


def add_to_mol_db(
    gen_df: pd.DataFrame,
    mol_db: str,
    data_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Add generated molecules to a master molecule database, removing duplicates.

    Reads the master database, merges, and writes it back. Callers generating in
    a loop should prefer :func:`merge_into_mol_db` and write once at the end.

    Parameters
    ----------
    gen_df : pd.DataFrame
        DataFrame of newly generated molecules.
    mol_db : str
        Filename of the master database.
    data_dir : Path, optional
        Directory holding the database. Defaults to ``Path("data")``.

    Returns
    -------
    pd.DataFrame
        Updated master DataFrame.
    """
    target_dir = Path("data") if data_dir is None else Path(data_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    file_path = target_dir / mol_db

    result_df = merge_into_mol_db(gen_df, pd.read_excel(file_path))
    result_df.to_excel(file_path, index=False)
    return result_df
