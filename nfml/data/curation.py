"""
Dataset curation functions.

Provides summary statistics and duplicate detection for molecular datasets.
"""

import logging
from typing import Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

logger = logging.getLogger(__name__)


def summarise_dataset(
    df: pd.DataFrame,
    smiles_col: str = "SMILES",
    target_col: Optional[str] = None,
    task_type: Optional[str] = None,
) -> Dict:
    """
    Compute summary statistics for a molecular dataset.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset with a SMILES column and optional target column.
    smiles_col : str
        Name of the SMILES column.
    target_col : str, optional
        Name of the target column.
    task_type : str, optional
        ``"classification"`` or ``"regression"`` (inferred if not given).

    Returns
    -------
    dict
        Summary statistics including molecule count, validity, MW stats,
        atom counts, and target distribution info.
    """
    smiles_list = df[smiles_col].tolist()
    mols = [Chem.MolFromSmiles(s) for s in smiles_list]
    valid_mols = [m for m in mols if m is not None]

    # check how many molecules can be converted into mols
    stats: Dict = {
        "n_molecules": len(smiles_list),
        "n_valid": len(valid_mols),
        "n_invalid": len(smiles_list) - len(valid_mols),
        "validity_rate": len(valid_mols) / max(len(smiles_list), 1),
    }

    # add atom analysis of the mols to stats dict
    if valid_mols:
        mws = [Descriptors.MolWt(m) for m in valid_mols]
        heavy_atoms = [m.GetNumHeavyAtoms() for m in valid_mols]
        stats["mw_mean"] = float(np.mean(mws))
        stats["mw_std"] = float(np.std(mws))
        stats["mw_min"] = float(np.min(mws))
        stats["mw_max"] = float(np.max(mws))
        stats["heavy_atoms_mean"] = float(np.mean(heavy_atoms))
        stats["heavy_atoms_max"] = int(np.max(heavy_atoms))
    
    # analysing the targets
    if target_col and target_col in df.columns:
        targets = df[target_col].dropna()

        if task_type is None:
            n_unique = targets.nunique()
            task_type = "classification" if n_unique <= 10 else "regression"

        if task_type == "classification":
            class_counts = targets.value_counts().to_dict()
            stats["class_distribution"] = class_counts
            stats["n_classes"] = len(class_counts)
            counts = list(class_counts.values())
            stats["imbalance_ratio"] = max(counts) / max(min(counts), 1)
        else:
            stats["target_mean"] = float(targets.mean())
            stats["target_std"] = float(targets.std())
            stats["target_min"] = float(targets.min())
            stats["target_max"] = float(targets.max())
            stats["target_median"] = float(targets.median())
            stats["target_skew"] = float(targets.skew())

    return stats


def detect_duplicates(
    df: pd.DataFrame,
    smiles_col: str = "SMILES",
    remove: bool = False,
) -> Union[Dict, Tuple[Dict, pd.DataFrame]]:
    """
    Detect duplicate and near-duplicate molecules using canonical SMILES
    and InChI keys.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset.
    smiles_col : str
        SMILES column name.
    remove : bool
        If True, return a tuple of (stats_dict, deduplicated_dataframe)
        with canonical-SMILES duplicates dropped (keeping first occurrence).

    Returns
    -------
    dict or (dict, pd.DataFrame)
        Keys: ``n_canonical_duplicates``, ``n_inchi_duplicates``,
        ``duplicate_indices``.  When ``remove=True``, also returns the
        deduplicated DataFrame.
    """
    smiles_list = df[smiles_col].tolist()

    canonical = []
    inchi_keys = []
    try:
        from rdkit.Chem.inchi import MolToInchi, InchiToInchiKey
        _has_inchi = True
    except ImportError:
        _has_inchi = False

    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            canonical.append(Chem.MolToSmiles(mol))
            try:
                if _has_inchi:
                    inchi = MolToInchi(mol)
                    inchi_keys.append(
                        InchiToInchiKey(inchi) if inchi else Chem.MolToSmiles(mol)
                    )
                else:
                    inchi_keys.append(Chem.MolToSmiles(mol))
            except Exception:
                inchi_keys.append(Chem.MolToSmiles(mol))
        else:
            canonical.append(None)
            inchi_keys.append(None)

    canon_series = pd.Series(canonical)
    inchi_series = pd.Series(inchi_keys)

    canon_dupes = canon_series.duplicated(keep="first")
    inchi_dupes = inchi_series.duplicated(keep="first")

    stats = {
        "n_canonical_duplicates": int(canon_dupes.sum()),
        "n_inchi_duplicates": int(inchi_dupes.sum()),
        "duplicate_indices": canon_dupes[canon_dupes].index.tolist(),
    }

    if remove:
        n_before = len(df)
        df_deduped = df.loc[~canon_dupes].reset_index(drop=True)
        logger.info(
            "Removed %d duplicate molecules (%d -> %d)",
            n_before - len(df_deduped),
            n_before,
            len(df_deduped),
        )
        return stats, df_deduped

    return stats

