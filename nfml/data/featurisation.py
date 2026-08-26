"""
Molecular featurisation for GNN models.

Converts RDKit molecule objects into PyTorch Geometric graph Data objects.
VAE featurisation lives in :mod:`nfml.data.vae_featurisation`.
"""
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem.rdmolops import GetAdjacencyMatrix
from torch_geometric.data import Data

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PERMITTED_ATOMS = [
    "C", "N", "O", "S", "F", "Si", "P", "Cl", "Br", "Mg", "Na",
    "Ca", "Fe", "As", "Al", "I", "B", "V", "K", "Tl", "Yb", "Sb",
    "Sn", "Ag", "Pd", "Co", "Se", "Ti", "Zn", "Li", "Ge", "Cu",
    "Au", "Ni", "Cd", "In", "Mn", "Zr", "Cr", "Pt", "Hg", "Pb",
    "Unknown",
]

PERMITTED_BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _one_hot_encoding(x: object, permitted_list: list) -> List[int]:
    """One-hot encode *x* against *permitted_list*.

    Elements not in the permitted list are mapped to the last entry.
    """
    if x not in permitted_list:
        x = permitted_list[-1]
    return [int(x == s) for s in permitted_list]


# ---------------------------------------------------------------------------
# GNN featurisation
# ---------------------------------------------------------------------------


def _get_atom_features(
    atom: Chem.Atom,
    use_chirality: bool = True,
    hydrogens_implicit: bool = True,
) -> np.ndarray:
    """Compute a 1-D feature vector for an RDKit atom.

    Parameters
    ----------
    atom : rdkit.Chem.Atom
        The atom to featurise.
    use_chirality : bool
        Whether to include chirality features.
    hydrogens_implicit : bool
        Whether hydrogens are implicit (adds H-count features).

    Returns
    -------
    np.ndarray
        1-D atom feature vector.
    """
    permitted_atoms = PERMITTED_ATOMS
    if not hydrogens_implicit:
        permitted_atoms = ["H"] + permitted_atoms

    atom_type_enc = _one_hot_encoding(str(atom.GetSymbol()), permitted_atoms)
    n_heavy_neighbors_enc = _one_hot_encoding(
        int(atom.GetDegree()), [0, 1, 2, 3, 4, "MoreThanFour"]
    )
    formal_charge_enc = _one_hot_encoding(
        int(atom.GetFormalCharge()), [-3, -2, -1, 0, 1, 2, 3, "Extreme"]
    )
    hybridisation_type_enc = _one_hot_encoding(
        str(atom.GetHybridization()),
        ["S", "SP", "SP2", "SP3", "SP3D", "SP3D2", "OTHER"],
    )
    is_in_a_ring_enc = [int(atom.IsInRing())]
    is_aromatic_enc = [int(atom.GetIsAromatic())]
    atomic_mass_scaled = [float((atom.GetMass() - 10.812) / 116.029)]
    vdw_radius_scaled = [
        float(
            (Chem.GetPeriodicTable().GetRvdw(atom.GetAtomicNum()) - 1.5) / 0.6
        )
    ]
    covalent_radius_scaled = [
        float(
            (Chem.GetPeriodicTable().GetRcovalent(atom.GetAtomicNum()) - 0.64)
            / 0.76
        )
    ]

    feature_vector = (
        atom_type_enc
        + n_heavy_neighbors_enc
        + formal_charge_enc
        + hybridisation_type_enc
        + is_in_a_ring_enc
        + is_aromatic_enc
        + atomic_mass_scaled
        + vdw_radius_scaled
        + covalent_radius_scaled
    )

    if use_chirality:
        chirality_type_enc = _one_hot_encoding(
            str(atom.GetChiralTag()),
            [
                "CHI_UNSPECIFIED",
                "CHI_TETRAHEDRAL_CW",
                "CHI_TETRAHEDRAL_CCW",
                "CHI_OTHER",
            ],
        )
        feature_vector += chirality_type_enc

    if hydrogens_implicit:
        n_hydrogens_enc = _one_hot_encoding(
            int(atom.GetTotalNumHs()), [0, 1, 2, 3, 4, "MoreThanFour"]
        )
        feature_vector += n_hydrogens_enc

    return np.array(feature_vector)


def _get_bond_features(
    bond: Chem.Bond, use_stereochemistry: bool = True
) -> np.ndarray:
    """Compute a 1-D feature vector for an RDKit bond.

    Parameters
    ----------
    bond : rdkit.Chem.Bond
        The bond to featurise.
    use_stereochemistry : bool
        Whether to include stereochemistry features.

    Returns
    -------
    np.ndarray
        1-D bond feature vector.
    """
    bond_type_enc = _one_hot_encoding(bond.GetBondType(), PERMITTED_BOND_TYPES)
    bond_is_conj_enc = [int(bond.GetIsConjugated())]
    bond_is_in_ring_enc = [int(bond.IsInRing())]

    feature_vector = bond_type_enc + bond_is_conj_enc + bond_is_in_ring_enc

    if use_stereochemistry:
        stereo_type_enc = _one_hot_encoding(
            str(bond.GetStereo()),
            ["STEREOZ", "STEREOE", "STEREOANY", "STEREONONE"],
        )
        feature_vector += stereo_type_enc

    return np.array(feature_vector)


def smiles_to_graph_data_list(smiles_list: List[str]) -> List[Data]:
    """Convert a list of SMILES strings to PyTorch Geometric Data objects.

    Parameters
    ----------
    smiles_list : list of str
        SMILES strings to convert.

    Returns
    -------
    list of torch_geometric.data.Data
        Graph data objects with node features (x), edge indices (edge_index),
        edge features (edge_attr), and the original SMILES string.
    """
    data_list: List[Data] = []

    # Compute feature dimensions once using a reference molecule
    ref_mol = Chem.MolFromSmiles("O=O")
    n_node_features = len(_get_atom_features(ref_mol.GetAtomWithIdx(0)))
    n_edge_features = len(_get_bond_features(ref_mol.GetBondBetweenAtoms(0, 1)))

    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            logger.warning("Could not parse SMILES: %s — skipping", smiles)
            data_list.append(None)
            continue

        n_nodes = mol.GetNumAtoms()
        n_edges = 2 * mol.GetNumBonds()

        # Node features
        X = np.zeros((n_nodes, n_node_features))
        for atom in mol.GetAtoms():
            X[atom.GetIdx(), :] = _get_atom_features(atom)
        X = torch.tensor(X, dtype=torch.float)

        # Edge index
        rows, cols = np.nonzero(GetAdjacencyMatrix(mol))
        E = torch.stack(
            [
                torch.from_numpy(rows.astype(np.int64)),
                torch.from_numpy(cols.astype(np.int64)),
            ],
            dim=0,
        )

        # Edge features
        EF = np.zeros((n_edges, n_edge_features))
        for k, (i, j) in enumerate(zip(rows, cols)):
            EF[k] = _get_bond_features(mol.GetBondBetweenAtoms(int(i), int(j)))
        EF = torch.tensor(EF, dtype=torch.float)

        data_list.append(
            Data(x=X, edge_index=E, edge_attr=EF, smiles=smiles)
        )

    return data_list


def create_graph_dataset(
    df: "pd.DataFrame",
    prop_col: str,
    task_type: str = "classification",
) -> List[Data]:
    """Create a list of graph Data objects with property labels attached.

    This replaces both ``classifier_dataloader`` and ``predictor_dataloader``.
    For regression tasks the **unscaled** property is stored as ``data.prop``
    — scaling should be done inside the training loop on a per-fold basis.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with at least a ``SMILES`` column and *prop_col*.
    prop_col : str
        Column name containing the target property.
    task_type : str
        ``"classification"`` or ``"regression"``.

    Returns
    -------
    list of torch_geometric.data.Data
        Each Data object has ``x``, ``edge_index``, ``edge_attr``,
        ``smiles``, and ``prop`` attributes.
    """
    import pandas as pd  # local import to avoid circular at module level

    # smiles_to_graph_data_list returns a list positionally aligned to the
    # input SMILES, with None in positions where parsing failed. Zipping
    # against the property column before dropping Nones is the only safe
    # way to preserve label alignment when duplicate SMILES carry different
    # target values.
    data_list_raw = smiles_to_graph_data_list(df["SMILES"].tolist())
    props = df[prop_col].tolist()
    if len(data_list_raw) != len(props):
        raise RuntimeError(
            "smiles_to_graph_data_list returned a list of length "
            f"{len(data_list_raw)} but DataFrame has {len(props)} rows; "
            "positional alignment broken."
        )

    data_list: List[Data] = []
    for data, prop_val in zip(data_list_raw, props):
        if data is None:
            continue
        if task_type == "classification":
            data.prop = torch.tensor(prop_val, dtype=torch.float32).reshape(-1, 1)
        else:
            # Store raw (unscaled) property — scaling happens in training loop
            data.prop = torch.tensor(float(prop_val), dtype=torch.float32).reshape(-1, 1)
        data.x = data.x.float()
        data_list.append(data)

    return data_list
