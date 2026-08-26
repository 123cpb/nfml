"""
Molecular featurisation for VAE models.

Converts RDKit molecule objects into the flat adjacency/feature tensor
representation consumed by the VAE. Deliberately free of ``torch_geometric``
so that generation work never pulls in the GNN stack.
"""
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from rdkit import Chem

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# VAE featurisation
# ---------------------------------------------------------------------------


def coders(
    molecules: List[Chem.Mol],
) -> Tuple[Dict, Dict, Dict, Dict]:
    """Create atom and bond encoders/decoders from a list of RDKit molecules.

    Parameters
    ----------
    molecules : list of rdkit.Chem.Mol
        Molecules to derive the encoding alphabet from.

    Returns
    -------
    tuple
        (atom_encoder, atom_decoder, bond_encoder, bond_decoder)
    """
    atom_labels = sorted(
        set(
            atom.GetAtomicNum()
            for mol in molecules
            for atom in mol.GetAtoms()
        )
        | {0}
    )

    atom_encoder = {label: idx for idx, label in enumerate(atom_labels)}
    atom_decoder = {idx: label for idx, label in enumerate(atom_labels)}

    bond_labels = [Chem.rdchem.BondType.ZERO] + list(
        sorted(
            set(
                bond.GetBondType()
                for mol in molecules
                for bond in mol.GetBonds()
            )
        )
    )

    bond_encoder = {label: idx for idx, label in enumerate(bond_labels)}
    bond_decoder = {idx: label for idx, label in enumerate(bond_labels)}

    return atom_encoder, atom_decoder, bond_encoder, bond_decoder


def _graph_features(
    mol: Chem.Mol, atom_labels: List[int], max_length: Optional[int] = None
) -> np.ndarray:
    """Create a one-hot encoded node matrix for an RDKit molecule (VAE).

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        RDKit molecule object.
    atom_labels : list of int
        Atomic numbers for atoms present in the dataset.
    max_length : int, optional
        Maximum molecule size; pads with zero rows if needed.

    Returns
    -------
    np.ndarray
        Shape ``(max_length, len(atom_labels))``.
    """
    max_length = max_length if max_length is not None else mol.GetNumAtoms()

    features = np.array(
        [[a.GetAtomicNum() == i for i in atom_labels] for a in mol.GetAtoms()],
        dtype=np.int32,
    )

    return np.vstack(
        (features, np.zeros((max_length - features.shape[0], features.shape[1])))
    )


def _feature_size(
    mol: Chem.Mol, atom_labels: List[int], max_length: Optional[int] = None
) -> torch.Tensor:
    """Create a one-hot encoded feature tensor for the VAE.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        RDKit molecule object.
    atom_labels : list of int
        Atomic numbers for atoms present.
    max_length : int, optional
        Maximum molecule size.

    Returns
    -------
    torch.Tensor
        Shape ``(max_length, len(atom_labels))``.
    """
    feature = _graph_features(mol, atom_labels, max_length)
    feature = torch.tensor(feature, dtype=torch.float)

    # Assign "no atom" to first column for padding rows
    for i in range(feature.shape[0]):
        if 1 not in feature[i]:
            feature[i, 0] = 1

    return feature


def _graph_adjacency(
    mol: Chem.Mol,
    atom_number: int,
    bond_encoder_m: Dict[Any, int],
    connected: bool = True,
) -> Optional[torch.Tensor]:
    """Create a bond tensor for each node in the molecule (VAE).

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        RDKit molecule object.
    atom_number : int
        Maximum molecule size (max_length).
    bond_encoder_m : dict
        Maps bond types to integer indices.
    connected : bool
        If True, returns None for disconnected molecules.

    Returns
    -------
    torch.Tensor or None
        Shape ``(atom_number, n_bond_types * atom_number)``, or None if
        the molecule is disconnected.
    """
    n_bond_types = len(bond_encoder_m)
    A = np.zeros(shape=(atom_number, atom_number), dtype=np.int32)

    begin = [b.GetBeginAtomIdx() for b in mol.GetBonds()]
    end = [b.GetEndAtomIdx() for b in mol.GetBonds()]
    bond_type = [bond_encoder_m[b.GetBondType()] for b in mol.GetBonds()]

    A[begin, end] = bond_type
    A[end, begin] = bond_type

    degree = np.sum(A[: mol.GetNumAtoms(), : mol.GetNumAtoms()], axis=-1)

    adj = A if connected and (degree > 0).all() else None

    if adj is None:
        return None

    # Remove lower triangle
    for i in range(adj.shape[0]):
        adj[i, 0:i] = 0

    # One-hot encode bonds for each node
    oh_list = []
    for i in range(adj.shape[0]):
        oh = np.zeros(shape=(atom_number, n_bond_types), dtype=np.int32)
        for j in range(adj.shape[1]):
            oh[j, adj[i][j]] = 1
        oh_list.append(torch.tensor(oh))

    return torch.cat(oh_list, dim=1)




def vae_featurise(
    df: "pd.DataFrame",
    bond_encoder: dict,
    max_length: int,
) -> Tuple[List[torch.Tensor], int, int, int, list]:
    """Featurise molecules as flat tensors for the VAE.

    This replaces ``vae_dataloaders`` but does **not** create DataLoaders
    — that is the responsibility of the training loop.

    Parameters
    ----------
    df : pd.DataFrame
        Processed DataFrame with ``RDKIT_MOL``, ``LENGTH``, ``SMILES`` columns.
    bond_encoder : dict
        Bond type to index mapping.
    max_length : int
        Maximum molecule size for padding.

    Returns
    -------
    tuple
        (data_list, row_dim, col_dim, out_dim, atom_labels)
    """
    data_list: List[torch.Tensor] = []

    atom_labels = sorted(
        set(
            atom.GetAtomicNum()
            for mol in df["RDKIT_MOL"]
            if mol is not None
            for atom in mol.GetAtoms()
        )
        | {0}
    )

    logger.info("Number of molecules in df: %d", len(df["RDKIT_MOL"]))

    for i in range(len(df["RDKIT_MOL"])):
        try:
            mol = df["RDKIT_MOL"].iloc[i]
            if mol is None:
                logger.warning("Skipping None molecule: %s", df["SMILES"].iloc[i])
                continue

            length_val = int(df["LENGTH"].iloc[i])
            if length_val < 1 or length_val > max_length:
                logger.warning(
                    "Invalid molecule length %d for %s; skipping.",
                    length_val, df["SMILES"].iloc[i],
                )
                continue

            length = [[0] for _ in range(max_length)]
            length[length_val - 1] = [1]
            length_tensor = torch.tensor(length)

            feat = _feature_size(mol, atom_labels, max_length)
            adj = _graph_adjacency(mol, max_length, bond_encoder)
            if adj is None:
                logger.warning(
                    "Skipping disconnected molecule: %s",
                    df["SMILES"].iloc[i],
                )
                continue

            data_list.append(
                torch.cat([length_tensor, feat, adj], dim=1).float()
            )
        except Exception:
            logger.warning("Error featurising: %s", df["SMILES"].iloc[i])
            continue

    if not data_list:
        raise ValueError("No molecules were successfully featurised")

    row_dim = data_list[0].shape[0]
    col_dim = data_list[0].shape[1]
    out_dim = row_dim * col_dim

    return data_list, row_dim, col_dim, out_dim, atom_labels
