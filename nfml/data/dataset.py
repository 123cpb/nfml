"""PyTorch Dataset wrappers for non-graph molecular representations."""
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


class FingerprintDataset(Dataset):
    """Dataset wrapping fingerprint arrays and target values.

    Shape contract
    --------------
    Targets are stored internally with shape ``(n_samples, 1)``. A 1D
    ``targets`` input is reshaped; a 2D input with ``shape[1] != 1``
    raises ``ValueError``. ``__getitem__`` therefore yields target
    tensors of shape ``(1,)`` per sample and, when collated by a
    default PyTorch ``DataLoader``, batched targets of shape
    ``(batch_size, 1)``.

    Consumer models MUST emit predictions of matching shape
    ``(batch_size, 1)``. A head that squeezes to ``(batch_size,)``
    will silently broadcast against the ``(batch_size, 1)`` targets in
    a loss function such as ``MSELoss``/``BCELoss``, producing a
    wrong-shaped loss rather than a clear error. All predictors in
    this package already satisfy the contract.

    Parameters
    ----------
    fingerprints : np.ndarray
        Shape ``(n_samples, n_features)``.  Cast to ``float32``.
    targets : np.ndarray
        Shape ``(n_samples,)`` or ``(n_samples, 1)``.  Cast to
        ``float32`` and reshaped to ``(n_samples, 1)``.
    smiles : list of str, optional
        SMILES strings for each sample.  Stored for reference but
        not returned by :meth:`__getitem__`.
    """

    def __init__(
        self,
        fingerprints: np.ndarray,
        targets: np.ndarray,
        smiles: Optional[List[str]] = None,
    ) -> None:
        self.fingerprints = torch.tensor(
            np.asarray(fingerprints, dtype=np.float32)
        )
        arr = np.asarray(targets, dtype=np.float32)
        if arr.ndim > 1 and arr.shape[1] != 1:
            raise ValueError(
                f"Expected 1D targets or shape (n, 1), got shape {arr.shape}"
            )
        self.targets = torch.tensor(arr).reshape(-1, 1)
        self.smiles = smiles

    def __len__(self) -> int:
        return len(self.fingerprints)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.fingerprints[idx], self.targets[idx]
