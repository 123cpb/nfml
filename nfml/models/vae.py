"""Variational Autoencoder for de novo molecular generation."""
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class VAE(nn.Module):
    """Variational Autoencoder for molecular generation.

    Operates on flattened tensor representations of molecules
    (one-hot atom features + adjacency bond tensors).

    Parameters
    ----------
    x_dim : int
        Flattened input dimension (row_dim * col_dim).
    h_dim1 : int
        First hidden layer dimension.
    h_dim2 : int
        Second hidden layer dimension.
    z_dim : int
        Latent space dimension.
    """

    model_family: str = "vae"

    def __init__(
        self,
        x_dim: int,
        h_dim1: int = 512,
        h_dim2: int = 256,
        z_dim: int = 128,
    ) -> None:
        super().__init__()
        # Encoder
        self.fc1 = nn.Linear(x_dim, h_dim1)
        self.fc2 = nn.Linear(h_dim1, h_dim2)
        self.fc31 = nn.Linear(h_dim2, z_dim)  # mu
        self.fc32 = nn.Linear(h_dim2, z_dim)  # log_var
        # Decoder
        self.fc4 = nn.Linear(z_dim, h_dim2)
        self.fc5 = nn.Linear(h_dim2, h_dim1)
        self.fc6 = nn.Linear(h_dim1, x_dim)

    def encoder(self, x: torch.Tensor) -> tuple:
        """Encode input to latent parameters (mu, log_var)."""
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        return self.fc31(h), self.fc32(h)

    def sampling(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """Reparameterisation trick."""
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return eps.mul(std).add(mu)

    def decoder(
        self, z: torch.Tensor, return_logits: bool = False
    ) -> torch.Tensor:
        """Decode latent vector to reconstruction.

        Parameters
        ----------
        z : torch.Tensor
            Latent vector.
        return_logits : bool
            If True, return raw logits (pre-sigmoid). Used during training
            with ``binary_cross_entropy_with_logits`` for numerical stability.
        """
        h = F.relu(self.fc4(z))
        h = F.relu(self.fc5(h))
        logits = self.fc6(h)
        return logits if return_logits else torch.sigmoid(logits)

    def forward(
        self,
        x: torch.Tensor,
        x_dim: Optional[int] = None,
        return_logits: bool = False,
    ) -> tuple:
        """Forward pass: encode → sample → decode.

        Parameters
        ----------
        x : torch.Tensor
            Input batch.
        x_dim : int, optional
            Flattened dimension for reshaping. If *None*, the input
            dimension stored during construction is used.
        return_logits : bool
            If True, the decoder returns raw logits instead of
            sigmoid-activated probabilities.

        Returns
        -------
        tuple
            (reconstruction, mu, log_var)
        """
        if x_dim is None:
            x_dim = self.fc1.in_features
        mu, log_var = self.encoder(x.view(-1, x_dim))
        z = self.sampling(mu, log_var)
        return self.decoder(z, return_logits=return_logits), mu, log_var
