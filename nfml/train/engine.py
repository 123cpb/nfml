"""Train and validation step functions for GNN and VAE models.

Provides single-epoch train/validation steps that are composed by the
higher-level k-fold functions in ``nfml.train.kfold``.
"""
import logging
from typing import Callable, Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from torch_geometric.loader import DataLoader

from nfml.train.metrics import classification_metrics, regression_metrics

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Class-weight utilities for imbalanced classification
# ---------------------------------------------------------------------------


def compute_class_weight(
    targets: np.ndarray,
    method: Union[str, float] = "balanced",
) -> float:
    """Compute positive-class weight for binary classification.

    Parameters
    ----------
    targets : np.ndarray
        Binary target array (0s and 1s).
    method : str or float
        ``"balanced"`` computes weight as *n_neg / n_pos*.
        A ``float`` value is returned directly.

    Returns
    -------
    float
        Weight for the positive class.

    Raises
    ------
    ValueError
        If *method* is an unrecognised string.
    """
    if isinstance(method, (int, float)):
        return float(method)
    if method == "balanced":
        n_pos = int(np.sum(targets == 1))
        n_neg = int(np.sum(targets == 0))
        if n_pos == 0:
            return 1.0
        return float(n_neg / n_pos)
    raise ValueError(f"Unknown class_weight method: {method!r}")


def make_weighted_bce_loss(pos_weight: float) -> Callable:
    """Create a weighted BCE loss function for imbalanced binary classification.

    Positive samples (target == 1) are weighted by *pos_weight*;
    negative samples keep weight 1.0.  The returned callable has the
    same signature as ``nn.BCELoss()`` — ``loss_fn(input, target) -> scalar``.

    Parameters
    ----------
    pos_weight : float
        Multiplicative weight applied to the positive-class loss terms.

    Returns
    -------
    Callable
        A drop-in replacement for ``nn.BCELoss()``.
    """
    def _weighted_bce(input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy(input, target, reduction="none")
        weights = torch.where(target == 1, pos_weight, 1.0)
        return (bce * weights).mean()

    return _weighted_bce


# ---------------------------------------------------------------------------
# VAE
# ---------------------------------------------------------------------------


def vae_loss(
    recon_x: torch.Tensor,
    x: torch.Tensor,
    mu: torch.Tensor,
    log_var: torch.Tensor,
    out_dim: int,
) -> torch.Tensor:
    """VAE loss: Binary Cross-Entropy reconstruction + KL divergence."""
    BCE = F.binary_cross_entropy_with_logits(recon_x, x.view(-1, out_dim), reduction="sum")
    KLD = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
    return BCE + KLD


def vae_train_step(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: Callable,
    device: torch.device,
    out_dim: int,
) -> float:
    """Train the VAE for one epoch. Returns average loss."""
    model.train()
    total_loss = 0.0

    for graph in dataloader:
        graph = graph.to(device)
        recon_batch, mu, log_var = model(graph, out_dim, return_logits=True)
        loss = loss_fn(recon_batch, graph, mu, log_var, out_dim)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / max(len(dataloader.dataset), 1)


def vae_val_step(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    loss_fn: Callable,
    device: torch.device,
    out_dim: int,
) -> float:
    """Evaluate the VAE on validation data for one epoch. Returns average loss."""
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for graph in dataloader:
            graph = graph.to(device)
            recon_batch, mu, log_var = model(graph, out_dim, return_logits=True)
            loss = loss_fn(recon_batch, graph, mu, log_var, out_dim)
            total_loss += loss.item()

    return total_loss / max(len(dataloader.dataset), 1)


# ---------------------------------------------------------------------------
# GNN classifier
# ---------------------------------------------------------------------------


def classifier_train_step(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: Callable,
    device: torch.device,
) -> Tuple[float, Dict[str, float]]:
    """Train classifier for one epoch.

    Returns
    -------
    tuple
        (avg_loss, metrics_dict) where metrics_dict contains accuracy,
        balanced_accuracy, precision, recall, f1, auroc, and auprc.
    """
    model.train()
    total_loss = 0.0
    total_samples = 0
    all_preds, all_targets, all_probs = [], [], []

    for graph in dataloader:
        graph = graph.to(device)
        y_pred = model(graph.x, graph.edge_index, graph.batch)
        pred = y_pred.round()
        loss = loss_fn(y_pred, graph.prop)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        bs = graph.prop.size(0)
        total_loss += loss.item() * bs
        total_samples += bs
        all_probs.extend(y_pred.detach().cpu().numpy())
        all_preds.extend(pred.detach().cpu().numpy())
        all_targets.extend(graph.prop.cpu().numpy())

    avg_loss = total_loss / max(total_samples, 1)
    metrics = classification_metrics(
        np.array(all_targets), np.array(all_preds), np.array(all_probs)
    )
    return avg_loss, metrics


def classifier_val_step(
    model: nn.Module,
    dataloader: DataLoader,
    loss_fn: Callable,
    device: torch.device,
) -> Tuple[float, Dict[str, float]]:
    """Evaluate classifier on validation data for one epoch.

    Returns
    -------
    tuple
        (avg_loss, metrics_dict) where metrics_dict contains accuracy,
        balanced_accuracy, precision, recall, f1, auroc, and auprc.
    """
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds, all_targets, all_probs = [], [], []

    with torch.no_grad():
        for graph in dataloader:
            graph = graph.to(device)
            y_pred = model(graph.x, graph.edge_index, graph.batch)
            pred = y_pred.round()
            loss = loss_fn(y_pred, graph.prop)

            bs = graph.prop.size(0)
            total_loss += loss.item() * bs
            total_samples += bs
            all_probs.extend(y_pred.detach().cpu().numpy())
            all_preds.extend(pred.detach().cpu().numpy())
            all_targets.extend(graph.prop.cpu().numpy())

    avg_loss = total_loss / max(total_samples, 1)
    metrics = classification_metrics(
        np.array(all_targets), np.array(all_preds), np.array(all_probs)
    )
    return avg_loss, metrics


# ---------------------------------------------------------------------------
# GNN regressor (predictor)
# ---------------------------------------------------------------------------


def predictor_train_step(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: Callable,
    device: torch.device,
    scaler: Optional[StandardScaler] = None,
) -> Tuple[float, Dict[str, float]]:
    """Train predictor for one epoch.

    Returns
    -------
    tuple
        (avg_loss, metrics_dict) where metrics_dict contains mae, rmse,
        and r2 (computed on inverse-transformed values when *scaler* is
        provided).
    """
    model.train()
    total_loss = 0.0
    total_samples = 0
    all_preds, all_actuals = [], []

    for graph in dataloader:
        graph = graph.to(device)
        out = model(graph.x, graph.edge_index, graph.batch)
        loss = loss_fn(out, graph.norm_prop)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        bs = graph.norm_prop.size(0)
        total_loss += loss.item() * bs
        total_samples += bs
        all_preds.append(out.detach().cpu().numpy())
        all_actuals.append(graph.norm_prop.cpu().numpy())

    avg_loss = total_loss / max(total_samples, 1)
    preds = np.concatenate(all_preds)
    actuals = np.concatenate(all_actuals)

    if scaler is not None:
        preds = scaler.inverse_transform(preds)
        actuals = scaler.inverse_transform(actuals)

    metrics = regression_metrics(actuals, preds)
    return avg_loss, metrics


def predictor_val_step(
    model: nn.Module,
    dataloader: DataLoader,
    loss_fn: Callable,
    device: torch.device,
    scaler: Optional[StandardScaler] = None,
) -> Tuple[float, Dict[str, float]]:
    """Evaluate predictor on validation data for one epoch.

    When a ``scaler`` is provided, metrics are computed on
    inverse-transformed (original-scale) values.

    Returns
    -------
    tuple
        (avg_loss, metrics_dict) where metrics_dict contains mae, rmse,
        and r2.
    """
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds, all_actuals = [], []

    with torch.no_grad():
        for graph in dataloader:
            graph = graph.to(device)
            out = model(graph.x, graph.edge_index, graph.batch)
            loss = loss_fn(out, graph.norm_prop)
            bs = graph.norm_prop.size(0)
            total_loss += loss.item() * bs
            total_samples += bs
            all_preds.append(out.detach().cpu().numpy())
            all_actuals.append(graph.norm_prop.cpu().numpy())

    avg_loss = total_loss / max(total_samples, 1)
    preds = np.concatenate(all_preds)
    actuals = np.concatenate(all_actuals)

    if scaler is not None:
        preds = scaler.inverse_transform(preds)
        actuals = scaler.inverse_transform(actuals)

    metrics = regression_metrics(actuals, preds)
    return avg_loss, metrics


# ---------------------------------------------------------------------------
# Batch prediction utility
# ---------------------------------------------------------------------------


def predict_batch(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run model on all batches. Returns (predictions, actuals)."""
    model.eval()
    predictions, actuals = [], []

    with torch.no_grad():
        for graph in dataloader:
            graph = graph.to(device)
            pred = model(graph.x, graph.edge_index, graph.batch)
            actual = graph.norm_prop
            predictions.append(pred.cpu().numpy())
            actuals.append(actual.cpu().numpy())

    return np.concatenate(predictions), np.concatenate(actuals)
