"""Deletion / insertion perturbation curves (AOPC-style)."""
from __future__ import annotations
import hashlib
import numpy as np
import torch
from scipy.ndimage import zoom

from . import config
from .model import infer


def _order(map2d: np.ndarray, target_size: int) -> tuple[np.ndarray, str]:
    """Resize a map to the input grid and return descending-rank pixel order."""
    g = zoom(map2d, (target_size / map2d.shape[0], target_size / map2d.shape[1]), order=1)
    order = np.argsort(-g.ravel(), kind="stable")
    oh = hashlib.sha256(order.astype("<i8").tobytes()).hexdigest()
    return order, oh


def perturbation_curve(model: torch.nn.Module, x: torch.Tensor, map2d: np.ndarray,
                       device: torch.device, steps: int = config.PERTURB_STEPS) -> list[dict]:
    """Deletion/insertion probabilities at fractions 0..1 (inclusive).

    `x` is the normalized input tensor of shape (1, 3, H, W).
    """
    order, oh = _order(map2d, x.shape[-1])
    n_pix = x.shape[-1] * x.shape[-2]
    baseline = torch.zeros_like(x)
    x_flat = x.reshape(1, 3, -1)
    base_flat = baseline.reshape(1, 3, -1)
    rows = []
    for k in range(steps):
        frac = k / (steps - 1)
        idx = torch.as_tensor(order[: round(frac * n_pix)].copy(), device=device)
        deletion = x_flat.clone()
        insertion = base_flat.clone()
        deletion[:, :, idx] = 0.0
        insertion[:, :, idx] = x_flat[:, :, idx]
        p = infer(model, torch.cat([deletion.reshape_as(x), insertion.reshape_as(x)]))
        rows.append({"fraction": frac, "deletion_probability": float(p[0]),
                     "insertion_probability": float(p[1]), "ordering_hash": oh})
    return rows
