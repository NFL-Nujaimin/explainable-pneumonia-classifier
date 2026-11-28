"""Deletion-curve faithfulness test (Petsiuk et al., RISE, BMVC 2018)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .data import BLACK


@torch.no_grad()
def deletion_curve(model: nn.Module, x: torch.Tensor, attr: torch.Tensor, target: torch.Tensor,
                   steps: int = 20, baseline: float = BLACK, tie_break_seed: int = 0) -> np.ndarray:
    n, _, h, w = x.shape
    flat = attr.reshape(n, -1).float()

    g = torch.Generator().manual_seed(tie_break_seed)
    flat = flat + 1e-9 * flat.abs().max() * torch.rand(flat.shape, generator=g)
    order = flat.argsort(dim=1, descending=True)

    total = h * w
    probs = np.zeros((n, steps + 1), dtype=np.float32)
    for i in range(steps + 1):
        k = round(total * i / steps)
        xi = x.clone().reshape(n, -1)
        if k > 0:
            xi.scatter_(1, order[:, :k], baseline)
        out = torch.softmax(model(xi.reshape_as(x)), dim=1)
        probs[:, i] = out.gather(1, target[:, None]).squeeze(1).cpu().numpy()
    return probs


def curve_auc(probs: np.ndarray) -> np.ndarray:
    """Trapezoidal area under each curve, with the x-axis scaled to [0, 1]."""
    xs = np.linspace(0, 1, probs.shape[1])
    return np.trapezoid(probs, xs, axis=1)
