"""Attribution methods via Captum"""

from __future__ import annotations

import torch
import torch.nn as nn
from captum.attr import IntegratedGradients, LayerAttribution, LayerGradCam

from .data import BLACK


def grad_cam(model: nn.Module, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    gc = LayerGradCam(model, model.layer4)
    a = gc.attribute(x, target=target, relu_attributions=True)
    a = LayerAttribution.interpolate(a, x.shape[-2:], interpolate_mode="bilinear")
    return a.squeeze(1).detach()


def integrated_gradients(model: nn.Module, x: torch.Tensor, target: torch.Tensor,
                         n_steps: int = 64, baseline: float = BLACK,
                         internal_batch_size: int = 256) -> torch.Tensor:
    ig = IntegratedGradients(model)
    base = torch.full_like(x, baseline)
    a = ig.attribute(x, baselines=base, target=target, n_steps=n_steps,
                     internal_batch_size=internal_batch_size)
    return a.squeeze(1).detach()


def random_attribution(model: nn.Module, x: torch.Tensor, target: torch.Tensor,
                       seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.rand(x.shape[0], *x.shape[-2:], generator=g)


METHODS = {
    "Grad-CAM": grad_cam,
    "Integrated Gradients": integrated_gradients,
    "Random": random_attribution,
}
