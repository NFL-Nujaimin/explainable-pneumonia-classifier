"""ResNet-18"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import resnet18


def build_model(num_classes: int = 2, small_input: bool = True) -> nn.Module:
    m = resnet18(weights=None, num_classes=num_classes)
    if small_input:
        m.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)
        m.maxpool = nn.Identity()
    else:
        m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    return m


def load_model(path: str, device: str = "cpu") -> nn.Module:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    m = build_model(small_input=ckpt.get("small_input", True))
    m.load_state_dict(ckpt["state_dict"])
    return m.to(device).eval()
