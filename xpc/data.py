"""Data loading for PneumoniaMNIST"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms

CLASSES = ["normal", "pneumonia"]
MEAN, STD = 0.5, 0.5
BLACK = (0.0 - MEAN) / STD


def build_transforms(train: bool) -> transforms.Compose:
    ops = []
    if train:
        ops += [transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05))]
    ops += [transforms.ToTensor(), transforms.Normalize([MEAN], [STD])]
    return transforms.Compose(ops)


def get_dataset(split: str, size: int = 64, root: str = "data", train_aug: bool | None = None):
    from medmnist import PneumoniaMNIST

    import os

    aug = (split == "train") if train_aug is None else train_aug
    fname = "pneumoniamnist.npz" if size == 28 else f"pneumoniamnist_{size}.npz"
    download = not os.path.exists(os.path.join(root, fname))
    return PneumoniaMNIST(split=split, size=size, root=root, download=download,
                          transform=build_transforms(aug), as_rgb=False)


def get_loaders(size: int = 64, batch_size: int = 128, root: str = "data",
                balanced: bool = True, num_workers: int = 2):
    """Return train/val/test loaders.

    The training set is imbalanced (about 1 normal : 2.9 pneumonia). With
    ``balanced=True`` we oversample the minority class so each batch is roughly 50/50.
    """
    import os
    os.makedirs(root, exist_ok=True)
    train = get_dataset("train", size, root)
    val = get_dataset("val", size, root)
    test = get_dataset("test", size, root)

    if balanced:
        labels = train.labels.squeeze()
        counts = np.bincount(labels)
        weights = 1.0 / counts[labels]
        sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double),
                                        num_samples=len(labels), replacement=True)
        train_loader = DataLoader(train, batch_size=batch_size, sampler=sampler, num_workers=num_workers)
    else:
        train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=num_workers)

    kw = dict(batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, DataLoader(val, **kw), DataLoader(test, **kw)
