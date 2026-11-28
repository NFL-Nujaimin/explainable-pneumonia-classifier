"""Classification metrics"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, roc_auc_score


@torch.no_grad()
def predict(model, loader, device="cpu"):
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        p = torch.softmax(model(x.to(device)), dim=1)[:, 1]
        probs.append(p.cpu())
        labels.append(y.squeeze(1))
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def summarize(p_pneumonia: np.ndarray, labels: np.ndarray, threshold: float = 0.5) -> dict:
    pred = (p_pneumonia >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn)
    spec = tn / (tn + fp)
    return {
        "auc": float(roc_auc_score(labels, p_pneumonia)),
        "accuracy": float((tp + tn) / len(labels)),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "balanced_accuracy": float((sens + spec) / 2),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
