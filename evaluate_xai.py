"""Compare Grad-CAM, Integrated Gradients and a random control"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from xpc.data import CLASSES, MEAN, STD, get_dataset
from xpc.explain import METHODS
from xpc.faithfulness import curve_auc, deletion_curve
from xpc.model import load_model


def bootstrap_ci(v: np.ndarray, n_boot: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/resnet18_pneumonia.pt")
    ap.add_argument("--n", type=int, default=300, help="number of test images (0 = all 624)")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=50)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    model = load_model(args.ckpt)
    test = get_dataset("test", ckpt["size"], args.data_root)
    idx = np.arange(len(test))
    if args.n and args.n < len(test):
        idx = np.random.default_rng(args.seed).choice(len(test), args.n, replace=False)
    dl = DataLoader(Subset(test, idx.tolist()), batch_size=args.batch_size, shuffle=False)

    curves = {m: [] for m in METHODS}
    for x, _ in dl:
        with torch.no_grad():
            target = model(x).argmax(1)
        for name, fn in METHODS.items():
            attr = fn(model, x, target)
            curves[name].append(deletion_curve(model, x, attr, target, steps=args.steps))
        print(f"{sum(len(c) for c in curves['Random'])} images done", flush=True)

    os.makedirs("results", exist_ok=True)
    summary = {}
    for name in METHODS:
        c = np.concatenate(curves[name])
        auc = curve_auc(c)
        lo, hi = bootstrap_ci(auc)
        summary[name] = {"deletion_auc_mean": float(auc.mean()), "ci95": [lo, hi],
                         "mean_curve": c.mean(0).tolist()}
        curves[name] = c
    ga, ia = curve_auc(curves["Grad-CAM"]), curve_auc(curves["Integrated Gradients"])
    summary["paired"] = {"n_images": int(len(ga)),
                         "gradcam_lower_auc_fraction": float((ga < ia).mean()),
                         "mean_diff_gradcam_minus_ig": float((ga - ia).mean()),
                         "ci95_diff": list(bootstrap_ci(ga - ia))}
    with open("results/xai_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    for name in METHODS:
        s = summary[name]
        print(f"{name:22s} deletion AUC {s['deletion_auc_mean']:.4f}  95% CI [{s['ci95'][0]:.4f}, {s['ci95'][1]:.4f}]")

    # --- Figure 1: deletion curves ---
    xs = np.linspace(0, 100, args.steps + 1)
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, color in zip(METHODS, ["#d62728", "#1f77b4", "#7f7f7f"]):
        ax.plot(xs, curves[name].mean(0), label=f"{name} (AUC {summary[name]['deletion_auc_mean']:.3f})",
                color=color, lw=2, ls="--" if name == "Random" else "-")
    ax.set_xlabel("% of pixels deleted (most important first)")
    ax.set_ylabel("P(predicted class)")
    ax.set_title(f"Deletion curves, {len(ga)} test images (lower = more faithful)")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig("results/deletion_curves.png", dpi=150); plt.close(fig)

    # --- Figure 2: example explanations ---
    save_examples(model, test, n=6, seed=args.seed)


def to_img(x: torch.Tensor) -> np.ndarray:
    return (x.squeeze().numpy() * STD + MEAN).clip(0, 1)


def save_examples(model, test, n=6, seed=0):
    rng = np.random.default_rng(seed + 1)
    labels = test.labels.squeeze()
    idx = np.concatenate([rng.choice(np.where(labels == c)[0], n // 2, replace=False) for c in (0, 1)])
    x = torch.stack([test[i][0] for i in idx])
    with torch.no_grad():
        p = torch.softmax(model(x), 1)
    target = p.argmax(1)
    gc = METHODS["Grad-CAM"](model, x, target)
    ig = METHODS["Integrated Gradients"](model, x, target)

    fig, axes = plt.subplots(3, len(idx), figsize=(2.1 * len(idx), 6.6))
    for j, i in enumerate(idx):
        img = to_img(x[j])
        axes[0, j].imshow(img, cmap="gray")
        axes[0, j].set_title(f"true: {CLASSES[labels[i]]}\npred: {CLASSES[target[j]]} ({p[j, target[j]]:.2f})", fontsize=8)
        axes[1, j].imshow(img, cmap="gray"); axes[1, j].imshow(gc[j], cmap="jet", alpha=0.45)
        v = ig[j].abs().quantile(0.99).item() or 1.0
        axes[2, j].imshow(img, cmap="gray"); axes[2, j].imshow(ig[j], cmap="bwr", vmin=-v, vmax=v, alpha=0.6)
    for a in axes.ravel():
        a.axis("off")
    axes[1, 0].text(-0.15, 0.5, "Grad-CAM", transform=axes[1, 0].transAxes, rotation=90, va="center", ha="right")
    axes[2, 0].text(-0.15, 0.5, "Integrated\nGradients", transform=axes[2, 0].transAxes, rotation=90, va="center", ha="right")
    fig.tight_layout(); fig.savefig("results/examples.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
