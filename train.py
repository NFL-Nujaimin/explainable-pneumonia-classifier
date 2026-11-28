"""Train ResNet-18 on PneumoniaMNIST"""

from __future__ import annotations

import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn

from xpc.data import get_loaders
from xpc.metrics import predict, summarize
from xpc.model import build_model


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=64, choices=[28, 64, 128, 224])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--out", default="checkpoints/resnet18_pneumonia.pt")
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    small = args.size <= 64
    train_dl, val_dl, test_dl = get_loaders(args.size, args.batch_size, args.data_root)

    model = build_model(small_input=small).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    best_auc, history = -1.0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.squeeze(1).long().to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            running += loss.item() * len(x)
        sched.step()

        val = summarize(*predict(model, val_dl, device))
        train_loss = running / len(train_dl.sampler)
        history.append({"epoch": epoch, "train_loss": train_loss, **{f"val_{k}": v for k, v in val.items() if k != "confusion_matrix"}})
        flag = ""
        if val["auc"] > best_auc:
            best_auc = val["auc"]
            torch.save({"state_dict": model.state_dict(), "small_input": small, "size": args.size,
                        "epoch": epoch, "val_auc": best_auc}, args.out)
            flag = "  <- best"
        print(f"epoch {epoch:2d}  loss {train_loss:.4f}  val AUC {val['auc']:.4f}  "
              f"val bal-acc {val['balanced_accuracy']:.4f}  {time.time() - t0:.0f}s{flag}", flush=True)

    ckpt = torch.load(args.out, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    test = summarize(*predict(model, test_dl, device))
    print("test:", json.dumps(test, indent=2))

    os.makedirs("results", exist_ok=True)
    with open("results/metrics.json", "w") as f:
        json.dump({"config": vars(args), "best_epoch": ckpt["epoch"], "best_val_auc": best_auc,
                   "test": test, "history": history}, f, indent=2)


if __name__ == "__main__":
    main()
