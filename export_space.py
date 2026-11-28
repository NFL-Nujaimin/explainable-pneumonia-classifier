"""Build the static Hugging Face Space in ./space (runs fully in the visitor's browser).

    python export_space.py

1. Exports the model to ONNX with two outputs: class logits and the Grad-CAM map
   of both classes. For this architecture (layer4 -> global average pool -> linear),
   Grad-CAM can be computed without gradients: the gradient of logit c with respect
   to feature map A_k is w_ck / (H*W) everywhere, so Grad-CAM_c = ReLU(sum_k w_ck A_k)
   up to a positive constant. We check this against Captum below.
2. Integrated Gradients needs real gradients, which ONNX Runtime Web cannot provide,
   so IG overlays are pre-computed for the example images in space/examples.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from xpc.data import CLASSES, MEAN, STD
from xpc.explain import grad_cam, integrated_gradients
from xpc.model import load_model

CKPT = "checkpoints/resnet18_pneumonia.pt"
OUT = "space"


class LogitsAndCam(nn.Module):
    def __init__(self, m: nn.Module, size: int):
        super().__init__()
        self.m, self.size = m, size

    def forward(self, x):
        m = self.m
        a = m.relu(m.bn1(m.conv1(x)))
        a = m.layer4(m.layer3(m.layer2(m.layer1(m.maxpool(a)))))      # (N, 512, h, w)
        logits = m.fc(torch.flatten(m.avgpool(a), 1))
        cam = torch.einsum("ck,nkhw->nchw", m.fc.weight, a) / (a.shape[-1] * a.shape[-2])
        cam = F.interpolate(F.relu(cam), size=(self.size, self.size), mode="bilinear", align_corners=False)
        return logits, cam


def to_tensor(path: str, size: int) -> torch.Tensor:
    img = Image.open(path).convert("L").resize((size, size), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)
    return ((x - MEAN) / STD)[None, None]


def ig_overlay(gray: np.ndarray, heat: np.ndarray, out: int = 256) -> Image.Image:
    import matplotlib
    v = np.quantile(np.abs(heat), 0.99) or 1.0
    h = (heat / v).clip(-1, 1) * 0.5 + 0.5
    alpha = np.abs(heat / v).clip(0, 1)[..., None] * 0.8
    color = matplotlib.colormaps["bwr"](h)[..., :3]
    mix = (1 - alpha) * np.repeat(gray[..., None], 3, axis=2) + alpha * color
    return Image.fromarray((mix * 255).astype(np.uint8)).resize((out, out), Image.NEAREST)


def main():
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=True)
    size = ckpt["size"]
    model = load_model(CKPT)
    wrapped = LogitsAndCam(model, size).eval()

    # --- check the gradient-free Grad-CAM against Captum on the examples ---
    paths = sorted(glob.glob(os.path.join(OUT, "examples", "*.png")))
    x = torch.cat([to_tensor(p, size) for p in paths])
    with torch.no_grad():
        logits, cam = wrapped(x)
    target = logits.argmax(1)
    ref = grad_cam(model, x, target)
    mine = cam[torch.arange(len(x)), target]
    corr = [np.corrcoef(r.flatten(), c.flatten())[0, 1] for r, c in zip(ref.numpy(), mine.numpy())]
    print("Grad-CAM vs Captum, correlation per image:", np.round(corr, 6))
    assert min(corr) > 0.9999, "gradient-free Grad-CAM does not match Captum"

    # --- ONNX export ---
    torch.onnx.export(wrapped, torch.zeros(1, 1, size, size), os.path.join(OUT, "model.onnx"),
                      input_names=["image"], output_names=["logits", "cam"], opset_version=17,
                      dynamo=False)
    import onnxruntime as ort
    sess = ort.InferenceSession(os.path.join(OUT, "model.onnx"))
    o_logits, o_cam = sess.run(None, {"image": x[:1].numpy()})
    assert np.allclose(o_logits, logits[:1].numpy(), atol=1e-4) and np.allclose(o_cam, cam[:1].numpy(), atol=1e-4)
    print("ONNX output matches PyTorch")

    # --- pre-computed Integrated Gradients for the examples ---
    os.makedirs(os.path.join(OUT, "ig"), exist_ok=True)
    ig = integrated_gradients(model, x, target, n_steps=64)
    meta = []
    for i, p in enumerate(paths):
        name = os.path.basename(p)
        gray = (x[i, 0].numpy() * STD + MEAN).clip(0, 1)
        ig_overlay(gray, ig[i].numpy()).save(os.path.join(OUT, "ig", name))
        meta.append({"file": name, "true": name.split("_")[0],
                     "pred": CLASSES[int(target[i])]})
    json.dump({"size": size, "mean": MEAN, "std": STD, "classes": CLASSES, "examples": meta},
              open(os.path.join(OUT, "config.json"), "w"), indent=1)
    print(f"Space ready in ./{OUT}")


if __name__ == "__main__":
    main()
