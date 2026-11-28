"""Gradio demo: pneumonia prediction with Grad-CAM and Integrated Gradients side by side"""
from __future__ import annotations

import glob
import os

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import numpy as np
import torch
from PIL import Image

from xpc.data import CLASSES, MEAN, STD
from xpc.explain import grad_cam, integrated_gradients
from xpc.model import load_model

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(HERE, "resnet18_pneumonia.pt")
ckpt = torch.load(CKPT, map_location="cpu", weights_only=True)
SIZE = ckpt["size"]
model = load_model(CKPT)


def preprocess(img: Image.Image) -> torch.Tensor:
    img = img.convert("L").resize((SIZE, SIZE), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)
    return ((x - MEAN) / STD)[None, None]


def overlay(gray: np.ndarray, heat: np.ndarray, cmap: str, signed: bool, out: int = 256) -> Image.Image:
    if signed:
        v = np.quantile(np.abs(heat), 0.99) or 1.0
        h = (heat / v).clip(-1, 1) * 0.5 + 0.5
        alpha = np.abs(heat / v).clip(0, 1)[..., None] * 0.8
    else:
        h = heat / (heat.max() or 1.0)
        alpha = np.full(heat.shape + (1,), 0.45)
    color = matplotlib.colormaps[cmap](h)[..., :3]
    base = np.repeat(gray[..., None], 3, axis=2)
    mix = (1 - alpha) * base + alpha * color
    return Image.fromarray((mix * 255).astype(np.uint8)).resize((out, out), Image.NEAREST)


def explain(img: Image.Image, ig_steps: int):
    if img is None:
        return None, None, None
    x = preprocess(img)
    with torch.no_grad():
        p = torch.softmax(model(x), 1)[0]
    target = p.argmax().view(1)
    gc = grad_cam(model, x, target)[0].numpy()
    ig = integrated_gradients(model, x, target, n_steps=int(ig_steps))[0].numpy()
    gray = (x[0, 0].numpy() * STD + MEAN).clip(0, 1)
    label = {c: float(p[i]) for i, c in enumerate(CLASSES)}
    return label, overlay(gray, gc, "jet", signed=False), overlay(gray, ig, "bwr", signed=True)


examples = [[p, 64] for p in sorted(glob.glob(os.path.join(HERE, "examples", "*.png")))]

with gr.Blocks(title="Explainable Pneumonia Classifier") as demo:
    gr.Markdown(
        "# Explainable Pneumonia Classifier\n"
        "ResNet-18 trained on [PneumoniaMNIST](https://medmnist.com/) (pediatric chest X-rays). "
        "The two maps show **where** the model looked for the predicted class: "
        "**Grad-CAM** (coarse, from the last conv block) and **Integrated Gradients** "
        "(pixel level; red supports the prediction, blue argues against it).\n\n"
        "**Research demo only. Not a medical device and not for clinical use.** "
        "Code: [github.com/NFL-Nujaimin/explainable-pneumonia-classifier]"
        "(https://github.com/NFL-Nujaimin/explainable-pneumonia-classifier)"
    )
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="pil", label="Chest X-ray", image_mode="L")
            steps = gr.Slider(16, 128, value=64, step=16, label="Integrated Gradients steps")
            btn = gr.Button("Explain", variant="primary")
        out_label = gr.Label(num_top_classes=2, label="Prediction")
    with gr.Row():
        out_gc = gr.Image(label="Grad-CAM")
        out_ig = gr.Image(label="Integrated Gradients")
    btn.click(explain, [inp, steps], [out_label, out_gc, out_ig])
    if examples:
        gr.Examples(examples, [inp, steps], [out_label, out_gc, out_ig], fn=explain, cache_examples=False)

if __name__ == "__main__":
    demo.launch()
