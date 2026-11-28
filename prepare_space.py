"""Assemble the Hugging Face Space in ./app"""

import os
import shutil

import numpy as np
from PIL import Image

from xpc.data import CLASSES

CKPT = "checkpoints/resnet18_pneumonia.pt"


def main(data_root="data", size=64, per_class=3, seed=7):
    shutil.copy(CKPT, "app/resnet18_pneumonia.pt")
    shutil.rmtree("app/xpc", ignore_errors=True)
    shutil.copytree("xpc", "app/xpc", ignore=shutil.ignore_patterns("__pycache__"))

    d = np.load(os.path.join(data_root, f"pneumoniamnist_{size}.npz"))
    imgs, labels = d["test_images"], d["test_labels"].squeeze()
    os.makedirs("app/examples", exist_ok=True)
    rng = np.random.default_rng(seed)
    for c, name in enumerate(CLASSES):
        for k, i in enumerate(rng.choice(np.where(labels == c)[0], per_class, replace=False)):
            Image.fromarray(imgs[i]).save(f"app/examples/{name}_{k + 1}.png")
    print("Space ready in ./app")


if __name__ == "__main__":
    main()
