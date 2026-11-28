"""Fast checks that run without the dataset: python -m pytest -q"""
import torch

from xpc.explain import METHODS
from xpc.faithfulness import curve_auc, deletion_curve
from xpc.model import build_model


def test_pipeline_shapes():
    torch.manual_seed(0)
    model = build_model().eval()
    x = torch.randn(4, 1, 64, 64)
    target = model(x).argmax(1)
    for name, fn in METHODS.items():
        a = fn(model, x, target)
        assert a.shape == (4, 64, 64), name
        c = deletion_curve(model, x, a, target, steps=5)
        assert c.shape == (4, 6)
        assert ((c >= 0) & (c <= 1)).all()
        assert curve_auc(c).shape == (4,)


def test_full_deletion_is_baseline():
    """After deleting 100% of pixels every method sees the same all-black image."""
    model = build_model().eval()
    x = torch.randn(2, 1, 64, 64)
    t = torch.tensor([0, 1])
    c1 = deletion_curve(model, x, METHODS["Random"](model, x, t), t, steps=4)
    c2 = deletion_curve(model, x, METHODS["Grad-CAM"](model, x, t), t, steps=4)
    assert torch.allclose(torch.tensor(c1[:, -1]), torch.tensor(c2[:, -1]), atol=1e-5)
