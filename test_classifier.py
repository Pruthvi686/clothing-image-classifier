import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

from model import CORRUPTIONS, SmallCNN, augment, grad_cam  # noqa: E402
from train import fit, predict  # noqa: E402


def toy(n=512):
    """Bright square on the left (class 0) or right (class 1)."""
    y = torch.arange(n) % 2
    x = torch.rand(n, 1, 28, 28) * 0.1
    x[y == 0, :, 10:18, 3:11] = 1
    x[y == 1, :, 6:22, 13:25] = 1
    return x, y


def test_damage_keeps_shape_and_range():
    x, _ = toy(8)
    for f in [*CORRUPTIONS.values(), augment]:
        out = f(x)
        assert out.shape == x.shape and 0 <= out.min() and out.max() <= 1


def test_model_learns_and_cam_points_at_the_object():
    torch.manual_seed(0)
    x, y = toy()
    model = fit(x, y, epochs=6, use_augment=False)
    assert (predict(model, x).argmax(1) == y).float().mean() > 0.95
    cam, target = grad_cam(model, x[1])
    assert cam.shape == (28, 28) and target == 1
    inside = cam[6:22, 13:25].mean()
    assert inside > cam[:, :8].mean()


def test_output_size():
    assert SmallCNN().eval()(torch.zeros(2, 1, 28, 28)).shape == (2, 10)
