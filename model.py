"""A small CNN, image corruptions, and Grad-CAM."""
import gzip
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

CLASSES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Boot"]


def load(folder, split):
    """Read the original Fashion-MNIST files. Returns images in 0..1 and labels."""
    prefix = "train" if split == "train" else "t10k"
    with gzip.open(Path(folder) / f"{prefix}-images-idx3-ubyte.gz") as f:
        x = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 1, 28, 28)
    with gzip.open(Path(folder) / f"{prefix}-labels-idx1-ubyte.gz") as f:
        y = np.frombuffer(f.read(), np.uint8, offset=8)
    return torch.from_numpy(x.copy()).float() / 255, torch.from_numpy(y.copy()).long()


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU())
        self.features = nn.Sequential(block(1, 24), nn.MaxPool2d(2), block(24, 48), nn.MaxPool2d(2), block(48, 96))
        self.head = nn.Linear(96, 10)

    def forward(self, x):
        return self.head(F.dropout(self.features(x).mean((2, 3)), 0.1, self.training))


def noise(x, g=None):
    return (x + 0.2 * torch.randn(x.shape, generator=g)).clamp(0, 1)


def dark(x, g=None):
    return x * 0.4


def shift(x, g=None):
    """Move every image by up to 4 pixels, filling with black."""
    dx, dy = torch.randint(-4, 5, (2, len(x)), generator=g)
    theta = torch.zeros(len(x), 2, 3)
    theta[:, 0, 0] = theta[:, 1, 1] = 1
    theta[:, 0, 2], theta[:, 1, 2] = dx / 14, dy / 14
    return F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), align_corners=False)


CORRUPTIONS = {"clean": lambda x, g=None: x, "noise": noise, "dark": dark, "shifted": shift}


def augment(x):
    """Milder, random versions of real-world problems, applied while training."""
    x = shift(x)
    x = x * torch.empty(len(x), 1, 1, 1).uniform_(0.5, 1.2)
    return (x + torch.rand(len(x), 1, 1, 1) * 0.15 * torch.randn_like(x)).clamp(0, 1)


def grad_cam(model, image, target=None):
    """Which parts of the image pushed the score of `target` up? Returns a 28x28 map in 0..1."""
    model.eval()
    maps = model.features(image[None]).detach().requires_grad_()
    scores = model.head(maps.mean((2, 3)))
    target = int(scores.argmax()) if target is None else target
    grad, = torch.autograd.grad(scores[0, target], maps)
    cam = F.relu((grad.mean((2, 3), keepdim=True) * maps).sum(1, keepdim=True))
    cam = F.interpolate(cam, (28, 28), mode="bilinear", align_corners=False)[0, 0].detach()
    return cam / cam.max().clamp(min=1e-8), target
