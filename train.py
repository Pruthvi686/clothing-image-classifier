"""Train with and without augmentation, then test both on clean and damaged images."""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from model import CLASSES, CORRUPTIONS, SmallCNN, augment, grad_cam, load

HERE = Path(__file__).parent


def fit(x, y, epochs, use_augment, seed=0):
    torch.manual_seed(seed)
    model = SmallCNN()
    steps = epochs * (len(x) // 128)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-3, total_steps=steps)
    for epoch in range(epochs):
        model.train()
        for idx in torch.randperm(len(x)).split(128)[: len(x) // 128]:
            batch = augment(x[idx]) if use_augment else x[idx]
            loss = F.cross_entropy(model(batch), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            schedule.step()
        print(f"  epoch {epoch + 1}: last loss {loss.item():.3f}", flush=True)
    return model


@torch.no_grad()
def predict(model, x):
    model.eval()
    return torch.cat([model(b) for b in x.split(1000)])


def figure(model, x, y, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pred = predict(model, x).argmax(1)
    picks = [int(torch.where((y == c) & (pred == c))[0][0]) for c in (1, 5, 8)] + [int(i) for i in torch.where(pred != y)[0][:3]]
    fig, axes = plt.subplots(2, 6, figsize=(10, 3.9))
    for col, i in enumerate(picks):
        cam, _ = grad_cam(model, x[i])
        for row in (0, 1):
            axes[row, col].imshow(x[i, 0], cmap="gray")
            axes[row, col].axis("off")
        axes[1, col].imshow(cam, cmap="inferno", alpha=0.55)
        axes[0, col].set_title(f"{CLASSES[pred[i]]}" + ("" if pred[i] == y[i] else f"\n(really {CLASSES[y[i]]})"), fontsize=9)
    fig.suptitle("Top: image and prediction. Bottom: what the model looked at.", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", help="folder with the four Fashion-MNIST .gz files")
    parser.add_argument("--epochs", type=int, default=6)
    args = parser.parse_args()
    x, y = load(args.data, "train")
    x_test, y_test = load(args.data, "test")
    models = {}
    for name, use in [("plain", False), ("augmented", True)]:
        print(name)
        models[name] = fit(x, y, args.epochs, use)
    print(f"parameters: {sum(p.numel() for p in models['plain'].parameters()):,}")
    for test, damage in CORRUPTIONS.items():
        damaged = damage(x_test, torch.Generator().manual_seed(0))
        print(f"{test:8}", {n: f"{(predict(m, damaged).argmax(1) == y_test).float().mean():.1%}" for n, m in models.items()})
    pred = predict(models["augmented"], x_test).argmax(1)
    recall = {CLASSES[c]: round(float((pred[y_test == c] == c).float().mean()), 3) for c in range(10)}
    print("recall by class:", dict(sorted(recall.items(), key=lambda kv: kv[1])))
    torch.save(models["augmented"].state_dict(), HERE / "model.pt")
    figure(models["augmented"], x_test, y_test, HERE / "gradcam.png")
