# Clothing image classifier

A small PyTorch network that recognizes 10 types of clothing, tested on clean **and damaged** photos, with a view of what it looks at.

**Main finding:** the model with the best score on clean photos nearly stopped working when the photos were noisy.

| Test photos | Plain training | With augmentation |
|---|---|---|
| Clean | **90.6%** | 87.3% |
| Noisy | 24.9% | **82.4%** |
| Dark | 80.1% | **84.6%** |
| Shifted up to 4 pixels | 81.7% | **86.0%** |

Accuracy on 10,000 test photos. Both models have 53,362 parameters and trained for 6 epochs from the same starting point. Augmentation means training on slightly noisy, darker and shifted copies. It costs 3.3 points on clean photos and makes the model far more reliable on imperfect ones.

![Predictions and Grad-CAM heatmaps](gradcam.png)

The heatmaps use Grad-CAM, written from scratch in `model.py`. The three columns on the right are mistakes.

## Weak spots

Shirts are the hardest class: the augmented model finds only 58% of them. Shirts, T-shirts, pullovers and coats look alike in 28x28 grayscale photos. Sandals (98%), bags and trousers are easy.

The damage in the test is the same kind used in training, so other problems, such as blur, could still break the model. Each model was trained once; repeating with different random seeds would show how much the numbers vary.

## Run it

```bash
git clone https://github.com/zalandoresearch/fashion-mnist
pip install -r requirements.txt
python train.py fashion-mnist/data/fashion     # about 6 minutes on 2 CPU cores
```

`pip install pytest`, then `pytest`, runs the tests without the dataset.

Data: [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) by Zalando Research, 70,000 real product photos, MIT license. The 60,000 training photos and 10,000 test photos are kept separate.
