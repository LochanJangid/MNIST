import json
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.datasets import fetch_openml
from model import build_model


LAYERS = [784, 286, 120, 10]
WEIGHTS_PATH = "mnist_mlp_weights.pth" 
CONFIG_PATH = "model_config.json"
ITERS = 70000
BATCH_SIZE = 32
CKPT_EVERY = 20000 # Chakpoints on iteration


def load_data():
    """
        Load the dataset from sklearn.datasets.
        Normalize it and split into train, dev, test datasets.
    """
    mnist = fetch_openml("mnist_784", version=1)
    X, Y = mnist["data"], mnist["target"]

    Xtensor = torch.from_numpy(X.values.astype(np.float32) / 255.0)
    Ytensor = torch.from_numpy(Y.values.astype(np.int64))

    ns1 = int(0.8 * X.shape[0])
    ns2 = int(0.9 * X.shape[0])
    Xtr, Ytr = Xtensor[:ns1], Ytensor[:ns1]
    Xdev, Ydev = Xtensor[ns1:ns2], Ytensor[ns1:ns2]
    Xte, Yte = Xtensor[ns2:], Ytensor[ns2:]
    return Xtr, Ytr, Xdev, Ydev, Xte, Yte


def train(model, Xtr, Ytr):
    """
        Train model and save state into checkpoints for track the model.
    """
    for i in range(ITERS):
        # Contruct Batch
        batch = torch.randint(0, Xtr.shape[0], size=(BATCH_SIZE,))

        # Forward pass
        logits = model(Xtr[batch])
        loss = F.cross_entropy(logits, Ytr[batch])

        # Backward pass
        for p in model.parameters():
            p.grad = None
        loss.backward()

        # Update
        lr = 0.1 if i < ITERS // 2 else 0.01
        for p in model.parameters():
            p.data -= lr * p.grad

        # Save checkpoints
        if i % CKPT_EVERY == 0:
            torch.save(model.state_dict(), f"ckpts/ckpt_{i}.pth")
            print(f"iter {i:>7} | loss {loss.item():.4f}")

    return model


@torch.no_grad()
def evaluate(model, X, Y, name="dev"):
    """
        Evaluation of our model.
    """
    model.eval()
    logits = model(X)
    loss = F.cross_entropy(logits, Y)
    acc = (logits.argmax(1) == Y).float().mean()
    model.train()
    print(f"{name:>5} | loss {loss.item():.4f} | acc {acc.item():.4f}")


def main():
    Xtr, Ytr, Xdev, Ydev, Xte, Yte = load_data()

    model = build_model(LAYERS)
    model = train(model, Xtr, Ytr)

    evaluate(model, Xdev, Ydev, "dev")
    evaluate(model, Xte, Yte, "test")

    torch.save(model.state_dict(), WEIGHTS_PATH)
    with open(CONFIG_PATH, "w") as f:
        json.dump({"layers": LAYERS}, f)

    print(f"Saved weights -> {WEIGHTS_PATH}")
    print(f"Saved config  -> {CONFIG_PATH}")


if __name__ == "__main__":
    main()