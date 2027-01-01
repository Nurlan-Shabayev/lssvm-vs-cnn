"""A small CNN for 28 x 28 grey images, in PyTorch. Uses the GPU if there is one."""

from __future__ import annotations

import copy
import time

import numpy as np
import torch
from torch import nn


class SmallCNN(nn.Module):
    """Two conv blocks (32 and 64 channels) and one hidden layer. About 0.4 M parameters."""

    def __init__(self, n_classes: int = 10):
        super().__init__()

        def block(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=1),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.Conv2d(c_out, c_out, 3, padding=1),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(1, 32), block(32, 64))
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))


def device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_tensor(X: np.ndarray) -> torch.Tensor:
    """uint8 or float pixels in [0, 255] or [0, 1] -> float tensor (n, 1, 28, 28) in [0, 1]."""
    X = np.asarray(X, dtype=np.float32)
    if X.max() > 1.5:
        X = X / 255.0
    return torch.from_numpy(X.reshape(-1, 1, 28, 28))


def train(
    X: np.ndarray,
    y: np.ndarray,
    Xval: np.ndarray,
    yval: np.ndarray,
    epochs: int = 15,
    batch: int = 128,
    lr: float = 2e-3,
    seed: int = 0,
    dev: str | None = None,
    verbose: bool = True,
):
    """Train with AdamW and a one-cycle schedule, keep the epoch with the best validation accuracy."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    d = device(dev)
    model = SmallCNN(int(max(y.max(), yval.max())) + 1).to(d)
    Xt, yt = to_tensor(X), torch.as_tensor(y, dtype=torch.long)
    Xv = to_tensor(Xval).to(d)
    yv = torch.as_tensor(yval, dtype=torch.long).to(d)
    steps = epochs * int(np.ceil(len(X) / batch))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    loss_fn = nn.CrossEntropyLoss()
    best, best_state, history = -1.0, None, []
    t0 = time.perf_counter()
    gen = torch.Generator().manual_seed(seed)
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(Xt), generator=gen)
        for i in range(0, len(Xt), batch):
            idx = order[i : i + batch]
            xb, yb = Xt[idx].to(d, non_blocking=True), yt[idx].to(d, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            sched.step()
        acc = float((predict_logits(model, Xv).argmax(1) == yv).float().mean())
        history.append({"epoch": epoch + 1, "loss": float(loss.detach()), "val_accuracy": acc})
        if acc > best:
            best, best_state = acc, copy.deepcopy(model.state_dict())
        if verbose:
            print(f"    epoch {epoch + 1:2d}/{epochs}  loss {history[-1]['loss']:.3f}  val acc {acc:.4f}")
    if d.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - t0
    model.load_state_dict(best_state)
    return model, history, seconds


@torch.no_grad()
def predict_logits(model: nn.Module, X, batch: int = 2048) -> torch.Tensor:
    model.eval()
    d = next(model.parameters()).device
    X = X if isinstance(X, torch.Tensor) else to_tensor(X)
    return torch.cat([model(X[i : i + batch].to(d)) for i in range(0, len(X), batch)])


def predict(model: nn.Module, X) -> np.ndarray:
    return predict_logits(model, X).argmax(1).cpu().numpy()


def size_bytes(model: nn.Module) -> int:
    return 4 * sum(p.numel() for p in model.parameters())
