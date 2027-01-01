"""Datasets. Downloads go through scikit-learn's OpenML loader and are cached in data/."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_openml, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

FASHION_CLASSES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


def set_root(root) -> None:
    global ROOT, DATA_DIR, REPORT_DIR, FIGURE_DIR
    ROOT = Path(root)
    DATA_DIR, REPORT_DIR = ROOT / "data", ROOT / "reports"
    FIGURE_DIR = REPORT_DIR / "figures"


def tabular(name: str, seed: int = 42, test_size: float = 0.3):
    """Breast cancer (Wisconsin diagnostic) or Pima diabetes, split 70/30 and standardised on the train part."""
    if name == "breast":
        X, y = load_breast_cancer(return_X_y=True)
    elif name == "diabetes":
        d = fetch_openml("diabetes", version=1, as_frame=False, data_home=DATA_DIR / "openml", parser="auto")
        X, y = d.data.astype(float), (d.target == "tested_positive").astype(int)
    else:
        raise ValueError(f"unknown dataset {name!r}, use breast or diabetes")
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
    scaler = StandardScaler().fit(Xtr)
    return scaler.transform(Xtr), scaler.transform(Xte), ytr, yte


def fashion_mnist():
    """70,000 28x28 grey images in 10 classes. The first 60,000 are the official training set."""
    cache = DATA_DIR / "fashion_mnist.npz"
    if not cache.exists():
        d = fetch_openml("Fashion-MNIST", version=1, as_frame=False, data_home=DATA_DIR / "openml", parser="auto")
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, X=d.data.astype(np.uint8), y=d.target.astype(np.int64))
    z = np.load(cache)
    X, y = z["X"], z["y"]
    if not np.all(np.bincount(y[60000:], minlength=10) == 1000):
        warnings.warn(
            "The last 10,000 images are not 1,000 per class, so this may not be the official test split.", stacklevel=2
        )
    return X[:60000], X[60000:], y[:60000], y[60000:]


def stratified_subset(y: np.ndarray, n: int, seed: int = 42) -> np.ndarray:
    """Indices of n training images with the same class balance as the full set."""
    if n >= len(y):
        return np.arange(len(y))
    idx, _ = train_test_split(np.arange(len(y)), train_size=n, stratify=y, random_state=seed)
    return np.sort(idx)
