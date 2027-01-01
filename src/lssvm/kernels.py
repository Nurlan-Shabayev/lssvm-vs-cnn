"""Kernel functions. RBF uses exp(-||x - z||^2 / sig2), so sig2 is the squared bandwidth."""

from __future__ import annotations

import numpy as np


def sq_dists(X: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Pairwise squared Euclidean distances, clipped at 0 against rounding."""
    xx = np.einsum("ij,ij->i", X, X)[:, None]
    zz = np.einsum("ij,ij->i", Z, Z)[None, :]
    return np.maximum(xx + zz - 2.0 * X @ Z.T, 0.0)


def rbf(X: np.ndarray, Z: np.ndarray, sig2: float) -> np.ndarray:
    return np.exp(-sq_dists(X, Z) / sig2)


def poly(X: np.ndarray, Z: np.ndarray, degree: int = 3, coef0: float = 1.0) -> np.ndarray:
    return (X @ Z.T + coef0) ** degree


def linear(X: np.ndarray, Z: np.ndarray) -> np.ndarray:
    return X @ Z.T


def kernel(
    X: np.ndarray, Z: np.ndarray, name: str, sig2: float = 1.0, degree: int = 3, coef0: float = 1.0
) -> np.ndarray:
    if name == "rbf":
        return rbf(X, Z, sig2)
    if name == "poly":
        return poly(X, Z, degree, coef0)
    if name == "linear":
        return linear(X, Z)
    raise ValueError(f"unknown kernel {name!r}, use rbf, poly or linear")


def median_sig2(X: np.ndarray, n: int = 1000, seed: int = 0) -> float:
    """A starting bandwidth: the median squared distance between points."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(n, len(X)), replace=False)
    d = sq_dists(X[idx], X[idx])
    return float(np.median(d[np.triu_indices_from(d, k=1)]))
