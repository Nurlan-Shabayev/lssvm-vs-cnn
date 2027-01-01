"""Fixed-size LS-SVM: an LS-SVM that scales to tens of thousands of points.

A full LS-SVM needs the n x n kernel matrix, which for 60,000 images is 29 GB.
Fixed-size LS-SVM instead:

1. picks M "prototype" points (M << n) whose kernel matrix has maximal
   quadratic Renyi entropy, so they cover the data well,
2. builds the Nystrom feature map phi(x) = Lambda^-1/2 U^T k(x, prototypes),
   an M-dimensional approximation of the RBF feature space,
3. solves the same regularised least-squares problem in that space (the primal),
   which costs O(n M^2) and never forms an n x n matrix.

With M = n and all points as prototypes it gives the same answer as the full
LS-SVM, which the tests check.
"""

from __future__ import annotations

import time

import numpy as np
from scipy.linalg import solve

from lssvm.kernels import rbf
from lssvm.model import one_vs_rest


def renyi_entropy(K: np.ndarray) -> float:
    """Quadratic Renyi entropy estimate from a kernel matrix: -log(mean of K)."""
    return float(-np.log(K.mean()))


def entropy_subset(
    X: np.ndarray, m: int, sig2: float, iters: int | None = None, seed: int = 0, pool: int | None = None
) -> np.ndarray:
    """Indices of m points chosen by swaps that increase the Renyi entropy.

    Each step proposes replacing one random prototype with one random point and
    keeps the swap if the entropy goes up. Only the sum of the kernel matrix is
    needed, and a swap changes one row and column, so a step costs O(m d).
    Candidates come from a random pool (default 10 m points) to keep it fast.
    """
    rng = np.random.default_rng(seed)
    n = len(X)
    if m >= n:
        return np.arange(n)
    pool_idx = rng.choice(n, size=min(n, pool or 10 * m), replace=False)
    chosen = rng.choice(pool_idx, size=m, replace=False)
    in_set = np.zeros(n, dtype=bool)
    in_set[chosen] = True
    Xs = X[chosen].astype(np.float64)
    K = rbf(Xs, Xs, sig2)
    rows = K.sum(axis=1)
    total = rows.sum()
    for _ in range(iters or 10 * m):
        r = rng.integers(m)
        c = pool_idx[rng.integers(len(pool_idx))]
        if in_set[c]:
            continue
        kc = rbf(X[c : c + 1].astype(np.float64), Xs, sig2)[0]
        kc[r] = 1.0  # k(c, c), it replaces position r
        new_total = total - 2 * rows[r] + K[r, r] + 2 * (kc.sum() - kc[r]) + 1.0
        if new_total < total:  # smaller mean kernel value = higher entropy
            rows += kc - K[r]
            rows[r] = kc.sum()
            K[r, :] = K[:, r] = kc
            in_set[chosen[r]], in_set[c] = False, True
            chosen[r], Xs[r] = c, X[c]
            total = new_total
    return chosen


class FixedSizeLSSVM:
    def __init__(
        self,
        m: int = 2000,
        gamma: float = 10.0,
        sig2: float = 1.0,
        selection: str = "entropy",
        iters: int | None = None,
        batch: int = 4096,
        seed: int = 0,
    ):
        self.m, self.gamma, self.sig2, self.selection = m, gamma, sig2, selection
        self.iters, self.batch, self.seed = iters, batch, seed

    def _features(self, X: np.ndarray) -> np.ndarray:
        return rbf(np.asarray(X, dtype=np.float64), self.prototypes_, self.sig2) @ self.proj_

    def fit(self, X: np.ndarray, y: np.ndarray) -> FixedSizeLSSVM:
        t0 = time.perf_counter()
        self.classes_ = np.unique(y)
        Y = one_vs_rest(np.asarray(y), self.classes_)
        if self.selection == "entropy":
            idx = entropy_subset(X, self.m, self.sig2, self.iters, self.seed)
        elif self.selection == "random":
            idx = np.random.default_rng(self.seed).choice(len(X), size=min(self.m, len(X)), replace=False)
        else:
            raise ValueError("selection must be entropy or random")
        self.selection_seconds_ = time.perf_counter() - t0
        self.prototypes_ = np.asarray(X[idx], dtype=np.float64)

        # Nystrom map from the eigen-decomposition of the prototype kernel matrix
        lam, U = np.linalg.eigh(rbf(self.prototypes_, self.prototypes_, self.sig2))
        keep = lam > lam.max() * 1e-10
        self.proj_ = U[:, keep] / np.sqrt(lam[keep])
        d = self.proj_.shape[1]

        # Normal equations with an unpenalised bias: [P'P + I/gamma, P'1; 1'P, n] [w; b] = [P'Y; 1'Y]
        G = np.zeros((d + 1, d + 1))
        R = np.zeros((d + 1, Y.shape[1]))
        for i in range(0, len(X), self.batch):
            P = self._features(X[i : i + self.batch])
            P1 = np.hstack([P, np.ones((len(P), 1))])
            G += P1.T @ P1
            R += P1.T @ Y[i : i + self.batch]
        G[np.arange(d), np.arange(d)] += 1.0 / self.gamma
        W = solve(G, R, assume_a="sym")
        self.w_, self.b_ = W[:-1], W[-1]
        # Prediction only needs k(x, prototypes) @ (projection @ w), so fold the two together
        self.coef_ = self.proj_ @ self.w_
        self.fit_seconds_ = time.perf_counter() - t0
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        out = np.empty((len(X), self.coef_.shape[1]))
        for i in range(0, len(X), self.batch):
            k = rbf(np.asarray(X[i : i + self.batch], dtype=np.float64), self.prototypes_, self.sig2)
            out[i : i + self.batch] = k @ self.coef_ + self.b_
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        s = self.decision_function(X)
        if s.shape[1] == 1:
            return np.where(s[:, 0] >= 0, self.classes_[1], self.classes_[0])
        return self.classes_[s.argmax(1)]

    def size_bytes(self) -> int:
        """What has to be stored to predict: prototypes, folded weights and bias, as float32."""
        return 4 * (self.prototypes_.size + self.coef_.size + self.b_.size)
