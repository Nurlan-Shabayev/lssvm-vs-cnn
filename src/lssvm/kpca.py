"""Kernel PCA and image reconstruction ("pre-images"), implemented with NumPy.

Kernel PCA finds the main directions of variation in the RBF feature space.
Keeping only the first q directions and mapping back removes what does not fit
the learned patterns, which for a noisy image is mostly the noise.

Mapping back is the hard part: the projection lives in feature space, so we
look for an image z whose feature vector is closest to it. For the RBF kernel
this has a fixed-point solution:

    z <- sum_i g_i k(z, x_i) x_i / sum_i g_i k(z, x_i)

where g are the projection's weights on the training images (see _weights).
"""

from __future__ import annotations

import numpy as np

from lssvm.kernels import rbf


def pca_denoise(Xfit: np.ndarray, Z: np.ndarray, q: int) -> np.ndarray:
    """Ordinary PCA: project onto the first q principal directions and back."""
    mean = Xfit.mean(0)
    _, _, Vt = np.linalg.svd(Xfit - mean, full_matrices=False)
    V = Vt[:q].T
    return (Z - mean) @ V @ V.T + mean


class KernelPCA:
    def __init__(self, n_components: int = 64, sig2: float = 1.0):
        self.q, self.sig2 = n_components, sig2

    def fit(self, X: np.ndarray) -> KernelPCA:
        X = np.asarray(X, dtype=np.float64)
        n = len(X)
        K = rbf(X, X, self.sig2)
        self.K_col_mean_ = K.mean(0)
        self.K_mean_ = K.mean()
        Kc = K - self.K_col_mean_[None, :] - self.K_col_mean_[:, None] + self.K_mean_
        lam, U = np.linalg.eigh(Kc)
        order = np.argsort(lam)[::-1][: self.q]
        lam, U = lam[order], U[:, order]
        keep = lam > 1e-12
        self.lambdas_ = lam[keep]
        self.alphas_ = U[:, keep] / np.sqrt(lam[keep])  # so each feature-space direction has length 1
        self.X_, self.n_ = X, n
        return self

    def _centered_kernel(self, Z: np.ndarray) -> np.ndarray:
        Kt = rbf(np.asarray(Z, dtype=np.float64), self.X_, self.sig2)
        return Kt - Kt.mean(1, keepdims=True) - self.K_col_mean_[None, :] + self.K_mean_

    def transform(self, Z: np.ndarray) -> np.ndarray:
        """Coordinates of Z on the kernel principal directions."""
        return self._centered_kernel(Z) @ self.alphas_

    def _weights(self, Z: np.ndarray, q: int | None = None) -> np.ndarray:
        """Weights g_i of the projection P phi(z) = sum_i g_i phi(x_i), including the mean."""
        A = self.alphas_[:, :q] if q else self.alphas_
        g = (self._centered_kernel(Z) @ A) @ A.T
        return g + (1.0 - g.sum(1, keepdims=True)) / self.n_

    def denoise(self, Z: np.ndarray, q: int | None = None, iters: int = 60, tol: float = 1e-6) -> np.ndarray:
        """Pre-images by fixed-point iteration, starting from the noisy images themselves."""
        Z = np.asarray(Z, dtype=np.float64)
        g = self._weights(Z, q)
        cur = Z.copy()
        for _ in range(iters):
            w = g * rbf(cur, self.X_, self.sig2)
            s = w.sum(1, keepdims=True)
            ok = np.abs(s[:, 0]) > 1e-12
            new = cur.copy()
            new[ok] = (w[ok] @ self.X_) / s[ok]
            step = np.abs(new - cur).max()
            cur = new
            if step < tol:
                break
        return cur
