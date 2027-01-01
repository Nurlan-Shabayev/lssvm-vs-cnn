"""Least-squares SVM classifier, written from scratch with NumPy and SciPy.

Training solves one linear system instead of a quadratic program:

    [ 0   1^T         ] [b]   [0]
    [ 1   K + I/gamma ] [a] = [y]

For a binary problem with labels +-1 this is the same system as the classic
LS-SVM classifier (substitute a_i = y_i * alpha_i). Several classes are handled
one-vs-rest. All classes share K, so one Cholesky factorisation solves them all.

The leave-one-out error needs no refitting: for LS-SVM the residual of point i
when it is left out is a_i / [H^-1]_ii, where H is the matrix above.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from lssvm.kernels import kernel


def one_vs_rest(y: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Targets in {-1, +1}. One column for two classes, one per class otherwise."""
    if len(classes) == 2:
        return np.where(y == classes[1], 1.0, -1.0)[:, None]
    return np.where(y[:, None] == classes[None, :], 1.0, -1.0)


class LSSVM:
    def __init__(self, gamma: float = 1.0, kernel: str = "rbf", sig2: float = 1.0, degree: int = 3, coef0: float = 1.0):
        self.gamma, self.kernel, self.sig2, self.degree, self.coef0 = gamma, kernel, sig2, degree, coef0

    def _k(self, X, Z):
        return kernel(X, Z, self.kernel, self.sig2, self.degree, self.coef0)

    def fit(self, X: np.ndarray, y: np.ndarray) -> LSSVM:
        X = np.asarray(X, dtype=np.float64)
        self.classes_ = np.unique(y)
        if len(self.classes_) < 2:
            raise ValueError("need at least two classes")
        Y = one_vs_rest(np.asarray(y), self.classes_)
        n = len(X)
        A = self._k(X, X)
        A[np.diag_indices(n)] += 1.0 / self.gamma
        self._chol = cho_factor(A, lower=True, check_finite=False)
        u = cho_solve(self._chol, np.ones(n), check_finite=False)  # A^-1 1
        V = cho_solve(self._chol, Y, check_finite=False)  # A^-1 Y
        self._u, self._s = u, u.sum()
        self.b_ = V.sum(axis=0) / self._s  # from 1^T a = 0
        self.alpha_ = V - np.outer(u, self.b_)
        self.X_, self.Y_ = X, Y
        return self

    def decision_function(self, X: np.ndarray, batch: int = 4096) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        out = np.empty((len(X), self.alpha_.shape[1]))
        for i in range(0, len(X), batch):
            out[i : i + batch] = self._k(X[i : i + batch], self.X_) @ self.alpha_ + self.b_
        return out

    def _labels(self, scores: np.ndarray) -> np.ndarray:
        if scores.shape[1] == 1:
            return np.where(scores[:, 0] >= 0, self.classes_[1], self.classes_[0])
        return self.classes_[scores.argmax(1)]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._labels(self.decision_function(X))

    def loo_decision(self) -> np.ndarray:
        """Exact leave-one-out decision values for every training point, without refitting."""
        n = len(self.X_)
        A_inv = cho_solve(self._chol, np.eye(n), check_finite=False)
        h = np.diag(A_inv) - self._u**2 / self._s  # diagonal of the a-block of H^-1
        residual = self.alpha_ / h[:, None]
        return self.Y_ - residual

    def loo_error(self) -> float:
        y = (
            self.classes_[np.argmax(self.Y_, 1)]
            if self.Y_.shape[1] > 1
            else np.where(self.Y_[:, 0] > 0, self.classes_[1], self.classes_[0])
        )
        return float(np.mean(self._labels(self.loo_decision()) != y))
