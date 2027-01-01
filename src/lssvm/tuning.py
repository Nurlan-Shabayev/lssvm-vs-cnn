"""Choosing gamma and sig2: three ways to estimate the error, two ways to search.

Error estimates: one random split, k-fold cross-validation, or exact
leave-one-out (free for LS-SVM, see model.py).
Search: a grid over log-spaced values, or Nelder-Mead simplex on the logs,
which usually needs far fewer fits.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold, train_test_split

from lssvm.model import LSSVM


def error(
    X,
    y,
    gamma: float,
    sig2: float,
    method: str = "kfold",
    k: int = 10,
    kernel: str = "rbf",
    val_size: float = 0.3,
    seed: int = 0,
    degree: int = 3,
) -> float:
    """Estimated misclassification rate for one setting."""

    def model():
        return LSSVM(gamma, kernel, sig2, degree=degree)

    if method == "loo":
        return model().fit(X, y).loo_error()
    if method == "split":
        Xa, Xb, ya, yb = train_test_split(X, y, test_size=val_size, stratify=y, random_state=seed)
        return float(np.mean(model().fit(Xa, ya).predict(Xb) != yb))
    if method == "kfold":
        errs = []
        for tr, va in StratifiedKFold(k, shuffle=True, random_state=seed).split(X, y):
            errs.append(np.mean(model().fit(X[tr], y[tr]).predict(X[va]) != y[va]))
        return float(np.mean(errs))
    raise ValueError(f"unknown method {method!r}, use split, kfold or loo")


@dataclass
class SearchResult:
    gamma: float
    sig2: float
    error: float
    evaluations: int
    seconds: float
    table: list = field(default_factory=list)  # (gamma, sig2, error) for every setting tried


def grid_search(X, y, gammas, sig2s, method: str = "kfold", **kw) -> SearchResult:
    t0, table = time.perf_counter(), []
    for g in gammas:
        for s in sig2s:
            table.append((float(g), float(s), error(X, y, g, s, method, **kw)))
    g, s, e = min(table, key=lambda r: (r[2], -r[0]))  # ties: larger gamma, fewer misfits on train
    return SearchResult(g, s, e, len(table), time.perf_counter() - t0, table)


def simplex_search(X, y, start: tuple[float, float], method: str = "kfold", max_evals: int = 40, **kw) -> SearchResult:
    """Nelder-Mead on (log gamma, log sig2). The error is a step function, so the
    simplex starts wide (a factor of e^2 in each direction)."""
    t0, table = time.perf_counter(), []

    def f(p):
        g, s = float(np.exp(p[0])), float(np.exp(p[1]))
        e = error(X, y, g, s, method, **kw)
        table.append((g, s, e))
        return e

    x0 = np.log(start)
    simplex = np.array([x0, x0 + [2.0, 0.0], x0 + [0.0, 2.0]])
    minimize(
        f,
        x0,
        method="Nelder-Mead",
        options={"initial_simplex": simplex, "maxfev": max_evals, "xatol": 0.1, "fatol": 1e-4},
    )
    g, s, e = min(table, key=lambda r: (r[2], -r[0]))
    return SearchResult(g, s, e, len(table), time.perf_counter() - t0, table)
