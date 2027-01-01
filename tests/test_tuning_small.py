import json

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler

from lssvm import data, small
from lssvm.tuning import error, grid_search, simplex_search


@pytest.fixture()
def root(tmp_path):
    old = data.ROOT
    data.set_root(tmp_path)
    yield tmp_path
    data.set_root(old)


def toy(n=150, seed=0):
    X, y = make_classification(n_samples=n, n_features=5, n_informative=3, class_sep=1.2, random_state=seed)
    return StandardScaler().fit_transform(X), y


def test_error_methods_agree_roughly():
    X, y = toy()
    errs = {m: error(X, y, 10.0, 5.0, m) for m in ["split", "kfold", "loo"]}
    assert all(0 <= e < 0.3 for e in errs.values())
    assert abs(errs["kfold"] - errs["loo"]) < 0.1
    with pytest.raises(ValueError):
        error(X, y, 1, 1, "bootstrap")


def test_grid_finds_the_best_cell_and_simplex_needs_fewer_fits():
    X, y = toy()
    g = grid_search(X, y, np.logspace(-2, 3, 6), np.logspace(-1, 2, 6), "loo")
    assert g.evaluations == 36 and g.error == min(r[2] for r in g.table)
    s = simplex_search(X, y, (1.0, 5.0), "loo", max_evals=20)
    assert s.evaluations <= 21 and s.error <= g.error + 0.05


def fake_loader(name, seed=42):
    X, y = toy(200, seed=1 if name == "breast" else 2)
    return X[:140], X[140:], y[:140], y[140:]


def test_small_benchmark_end_to_end(root):
    out = small.run(["breast", "diabetes"], loader=fake_loader)
    assert set(out["breast"]["kernels"]) == {"linear", "poly", "rbf"}
    assert set(out["diabetes"]["strategies"]) == {"split", "kfold", "loo"}
    assert out["breast"]["search"]["simplex"]["evaluations"] < out["breast"]["search"]["grid"]["evaluations"]
    saved = json.loads((root / "reports" / "small.json").read_text())
    assert "table" not in saved["breast"]["strategies"]["loo"]
    for f in ["heatmap_breast.png", "heatmap_diabetes.png", "roc_small.png"]:
        assert (root / "reports" / "figures" / f).exists()
