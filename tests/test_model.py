import numpy as np
import pytest
from sklearn.datasets import make_classification

from lssvm.kernels import kernel, median_sig2, sq_dists
from lssvm.model import LSSVM


@pytest.fixture()
def data():
    X, y = make_classification(n_samples=120, n_features=6, n_informative=4, random_state=0)
    return X, y


def test_sq_dists_match_brute_force():
    rng = np.random.default_rng(0)
    X, Z = rng.normal(size=(7, 3)), rng.normal(size=(5, 3))
    brute = ((X[:, None, :] - Z[None, :, :]) ** 2).sum(-1)
    assert np.allclose(sq_dists(X, Z), brute)


def test_solution_satisfies_the_linear_system(data):
    X, y = data
    m = LSSVM(gamma=3.0, sig2=median_sig2(X)).fit(X, y)
    K = kernel(X, X, "rbf", m.sig2)
    a, b = m.alpha_[:, 0], m.b_[0]
    assert abs(a.sum()) < 1e-8  # first row: 1^T a = 0
    assert np.allclose(K @ a + a / m.gamma + b, m.Y_[:, 0])  # other rows


def test_fast_loo_equals_refitting(data):
    X, y = data
    X, y = X[:40], y[:40]
    m = LSSVM(gamma=5.0, sig2=median_sig2(X)).fit(X, y)
    fast = m.loo_decision()[:, 0]
    brute = []
    for i in range(len(X)):
        keep = np.arange(len(X)) != i
        mi = LSSVM(gamma=5.0, sig2=m.sig2).fit(X[keep], y[keep])
        brute.append(mi.decision_function(X[i : i + 1])[0, 0])
    assert np.allclose(fast, brute, atol=1e-8)


def test_multiclass_and_label_types():
    rng = np.random.default_rng(1)
    centers = np.array([[0, 0], [4, 0], [0, 4]])
    X = np.vstack([c + rng.normal(size=(30, 2)) for c in centers])
    y = np.repeat(np.array(["a", "b", "c"]), 30)
    m = LSSVM(gamma=10, sig2=2.0).fit(X, y)
    assert m.alpha_.shape == (90, 3)
    assert (m.predict(X) == y).mean() > 0.95
    assert 0 <= m.loo_error() < 0.1


@pytest.mark.parametrize("name", ["linear", "poly", "rbf"])
def test_kernels_fit_a_separable_problem(name):
    rng = np.random.default_rng(2)
    X = np.vstack([rng.normal(-2, 1, (40, 2)), rng.normal(2, 1, (40, 2))])
    y = np.repeat([-1, 1], 40)
    m = LSSVM(gamma=1.0, kernel=name, sig2=4.0, degree=2).fit(X, y)
    assert (m.predict(X) == y).mean() > 0.95


def test_one_class_is_refused():
    with pytest.raises(ValueError):
        LSSVM().fit(np.zeros((3, 2)), np.ones(3))
