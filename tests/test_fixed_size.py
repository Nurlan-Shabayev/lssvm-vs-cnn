import numpy as np
from sklearn.datasets import make_classification

from lssvm.fixed_size import FixedSizeLSSVM, entropy_subset, renyi_entropy
from lssvm.kernels import median_sig2, rbf
from lssvm.model import LSSVM


def test_entropy_swaps_raise_entropy_and_keep_the_sum_right():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 0.3, (300, 2)), rng.normal(5, 0.3, (20, 2))])  # one dense cluster, one small
    sig2 = 1.0
    random_idx = np.random.default_rng(1).choice(len(X), 30, replace=False)
    idx = entropy_subset(X, 30, sig2, iters=3000, seed=1, pool=len(X))
    assert len(set(idx)) == 30
    h_rand = renyi_entropy(rbf(X[random_idx], X[random_idx], sig2))
    h_ent = renyi_entropy(rbf(X[idx], X[idx], sig2))
    assert h_ent > h_rand
    assert (X[idx, 0] > 2.5).sum() >= 5  # the small cluster gets prototypes, a random draw gets about 2


def test_full_prototype_set_equals_the_exact_lssvm():
    X, y = make_classification(n_samples=80, n_features=4, random_state=0)
    s2 = median_sig2(X)
    fs = FixedSizeLSSVM(m=80, gamma=4.0, sig2=s2).fit(X, y)
    ex = LSSVM(gamma=4.0, sig2=s2).fit(X, y)
    assert np.allclose(fs.decision_function(X), ex.decision_function(X), atol=1e-5)


def test_batches_do_not_change_the_answer_and_multiclass_works():
    rng = np.random.default_rng(3)
    centers = rng.normal(0, 4, (4, 8))
    X = np.vstack([c + rng.normal(size=(150, 8)) for c in centers])
    y = np.repeat(np.arange(4), 150)
    a = FixedSizeLSSVM(m=60, gamma=10, sig2=median_sig2(X), batch=7, seed=2).fit(X, y)
    b = FixedSizeLSSVM(m=60, gamma=10, sig2=median_sig2(X), batch=10_000, seed=2).fit(X, y)
    assert np.allclose(a.decision_function(X), b.decision_function(X))
    assert (a.predict(X) == y).mean() > 0.95
    assert a.size_bytes() > 0 and a.fit_seconds_ >= a.selection_seconds_
