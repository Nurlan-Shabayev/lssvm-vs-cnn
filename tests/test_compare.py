"""The Fashion-MNIST comparison on small fake images, so it runs offline in seconds."""

import json

import numpy as np
import pytest
import torch

from lssvm import cnn, compare, data


@pytest.fixture()
def root(tmp_path):
    old = data.ROOT
    data.set_root(tmp_path)
    (tmp_path / "reports").mkdir()
    yield tmp_path
    data.set_root(old)


def fake_fashion(n_train=600, n_test=200, seed=0):
    """10 classes, each a bright square at its own place on a noisy 28 x 28 image."""
    rng = np.random.default_rng(seed)

    def make(n):
        y = rng.integers(0, 10, n)
        X = rng.integers(0, 60, (n, 28, 28)).astype(np.uint8)
        for i, c in enumerate(y):
            r, k = divmod(int(c), 5)
            X[i, 4 + 12 * r : 12 + 12 * r, 1 + 5 * k : 6 + 5 * k] = 230
        return X.reshape(n, -1), y

    Xtr, ytr = make(n_train)
    Xte, yte = make(n_test)
    return Xtr, Xte, ytr, yte


def test_cnn_learns_the_fake_images():
    Xtr, Xte, ytr, yte = fake_fashion()
    model, history, secs = cnn.train(Xtr, ytr, Xte, yte, epochs=6, dev="cpu", verbose=False)
    assert history[-1]["val_accuracy"] > 0.8 and secs > 0
    assert (cnn.predict(model, Xte) == yte).mean() > 0.8
    assert 300_000 < cnn.size_bytes(model) / 4 < 500_000  # about 0.4 M parameters


def test_stats_helpers():
    y = np.array([0, 1, 1, 0, 1, 0, 1, 1])
    a = np.array([0, 1, 1, 0, 0, 0, 1, 1])
    b = np.array([1, 1, 1, 0, 1, 1, 1, 0])
    m = compare.mcnemar(y, a, b)
    assert (m["only_lssvm_right"], m["only_cnn_right"]) == (3, 1)
    lo, hi = compare.bootstrap_ci(y, a)
    assert 0 <= lo <= 7 / 8 <= hi <= 1


def test_comparison_end_to_end(root, monkeypatch):
    torch.set_num_threads(2)
    monkeypatch.setattr(compare, "EXACT_MAX", 300)
    monkeypatch.setattr(compare, "MAX_EPOCHS", 8)
    res = compare.run(sizes=[200, 600], m=80, epochs=2, dev="cpu", loader=fake_fashion)
    small, big = res["sizes"]
    assert small["n"] == 200 and "exact_lssvm" in small and "exact_lssvm" not in big
    assert big["lssvm"]["accuracy"] > 0.8 and big["cnn"]["accuracy"] > 0.5
    assert 0 <= big["mcnemar"]["p_value"] <= 1
    assert "random" in res["ablation"]
    saved = json.loads((root / "reports" / "compare.json").read_text())
    assert saved["sizes"][1]["lssvm"]["m"] == 80
    for f in ["learning_curve.png", "time_vs_size.png", "confusion_600.png"]:
        assert (root / "reports" / "figures" / f).exists()
    assert (root / "reports" / "preds_600.npz").exists()
    assert "Fixed-size LS-SVM" in (root / "reports" / "compare.md").read_text()


def test_tagged_run_sits_next_to_the_main_one(root, monkeypatch):
    monkeypatch.setattr(compare, "MAX_EPOCHS", 2)
    compare.run(
        sizes=[300], m=60, epochs=1, dev="cpu", loader=fake_fashion, with_cnn=False, do_ablation=False, tag="m60"
    )
    assert (root / "reports" / "compare_m60.md").exists()
    assert (root / "reports" / "figures" / "confusion_300_m60.png").exists()
    assert not (root / "reports" / "compare.md").exists()
