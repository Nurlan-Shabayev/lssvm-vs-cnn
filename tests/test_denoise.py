import json

import pytest
from test_compare import fake_fashion

from lssvm import data, denoise


@pytest.fixture()
def root(tmp_path):
    old = data.ROOT
    data.set_root(tmp_path)
    (tmp_path / "reports").mkdir()
    yield tmp_path
    data.set_root(old)


def test_denoise_end_to_end(root, monkeypatch):
    monkeypatch.setattr(denoise, "COMPONENTS", [8, 16])
    monkeypatch.setattr(denoise, "SIG2_FACTORS", [1, 8])
    out = denoise.run(
        n_fit=150, n_classifier=400, n_test=100, n_val=50, epochs=4, dev="cpu", loader=lambda: fake_fashion(1200, 300)
    )
    assert len(out["levels"]) == 3
    for r in out["levels"]:
        assert r["kpca"]["mse"] < r["noisy"]["mse"]  # rebuilding removes noise
        assert r["components"]["kpca"] in (8, 16)
    assert set(out["clean"]) == {"lssvm", "cnn"}
    saved = json.loads((root / "reports" / "denoise.json").read_text())
    assert saved["n_test"] == 100
    for f in ["denoise_examples.png", "denoise_accuracy.png"]:
        assert (root / "reports" / "figures" / f).exists()
    assert "Kernel PCA rebuild" in (root / "reports" / "denoise.md").read_text()
