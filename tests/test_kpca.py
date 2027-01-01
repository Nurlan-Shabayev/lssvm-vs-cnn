import numpy as np
from sklearn.decomposition import KernelPCA as SkKernelPCA

from lssvm.kernels import median_sig2
from lssvm.kpca import KernelPCA, pca_denoise


def curve_data(n=300, seed=0):
    """Points on a circle in 5 dimensions: low-dimensional structure plus noise to remove."""
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, 2 * np.pi, n)
    clean = np.c_[np.cos(t), np.sin(t), 0.5 * np.cos(2 * t), np.zeros((n, 2))]
    return clean, clean + rng.normal(0, 0.15, clean.shape)


def test_transform_matches_scikit_learn_up_to_sign():
    clean, _ = curve_data(120)
    s2 = median_sig2(clean)
    ours = KernelPCA(5, s2).fit(clean).transform(clean[:20])
    theirs = SkKernelPCA(5, kernel="rbf", gamma=1 / s2).fit(clean).transform(clean[:20])
    assert np.allclose(np.abs(ours), np.abs(theirs), atol=1e-6)


def test_projection_with_all_components_gives_the_point_back():
    """||P phi(z) - phi(z)||^2 = g'Kg - 2 g'k(z) + k(z, z) should be 0 for a training point."""
    from lssvm.kernels import rbf

    clean, noisy = curve_data(80)
    s2 = median_sig2(clean)
    k = KernelPCA(80, s2).fit(clean)
    K = rbf(clean, clean, s2)
    for z in (clean[:5], noisy[:5]):
        g = k._weights(z)
        kz = rbf(z, clean, s2)
        dist = np.einsum("ij,jk,ik->i", g, K, g) - 2 * np.einsum("ij,ij->i", g, kz) + 1.0
        if z is clean[:5]:
            assert np.all(np.abs(dist) < 1e-6)
    # with only 2 components the noisy points are further from their projection than the clean ones
    k2 = KernelPCA(2, s2).fit(clean)

    def residual(z):
        g = k2._weights(z)
        kz = rbf(z, clean, s2)
        return np.einsum("ij,jk,ik->i", g, K, g) - 2 * np.einsum("ij,ij->i", g, kz) + 1.0

    assert residual(noisy[:40]).mean() > residual(clean[:40]).mean()


def test_kernel_pca_removes_noise_better_than_doing_nothing():
    clean, noisy = curve_data(300)
    fit_clean, test_clean, test_noisy = clean[:200], clean[200:], noisy[200:]
    k = KernelPCA(8, median_sig2(fit_clean) / 2).fit(fit_clean)
    rebuilt = k.denoise(test_noisy)
    mse = lambda a: float(np.mean((a - test_clean) ** 2))  # noqa: E731
    assert mse(rebuilt) < 0.6 * mse(test_noisy)
    assert mse(pca_denoise(fit_clean, test_noisy, 3)) < mse(test_noisy)
