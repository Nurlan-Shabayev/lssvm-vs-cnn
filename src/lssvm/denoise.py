"""Part 3: rebuild noisy Fashion-MNIST images with PCA and kernel PCA, then classify them.

    python -m lssvm.denoise          # reports/denoise.md, denoise.json, figures/denoise_examples.png,
                                     # figures/denoise_accuracy.png

1. Train the CNN and the fixed-size LS-SVM on clean images, as in Part 2.
2. Fit PCA and kernel PCA on other clean training images.
3. Add Gaussian noise to test images at three levels.
4. Rebuild each noisy image with PCA and with kernel PCA. The number of
   components, and for kernel PCA the kernel bandwidth, is picked per noise
   level on separate validation images. The bandwidth matters: with the one
   that suits clean images, a very noisy image is about equally far from every
   training image, and its rebuild drifts to the average image.
5. Score how close the rebuilt images are to the originals, and how well both
   classifiers recognise noisy against rebuilt images.

No test image is used to fit or tune anything.
"""

from __future__ import annotations

import argparse
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from lssvm import data  # noqa: E402
from lssvm.compare import tune_lssvm  # noqa: E402
from lssvm.fixed_size import FixedSizeLSSVM  # noqa: E402
from lssvm.kernels import median_sig2  # noqa: E402
from lssvm.kpca import KernelPCA, pca_denoise  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9})

NOISE = [0.25, 0.5, 0.75]
COMPONENTS = [16, 32, 64, 128, 256]
SIG2_FACTORS = [1, 4, 16, 64]  # x the median squared distance of clean images: noisy images sit far from all of them
ITERS = 40
METHODS = {"noisy": "Noisy", "pca": "PCA rebuild", "kpca": "Kernel PCA rebuild"}


def mse(a, b) -> float:
    return float(np.mean((a - b) ** 2))


def psnr(a, b) -> float:
    return float(10 * np.log10(1.0 / max(mse(a, b), 1e-12)))


def add_noise(X, level, seed):
    rng = np.random.default_rng(seed)
    return np.clip(X + rng.normal(0, level, X.shape), 0, 1)


def train_classifiers(Xtr_all, ytr_all, n, seed, dev, epochs, with_cnn=True):
    idx = data.stratified_subset(ytr_all, n, seed)
    X, y = Xtr_all[idx].astype(np.float32) / 255.0, ytr_all[idx]
    Xa, Xv, ya, yv = train_test_split(X, y, test_size=0.1, stratify=y, random_state=seed)
    tuned = tune_lssvm(Xa, ya, Xv, yv, 2000, seed)
    fs = FixedSizeLSSVM(m=min(2000, len(Xa)), gamma=tuned["gamma"], sig2=tuned["sig2"], seed=seed).fit(Xa, ya)
    classifiers = {"lssvm": fs.predict}
    if with_cnn:
        from lssvm import cnn

        model, _, _ = cnn.train(Xa, ya, Xv, yv, epochs=epochs, seed=seed, dev=dev, verbose=False)
        classifiers["cnn"] = lambda Z: cnn.predict(model, Z.astype(np.float32))
    return classifiers, idx


def pick_components(fit, X_val, noisy_val, rebuild) -> tuple[int, dict]:
    errs = {q: mse(rebuild(noisy_val, q), X_val) for q in COMPONENTS if q <= len(fit)}
    return min(errs, key=errs.get), errs


def run(
    n_fit: int = 2000,
    n_classifier: int = 20000,
    n_test: int = 1000,
    n_val: int = 200,
    epochs: int = 15,
    seed: int = 42,
    dev=None,
    loader=data.fashion_mnist,
    with_cnn: bool = True,
) -> dict:
    t0 = time.perf_counter()
    Xtr, Xte, ytr, yte = loader()
    print(f"training classifiers on {n_classifier:,} clean images")
    classifiers, used = train_classifiers(Xtr, ytr, n_classifier, seed, dev, epochs, with_cnn)

    # denoisers: clean training images the classifiers' tuning did not need, plus a validation set
    rest = np.setdiff1d(np.arange(len(ytr)), used) if len(used) < len(ytr) else np.arange(len(ytr))
    rng = np.random.default_rng(seed)
    pick = rng.choice(rest, size=min(len(rest), n_fit + n_val), replace=False)
    Xfit = Xtr[pick[:n_fit]].astype(np.float64) / 255.0
    Xval = Xtr[pick[n_fit:]].astype(np.float64) / 255.0
    ti = data.stratified_subset(yte, n_test, seed)
    Xt, yt = Xte[ti].astype(np.float64) / 255.0, yte[ti]

    base = median_sig2(Xfit, seed=seed)
    qmax = max(q for q in COMPONENTS if q <= len(Xfit))
    kps = {f: KernelPCA(qmax, base * f).fit(Xfit) for f in SIG2_FACTORS}
    print(f"kernel PCA fitted on {len(Xfit):,} images for {len(kps)} bandwidths")

    def accuracy(Z):
        return {k: float(np.mean(f(Z) == yt)) for k, f in classifiers.items()}

    out = {
        "n_fit": len(Xfit),
        "n_val": len(Xval),
        "n_test": len(Xt),
        "n_classifier": n_classifier,
        "median_sig2": base,
        "clean": accuracy(Xt),
        "levels": [],
    }
    examples = {"clean": Xt[first_per_class(yt)]}
    for level in NOISE:
        nv = add_noise(Xval, level, seed + 1)
        nt = add_noise(Xt, level, seed + 2)
        q_pca, errs_pca = pick_components(Xfit, Xval, nv, lambda Z, q: np.clip(pca_denoise(Xfit, Z, q), 0, 1))
        errs_kpca = {
            (f, q): mse(kp.denoise(nv, q, iters=ITERS), Xval) for f, kp in kps.items() for q in COMPONENTS if q <= qmax
        }
        f_kpca, q_kpca = min(errs_kpca, key=errs_kpca.get)
        rebuilt = {
            "noisy": nt,
            "pca": np.clip(pca_denoise(Xfit, nt, q_pca), 0, 1),
            "kpca": kps[f_kpca].denoise(nt, q_kpca, iters=ITERS),
        }
        row = {
            "noise": level,
            "components": {"pca": q_pca, "kpca": q_kpca},
            "kpca_sig2_factor": f_kpca,
            "val_mse": {"pca": errs_pca, "kpca": {f"{f}x,q={q}": e for (f, q), e in errs_kpca.items()}},
        }
        for k, Z in rebuilt.items():
            row[k] = {"mse": mse(Z, Xt), "psnr": psnr(Z, Xt), "accuracy": accuracy(Z)}
            examples[(level, k)] = Z[first_per_class(yt)]
        out["levels"].append(row)
        acc = ", ".join(f"{k} {row[k]['accuracy'].get('cnn', row[k]['accuracy']['lssvm']):.3f}" for k in rebuilt)
        print(f"  noise {level}: PCA q={q_pca}, kernel PCA q={q_kpca} sig2 x{f_kpca}. Accuracy: {acc}")
    out["seconds"] = time.perf_counter() - t0

    data.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plot_examples(examples)
    plot_accuracy(out)
    (data.REPORT_DIR / "denoise.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print("\n" + write_markdown(out))
    return out


def first_per_class(y) -> np.ndarray:
    return np.array([np.flatnonzero(y == c)[0] for c in np.unique(y)])


def plot_examples(ex) -> None:
    rows = [("Original", ex["clean"])]
    for level in NOISE:
        for k, label in METHODS.items():
            rows.append((f"{label}\nnoise {level}", ex[(level, k)]))
    cols = len(ex["clean"])
    fig, axes = plt.subplots(len(rows), cols, figsize=(cols * 0.85, len(rows) * 0.92), layout="constrained")
    for r, (label, imgs) in enumerate(rows):
        for c in range(cols):
            ax = axes[r, c]
            ax.imshow(imgs[c].reshape(28, 28), cmap="gray_r", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=6.5)
            if r == 0 and cols == len(data.FASHION_CLASSES):
                ax.set_title(data.FASHION_CLASSES[c], fontsize=6)
    fig.suptitle("Noisy test images rebuilt with PCA and kernel PCA", fontsize=9)
    fig.savefig(data.FIGURE_DIR / "denoise_examples.png", dpi=170)
    plt.close(fig)


def plot_accuracy(out) -> None:
    models = list(out["clean"])
    names = {"lssvm": "Fixed-size LS-SVM", "cnn": "CNN"}
    fig, axes = plt.subplots(1, len(models), figsize=(4.4 * len(models), 3.2), layout="constrained", squeeze=False)
    colors = {"noisy": "#BAB0AC", "pca": "#F58518", "kpca": "#4C78A8"}
    for ax, m in zip(axes[0], models):
        for k, label in METHODS.items():
            ax.plot(NOISE, [r[k]["accuracy"][m] for r in out["levels"]], marker="o", ms=4, label=label, color=colors[k])
        ax.axhline(out["clean"][m], ls="--", color="black", lw=1, label="Clean images")
        ax.set_title(names[m])
        ax.set_xlabel("Noise level (standard deviation)")
        ax.set_ylabel("Test accuracy")
        ax.set_xticks(NOISE)
        ax.set_ylim(0, 1)
        ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Does rebuilding noisy images help the classifiers?", fontsize=9)
    fig.savefig(data.FIGURE_DIR / "denoise_accuracy.png", dpi=160)
    plt.close(fig)


def write_markdown(out) -> str:
    models = list(out["clean"])
    names = {"lssvm": "LS-SVM", "cnn": "CNN"}
    lines = [
        "# Part 3: rebuilding noisy images",
        "",
        f"PCA and kernel PCA fitted on {out['n_fit']:,} clean training images, components picked on "
        f"{out['n_val']:,} validation images, scored on {out['n_test']:,} test images. Classifiers trained on "
        f"{out['n_classifier']:,} clean images.",
        "",
        "Accuracy on clean test images: " + ", ".join(f"{names[m]} {out['clean'][m]:.3f}" for m in models) + ".",
        "",
        "| Noise | Images | Components | MSE | PSNR (dB) | " + " | ".join(names[m] for m in models) + " |",
        "|---|---|---|---|---|" + "---|" * len(models),
    ]
    for r in out["levels"]:
        for k, label in METHODS.items():
            comp = str(r["components"].get(k, ""))
            if k == "kpca":
                comp += f", sig2 x{r['kpca_sig2_factor']}"
            accs = " | ".join(f"{r[k]['accuracy'][m]:.3f}" for m in models)
            lines.append(f"| {r['noise']} | {label} | {comp} | {r[k]['mse']:.4f} | {r[k]['psnr']:.1f} | {accs} |")
    text = "\n".join(lines) + "\n"
    (data.REPORT_DIR / "denoise.md").write_text(text, encoding="utf-8")
    return text


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fit", type=int, default=2000, help="clean images to fit PCA and kernel PCA")
    p.add_argument("--classifier", type=int, default=20000, help="clean images to train the classifiers")
    p.add_argument("--test", type=int, default=1000, help="test images to add noise to")
    p.add_argument("--device", default=None)
    a = p.parse_args(argv)
    run(a.fit, a.classifier, a.test, dev=a.device)


if __name__ == "__main__":
    main()
