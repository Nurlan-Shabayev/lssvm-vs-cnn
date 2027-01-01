"""Part 2: fixed-size LS-SVM against a small CNN on Fashion-MNIST.

    python -m lssvm.compare                          # sizes 1000, 5000, 20000, 60000
    python -m lssvm.compare --sizes 1000 5000        # a quicker run

For each training size, both models get the same images: 90% to fit and 10%
to choose settings (gamma and sig2 for the LS-SVM, the best epoch for the CNN).
Both are scored on the official 10,000 test images. Up to 5,000 images the
exact LS-SVM is run too, to show what the fixed-size version gives up.

Writes reports/compare.md, compare.json and figures/learning_curve.png,
time_vs_size.png and confusion_<n>.png.
"""

from __future__ import annotations

import argparse
import json
import time

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import binomtest  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from lssvm import data  # noqa: E402
from lssvm.fixed_size import FixedSizeLSSVM  # noqa: E402
from lssvm.kernels import median_sig2  # noqa: E402
from lssvm.model import LSSVM  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9})

GAMMAS = [1.0, 10.0, 100.0]
SIG2_FACTORS = [0.5, 1.0, 2.0]
EXACT_MAX = 5000
MAX_EPOCHS = 60


def bootstrap_ci(y, pred, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    right = (pred == y).astype(float)
    means = right[rng.integers(0, len(y), (n_boot, len(y)))].mean(1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def mcnemar(y, a, b) -> dict:
    only_a, only_b = int(np.sum((a == y) & (b != y))), int(np.sum((a != y) & (b == y)))
    n = only_a + only_b
    return {
        "only_lssvm_right": only_a,
        "only_cnn_right": only_b,
        "p_value": float(binomtest(min(only_a, only_b), n, 0.5).pvalue) if n else 1.0,
    }


def score(y, pred) -> dict:
    lo, hi = bootstrap_ci(y, pred)
    return {
        "accuracy": float(np.mean(pred == y)),
        "ci": [lo, hi],
        "macro_f1": float(f1_score(y, pred, average="macro")),
    }


def timed_predict(model_predict, X) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    pred = model_predict(X)
    return pred, (time.perf_counter() - t0) / len(X) * 1000 * 1000  # ms per 1000 images


def tune_lssvm(Xa, ya, Xv, yv, m: int, seed: int) -> dict:
    """Small grid on the validation part. Random prototypes here, to keep tuning fast."""
    base = median_sig2(Xa, seed=seed)
    t0, best = time.perf_counter(), None
    for g in GAMMAS:
        for f in SIG2_FACTORS:
            model = FixedSizeLSSVM(m=min(m, 1000, len(Xa)), gamma=g, sig2=base * f, selection="random", seed=seed).fit(
                Xa, ya
            )
            acc = float(np.mean(model.predict(Xv) == yv))
            if best is None or acc > best["val_accuracy"]:
                best = {"gamma": g, "sig2": base * f, "sig2_factor": f, "val_accuracy": acc}
    best["seconds"] = time.perf_counter() - t0
    return best


def run_size(n, Xtr_all, ytr_all, Xte, yte, m: int, epochs: int, seed: int, dev, with_cnn=True) -> dict:
    idx = data.stratified_subset(ytr_all, n, seed)
    X, y = Xtr_all[idx].astype(np.float32) / 255.0, ytr_all[idx]
    Xa, Xv, ya, yv = train_test_split(X, y, test_size=0.1, stratify=y, random_state=seed)
    Xt = Xte.astype(np.float32) / 255.0
    out, preds = {"n": int(n)}, {"y": yte}

    print(f"\n== {n} training images ==")
    tuned = tune_lssvm(Xa, ya, Xv, yv, m, seed)
    print(f"  LS-SVM tuned: gamma {tuned['gamma']}, sig2 x{tuned['sig2_factor']} ({tuned['seconds']:.0f} s)")
    fs = FixedSizeLSSVM(m=min(m, len(Xa)), gamma=tuned["gamma"], sig2=tuned["sig2"], seed=seed).fit(Xa, ya)
    p, ms = timed_predict(fs.predict, Xt)
    preds["lssvm"] = p
    out["lssvm"] = score(yte, p) | {
        "m": int(min(m, len(Xa))),
        "gamma": tuned["gamma"],
        "sig2": tuned["sig2"],
        "tune_seconds": tuned["seconds"],
        "train_seconds": fs.fit_seconds_,
        "selection_seconds": fs.selection_seconds_,
        "predict_ms_per_1000": ms,
        "size_mb": fs.size_bytes() / 1e6,
    }
    print(f"  fixed-size LS-SVM: {out['lssvm']['accuracy']:.4f} ({fs.fit_seconds_:.0f} s)")

    if n <= EXACT_MAX:
        t0 = time.perf_counter()
        ex = LSSVM(tuned["gamma"], "rbf", tuned["sig2"]).fit(Xa, ya)
        secs = time.perf_counter() - t0
        p, ms = timed_predict(ex.predict, Xt)
        preds["exact"] = p
        out["exact_lssvm"] = score(yte, p) | {
            "train_seconds": secs,
            "predict_ms_per_1000": ms,
            "size_mb": 4 * (ex.X_.size + ex.alpha_.size) / 1e6,
        }
        print(f"  exact LS-SVM: {out['exact_lssvm']['accuracy']:.4f} ({secs:.0f} s)")

    if with_cnn:
        from lssvm import cnn

        ep = int(min(MAX_EPOCHS, max(epochs, round(epochs * 20000 / n))))  # small sets get more passes
        model, history, secs = cnn.train(Xa, ya, Xv, yv, epochs=ep, seed=seed, dev=dev, verbose=False)
        p, ms = timed_predict(lambda X: cnn.predict(model, X), Xt)
        preds["cnn"] = p
        best = max(history, key=lambda h: h["val_accuracy"])
        out["cnn"] = score(yte, p) | {
            "epochs": ep,
            "best_epoch": best["epoch"],
            "train_seconds": secs,
            "predict_ms_per_1000": ms,
            "size_mb": cnn.size_bytes(model) / 1e6,
            "device": str(next(model.parameters()).device),
        }
        out["mcnemar"] = mcnemar(yte, preds["lssvm"], preds["cnn"])
        print(f"  CNN: {out['cnn']['accuracy']:.4f} ({secs:.0f} s, {ep} epochs)")
    return out, preds


def ablation(Xtr_all, ytr_all, Xte, yte, n: int, m: int, params: dict, seed: int) -> dict:
    """Same model and settings, prototypes picked at random instead of by entropy."""
    idx = data.stratified_subset(ytr_all, n, seed)
    X, y = Xtr_all[idx].astype(np.float32) / 255.0, ytr_all[idx]
    Xa, _, ya, _ = train_test_split(X, y, test_size=0.1, stratify=y, random_state=seed)
    fs = FixedSizeLSSVM(
        m=min(m, len(Xa)), gamma=params["gamma"], sig2=params["sig2"], selection="random", seed=seed
    ).fit(Xa, ya)
    return score(yte, fs.predict(Xte.astype(np.float32) / 255.0))


def plot_learning_curve(rows, tag=None) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 3.4), layout="constrained")
    ns = [r["n"] for r in rows]
    for key, label, color in [
        ("lssvm", "Fixed-size LS-SVM", "#4C78A8"),
        ("exact_lssvm", "Exact LS-SVM", "#9ECAE9"),
        ("cnn", "CNN", "#E45756"),
    ]:
        pts = [(r["n"], r[key]) for r in rows if key in r]
        if not pts:
            continue
        x = [p[0] for p in pts]
        acc = [p[1]["accuracy"] for p in pts]
        err = np.array([[a - p[1]["ci"][0], p[1]["ci"][1] - a] for a, p in zip(acc, pts)]).T
        ax.errorbar(x, acc, yerr=err, marker="o", ms=4, capsize=3, label=label, color=color)
    ax.set_xscale("log")
    ax.set_xticks(ns, [f"{n:,}" for n in ns])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Training images")
    ax.set_ylabel("Test accuracy (95% CI)")
    ax.set_title("Fashion-MNIST: accuracy as the training set grows")
    ax.legend(frameon=False)
    fig.savefig(data.FIGURE_DIR / f"learning_curve{suffix(tag)}.png", dpi=160)
    plt.close(fig)


def plot_times(rows, tag=None) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 3.2), layout="constrained")
    for key, label, color in [
        ("lssvm", "Fixed-size LS-SVM", "#4C78A8"),
        ("exact_lssvm", "Exact LS-SVM", "#9ECAE9"),
        ("cnn", "CNN", "#E45756"),
    ]:
        pts = [(r["n"], r[key]["train_seconds"]) for r in rows if key in r]
        if pts:
            ax.plot(*zip(*pts), marker="o", ms=4, label=label, color=color)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ns = [r["n"] for r in rows]
    ax.set_xticks(ns, [f"{n:,}" for n in ns])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Training images")
    ax.set_ylabel("Training time (s)")
    ax.set_title("Training time, without tuning")
    ax.legend(frameon=False)
    fig.savefig(data.FIGURE_DIR / f"time_vs_size{suffix(tag)}.png", dpi=160)
    plt.close(fig)


def plot_confusions(n, preds, tag=None) -> None:
    keys = [k for k in ("lssvm", "cnn") if k in preds]
    fig, axes = plt.subplots(1, len(keys), figsize=(4.6 * len(keys), 4.2), layout="constrained", squeeze=False)
    names = {"lssvm": "Fixed-size LS-SVM", "cnn": "CNN"}
    for ax, k in zip(axes[0], keys):
        cm = confusion_matrix(preds["y"], preds[k], normalize="true")
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(10), data.FASHION_CLASSES, rotation=60, ha="right", fontsize=6)
        ax.set_yticks(range(10), data.FASHION_CLASSES, fontsize=6)
        for i in range(10):
            for j in range(10):
                if cm[i, j] >= 0.01:
                    ax.text(
                        j,
                        i,
                        f"{100 * cm[i, j]:.0f}",
                        ha="center",
                        va="center",
                        fontsize=5,
                        color="white" if cm[i, j] > 0.5 else "black",
                    )
        ax.set_title(f"{names[k]} ({100 * np.mean(preds[k] == preds['y']):.1f}%)")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    fig.suptitle(f"Confusion matrices, {n:,} training images (rows sum to 100%)", fontsize=9)
    fig.savefig(data.FIGURE_DIR / f"confusion_{n}{suffix(tag)}.png", dpi=160)
    plt.close(fig)


def pct(x):
    return f"{100 * x:.1f}%"


def suffix(tag: str | None) -> str:
    return f"_{tag}" if tag else ""


def write_markdown(res: dict, tag: str | None = None) -> str:
    rows = res["sizes"]
    lines = [
        "# Part 2: fixed-size LS-SVM vs CNN on Fashion-MNIST",
        "",
        f"Test set: {res['n_test']:,} images. Prototypes for the LS-SVM: up to {res['m']:,}.",
        "",
        "| Training images | Fixed-size LS-SVM | Exact LS-SVM | CNN | McNemar p |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        cells = [f"{r['n']:,}"]
        for k in ("lssvm", "exact_lssvm", "cnn"):
            cells.append(f"{pct(r[k]['accuracy'])} ({pct(r[k]['ci'][0])} to {pct(r[k]['ci'][1])})" if k in r else "")
        p = r.get("mcnemar", {}).get("p_value")
        cells.append("" if p is None else ("<0.001" if p < 0.001 else f"{p:.3f}"))
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "| Training images | Model | Train s | Tune s | Predict ms / 1,000 | Size MB |",
        "|---|---|---|---|---|---|",
    ]
    names = {"lssvm": "Fixed-size LS-SVM", "exact_lssvm": "Exact LS-SVM", "cnn": "CNN"}
    for r in rows:
        for k in ("lssvm", "exact_lssvm", "cnn"):
            if k in r:
                v = r[k]
                tune = f"{v['tune_seconds']:.0f}" if "tune_seconds" in v else ""
                lines.append(
                    f"| {r['n']:,} | {names[k]} | {v['train_seconds']:.1f} | {tune} | "
                    f"{v['predict_ms_per_1000']:.0f} | {v['size_mb']:.1f} |"
                )
    if res.get("ablation"):
        a = res["ablation"]
        lines += [
            "",
            f"Prototype choice at {a['n']:,} images: entropy {pct(a['entropy'])}, random "
            f"{pct(a['random']['accuracy'])} ({pct(a['random']['ci'][0])} to {pct(a['random']['ci'][1])}).",
        ]
    if rows and "cnn" in rows[-1]:
        lines.append(f"CNN trained on {rows[-1]['cnn']['device']}.")
    text = "\n".join(lines) + "\n"
    (data.REPORT_DIR / f"compare{suffix(tag)}.md").write_text(text, encoding="utf-8")
    return text


def run(
    sizes=(1000, 5000, 20000, 60000),
    m: int = 2000,
    epochs: int = 15,
    seed: int = 42,
    dev=None,
    loader=data.fashion_mnist,
    with_cnn: bool = True,
    do_ablation: bool = True,
    tag: str | None = None,
) -> dict:
    Xtr, Xte, ytr, yte = loader()
    data.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    rows, last = [], None
    for n in sorted(sizes):
        r, preds = run_size(min(n, len(ytr)), Xtr, ytr, Xte, yte, m, epochs, seed, dev, with_cnn)
        rows.append(r)
        last = (r["n"], preds)
        np.savez_compressed(data.REPORT_DIR / f"preds_{r['n']}{suffix(tag)}.npz", **preds)
    res = {"m": m, "n_test": int(len(yte)), "sizes": rows}
    if do_ablation:
        top = rows[-1]
        res["ablation"] = {
            "n": top["n"],
            "entropy": top["lssvm"]["accuracy"],
            "random": ablation(Xtr, ytr, Xte, yte, top["n"], m, top["lssvm"], seed),
        }
    if len(rows) > 1:
        plot_learning_curve(rows, tag)
        plot_times(rows, tag)
    plot_confusions(*last, tag=tag)
    (data.REPORT_DIR / f"compare{suffix(tag)}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("\n" + write_markdown(res, tag))
    return res


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sizes", type=int, nargs="+", default=[1000, 5000, 20000, 60000])
    p.add_argument("--m", type=int, default=2000, help="number of prototypes for the fixed-size LS-SVM")
    p.add_argument("--epochs", type=int, default=15, help="CNN epochs at 20,000 images (more for smaller sets)")
    p.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    p.add_argument("--no-cnn", action="store_true", help="LS-SVM only")
    p.add_argument("--no-ablation", action="store_true", help="skip the random-prototype comparison")
    p.add_argument("--tag", default=None, help="save as compare_<tag>.md etc., next to the main results")
    a = p.parse_args(argv)
    run(a.sizes, a.m, a.epochs, dev=a.device, with_cnn=not a.no_cnn, do_ablation=not a.no_ablation, tag=a.tag)


if __name__ == "__main__":
    main()
