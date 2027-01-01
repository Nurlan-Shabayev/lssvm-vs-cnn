"""Part 1: LS-SVM on two small tabular datasets, and how the tuning choices matter.

    python -m lssvm.small                 # reports/small.md, small.json, figures/heatmap_*.png, roc_*.png

For breast cancer and Pima diabetes:
1. Kernels: linear, polynomial and RBF LS-SVM, each tuned by 10-fold CV.
2. Error estimates: the best RBF setting chosen by a random split, 10-fold CV
   and exact leave-one-out, and how well each choice does on the test set.
3. Search: grid search against Nelder-Mead simplex, in fits needed and time.
4. References: scikit-learn's SVC and logistic regression, tuned the same way.
"""

from __future__ import annotations

import argparse
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402
from sklearn.model_selection import GridSearchCV  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

from lssvm import data  # noqa: E402
from lssvm.kernels import median_sig2  # noqa: E402
from lssvm.model import LSSVM  # noqa: E402
from lssvm.tuning import grid_search, simplex_search  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9})

GAMMAS = np.logspace(-2, 3, 11)


def sig2_grid(X) -> np.ndarray:
    return median_sig2(X) * np.logspace(-2, 2, 9)


def test_scores(model, X, y):
    scores = model.decision_function(X)
    scores = scores[:, 0] if scores.ndim == 2 else scores
    return float(np.mean(model.predict(X) == y)), float(roc_auc_score(y, scores))


def run_dataset(name: str, Xtr, Xte, ytr, yte, seed: int = 42) -> dict:
    out = {"n_train": int(len(Xtr)), "n_test": int(len(Xte)), "features": int(Xtr.shape[1])}
    s2 = sig2_grid(Xtr)

    # 1. kernels
    kernels = {}
    for kname, sig2s in [("linear", [1.0]), ("poly", [1.0]), ("rbf", s2)]:
        t0 = time.perf_counter()
        if kname == "rbf":
            res = grid_search(Xtr, ytr, GAMMAS, sig2s, "kfold", seed=seed)
            model = LSSVM(res.gamma, "rbf", res.sig2).fit(Xtr, ytr)
            params = {"gamma": res.gamma, "sig2": res.sig2}
            heat = res
        else:
            from lssvm.tuning import error

            degrees = [2, 3] if kname == "poly" else [1]
            errs = [
                (g, d, error(Xtr, ytr, g, 1.0, "kfold", kernel=kname, degree=d, seed=seed))
                for g in GAMMAS
                for d in degrees
            ]
            g, d, _ = min(errs, key=lambda r: (r[2], -r[0]))
            model = LSSVM(g, kname, degree=d).fit(Xtr, ytr)
            params = {"gamma": float(g)} | ({"degree": d} if kname == "poly" else {})
        acc, auc = test_scores(model, Xte, yte)
        kernels[kname] = {
            "params": params,
            "test_accuracy": acc,
            "test_auc": auc,
            "seconds": round(time.perf_counter() - t0, 2),
        }
        if kname == "rbf":
            fpr, tpr, _ = roc_curve(yte, model.decision_function(Xte)[:, 0])
            kernels[kname]["roc"] = (fpr.tolist(), tpr.tolist())
    out["kernels"] = kernels

    # 2. error estimates for the RBF grid
    strategies = {}
    for method in ["split", "kfold", "loo"]:
        res = heat if method == "kfold" else grid_search(Xtr, ytr, GAMMAS, s2, method, seed=seed)
        acc, auc = test_scores(LSSVM(res.gamma, "rbf", res.sig2).fit(Xtr, ytr), Xte, yte)
        strategies[method] = {
            "gamma": res.gamma,
            "sig2": res.sig2,
            "estimated_error": res.error,
            "test_accuracy": acc,
            "seconds": round(res.seconds, 2),
            "table": res.table,
        }
    out["strategies"] = strategies

    # 3. grid vs simplex, both on 10-fold CV
    simp = simplex_search(Xtr, ytr, (1.0, median_sig2(Xtr)), "kfold", seed=seed)
    acc, _ = test_scores(LSSVM(simp.gamma, "rbf", simp.sig2).fit(Xtr, ytr), Xte, yte)
    out["search"] = {
        "grid": {
            "evaluations": heat.evaluations,
            "cv_error": heat.error,
            "seconds": round(heat.seconds, 2),
            "test_accuracy": strategies["kfold"]["test_accuracy"],
        },
        "simplex": {
            "evaluations": simp.evaluations,
            "cv_error": simp.error,
            "seconds": round(simp.seconds, 2),
            "test_accuracy": acc,
            "gamma": simp.gamma,
            "sig2": simp.sig2,
        },
    }

    # 4. scikit-learn references, same 10-fold CV
    svc = GridSearchCV(SVC(kernel="rbf"), {"C": GAMMAS, "gamma": 1.0 / s2}, cv=10).fit(Xtr, ytr)
    lr = GridSearchCV(LogisticRegression(max_iter=5000), {"C": GAMMAS}, cv=10).fit(Xtr, ytr)
    out["references"] = {
        "sklearn SVC (RBF)": dict(zip(["test_accuracy", "test_auc"], test_scores(svc.best_estimator_, Xte, yte))),
        "logistic regression": dict(zip(["test_accuracy", "test_auc"], test_scores(lr.best_estimator_, Xte, yte))),
    }
    plot_heatmaps(name, strategies)
    return out


def plot_heatmaps(name: str, strategies: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), layout="constrained")
    titles = {"split": "Random split", "kfold": "10-fold CV", "loo": "Leave-one-out"}
    for ax, (method, r) in zip(axes, strategies.items()):
        t = np.array(r["table"])
        gs, ss = np.unique(t[:, 0]), np.unique(t[:, 1])
        grid = t[:, 2].reshape(len(gs), len(ss))
        im = ax.imshow(grid, origin="lower", aspect="auto", cmap="viridis_r", vmin=0, vmax=min(0.5, grid.max()))
        ax.set_xticks(range(len(ss)), [f"{v:.0e}" for v in ss], rotation=60, fontsize=6)
        ax.set_yticks(range(len(gs)), [f"{v:.0e}" for v in gs], fontsize=6)
        bi = np.argwhere((gs == r["gamma"])[:, None] & (ss == r["sig2"])[None, :])[0]
        ax.plot(bi[1], bi[0], "r*", ms=9)
        ax.set_title(f"{titles[method]} (best {r['estimated_error']:.3f})")
        ax.set_xlabel("sig2")
        ax.set_ylabel("gamma")
    fig.colorbar(im, ax=axes, label="estimated error", shrink=0.9)
    fig.suptitle(f"{name}: RBF LS-SVM, estimated error for each setting", fontsize=9)
    data.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(data.FIGURE_DIR / f"heatmap_{name}.png", dpi=150)
    plt.close(fig)


def plot_roc(results: dict) -> None:
    fig, ax = plt.subplots(figsize=(4, 3.6), layout="constrained")
    for name, r in results.items():
        fpr, tpr = r["kernels"]["rbf"]["roc"]
        ax.plot(fpr, tpr, label=f"{name} (AUC {r['kernels']['rbf']['test_auc']:.3f})")
    ax.plot([0, 1], [0, 1], ":", color="grey")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("RBF LS-SVM on the test sets")
    ax.legend(frameon=False)
    fig.savefig(data.FIGURE_DIR / "roc_small.png", dpi=150)
    plt.close(fig)


def write_markdown(results: dict) -> str:
    lines = ["# Part 1: small tabular datasets", ""]
    for name, r in results.items():
        lines += [
            f"## {name} ({r['n_train']} train, {r['n_test']} test, {r['features']} features)",
            "",
            "| Model | Test accuracy | Test AUC |",
            "|---|---|---|",
        ]
        for k, v in r["kernels"].items():
            lines.append(f"| LS-SVM, {k} kernel | {v['test_accuracy']:.3f} | {v['test_auc']:.3f} |")
        for k, v in r["references"].items():
            lines.append(f"| {k} | {v['test_accuracy']:.3f} | {v['test_auc']:.3f} |")
        lines += [
            "",
            "| Error estimate | Chosen gamma | Chosen sig2 | Estimated error | Test accuracy | Seconds |",
            "|---|---|---|---|---|---|",
        ]
        for k, v in r["strategies"].items():
            lines.append(
                f"| {k} | {v['gamma']:.3g} | {v['sig2']:.3g} | {v['estimated_error']:.3f} | "
                f"{v['test_accuracy']:.3f} | {v['seconds']} |"
            )
        g, s = r["search"]["grid"], r["search"]["simplex"]
        lines += [
            "",
            f"Grid search: {g['evaluations']} settings, CV error {g['cv_error']:.3f}, {g['seconds']} s. "
            f"Simplex: {s['evaluations']} settings, CV error {s['cv_error']:.3f}, {s['seconds']} s.",
            "",
        ]
    text = "\n".join(lines)
    (data.REPORT_DIR / "small.md").write_text(text, encoding="utf-8")
    return text


def run(datasets=("breast", "diabetes"), seed: int = 42, loader=data.tabular) -> dict:
    results = {name: run_dataset(name, *loader(name, seed=seed), seed=seed) for name in datasets}
    plot_roc(results)
    data.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    slim = json.loads(json.dumps(results))
    for r in slim.values():
        r["kernels"]["rbf"].pop("roc", None)
        for s in r["strategies"].values():
            s.pop("table", None)
    (data.REPORT_DIR / "small.json").write_text(json.dumps(slim, indent=2), encoding="utf-8")
    print(write_markdown(results))
    return results


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", default=["breast", "diabetes"])
    run(p.parse_args(argv).datasets)


if __name__ == "__main__":
    main()
