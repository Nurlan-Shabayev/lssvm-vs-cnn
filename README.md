# LS-SVM vs CNN

[![CI](https://github.com/Nurlan-Shabayev/lssvm-vs-cnn/actions/workflows/ci.yml/badge.svg)](https://github.com/Nurlan-Shabayev/lssvm-vs-cnn/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-from%20scratch-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CNN-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Least-squares support vector machines written from scratch in NumPy, then put against a small convolutional network on Fashion-MNIST. The question is a practical one: when is a kernel method enough, and what does a deep network buy you in accuracy, training time and model size?

- **Part 1, small tabular data.** LS-SVM with linear, polynomial and RBF kernels on breast cancer and diabetes data. It compares three ways to estimate the error when tuning (random split, 10-fold cross-validation, exact leave-one-out) and two ways to search (grid, simplex).
- **Part 2, images.** A fixed-size LS-SVM, which scales to 60,000 images, against a CNN, trained on 1,000 to 60,000 images.
- **Part 3, noisy images.** Kernel PCA written from scratch rebuilds noisy clothing images, against plain PCA. Then both classifiers try to recognise the noisy and the rebuilt images.

## Results

### Part 2: Fashion-MNIST

Test accuracy on the 10,000 official test images, with 95% bootstrap intervals. The CNN trained on a laptop RTX 3050.

| Training images | Fixed-size LS-SVM | Exact LS-SVM | CNN |
|---|---|---|---|
| 1,000 | 81.1% (80.4 to 81.9) | 81.1% (80.4 to 81.9) | **84.1%** (83.4 to 84.8) |
| 5,000 | 84.6% (83.9 to 85.3) | 85.2% (84.5 to 85.9) | **88.9%** (88.2 to 89.5) |
| 20,000 | 85.9% (85.2 to 86.6) | | **92.0%** (91.5 to 92.5) |
| 60,000 | 86.5% (85.9 to 87.2) | | **93.6%** (93.1 to 94.1) |

![Learning curve](reports/figures/learning_curve.png)

- **The CNN wins at every size, and the gap grows with the data**: 3 points at 1,000 images, 7 points at 60,000. Every difference is significant (exact McNemar test, p < 0.001).
- **The LS-SVM levels off.** From 5,000 to 60,000 images it gains only 2 points. With 2,000 prototypes on raw pixels, it cannot use the extra data the way the CNN's learned filters can.
- **Fixed-size costs little accuracy.** At 5,000 images it is 0.6 points below the exact LS-SVM.
- **It only pays off in time on large sets.** Up to 5,000 images the exact LS-SVM trains faster (1.1 s against 17 s, most of it spent choosing prototypes). At 60,000 images, where the exact model would need a 29 GB matrix, the fixed-size one trains in 34 s against 62 s for the CNN.
- **The CNN is smaller and faster at prediction**: 1.9 MB against 6.4 MB, and 23 ms against 53 ms per 1,000 images.
- **Entropy-chosen prototypes did not beat random ones** here: 86.5% against 87.2%, with overlapping intervals. Maximising Rényi entropy spreads the prototypes out, which covers the pixel space but does not follow the classes.
- **Both models find shirts hardest.** The LS-SVM gets 61% of them right and the CNN 79%. Both mix them up with T-shirts, pullovers and coats.

![Confusion matrices](reports/figures/confusion_60000.png)

| 60,000 images | Fixed-size LS-SVM | CNN |
|---|---|---|
| Training time | 34 s (+ 28 s tuning) | 62 s |
| Prediction, per 1,000 images | 53 ms | 23 ms |
| Model size | 6.4 MB | 1.9 MB |

### Part 3: rebuilding noisy images

_Results to come._

### Part 1: small tabular data

Test accuracy (AUC in brackets), 70/30 split.

| Model | Breast cancer (171 test patients) | Diabetes (231 test patients) |
|---|---|---|
| LS-SVM, linear | 0.942 (0.992) | 0.740 (0.839) |
| LS-SVM, polynomial | 0.930 (0.981) | 0.745 (0.815) |
| LS-SVM, RBF | 0.953 (0.996) | 0.740 (0.829) |
| scikit-learn SVC, RBF | 0.959 (0.996) | 0.740 (0.835) |
| Logistic regression | **0.982** (0.997) | 0.745 (0.838) |

- **The from-scratch LS-SVM matches scikit-learn's SVM** within one test patient on both datasets.
- **Kernels barely matter here.** On diabetes every model lands near 74%, so a linear model is enough. On breast cancer, logistic regression is best. The test sets are small, so a one or two point gap is two or three patients.
- **Exact leave-one-out is the cheapest honest estimate.** Over the same 99 settings it took 0.9 s on breast cancer and 2.1 s on diabetes, against 4.9 s and 10.5 s for 10-fold CV, and chose the same or a better setting.
- **Simplex needs about a third of the fits.** It tried 28 and 31 settings against 99 for the grid, and reached a lower CV error on both datasets.

![Tuning heatmaps, breast cancer](reports/figures/heatmap_breast.png)

Full numbers: [`reports/compare.md`](reports/compare.md), [`reports/denoise.md`](reports/denoise.md), [`reports/small.md`](reports/small.md).

## How it works

**LS-SVM.** An SVM that solves one linear system instead of a quadratic program:

```
[ 0   1ᵀ        ] [b]   [0]
[ 1   K + I/γ   ] [α] = [y]
```

K is the kernel matrix and γ the regularisation. `lssvm.model.LSSVM` factorises `K + I/γ` once with Cholesky and solves for all classes at once (one-vs-rest). The tests check the answer against the equations and against refitting.

**Leave-one-out for free.** For LS-SVM, the residual of point i when it is left out is `αᵢ / [H⁻¹]ᵢᵢ`, with H the matrix above. So exact leave-one-out costs one inverse instead of n refits. The tests compare it with 40 refits and get the same numbers.

**Tuning.** `lssvm.tuning` estimates the error by random split, k-fold or leave-one-out, and searches a log-spaced grid or runs Nelder-Mead simplex on log γ and log σ². The heatmaps show the error surface each estimate sees.

**Fixed-size LS-SVM.** The full kernel matrix for 60,000 images would take 29 GB. `lssvm.fixed_size` instead:
1. picks M prototype images (2,000 by default) that maximise the quadratic Rényi entropy of their kernel matrix, so they cover the data well. Each swap only changes one row of the matrix, so a step costs O(M·d).
2. builds the Nyström feature map φ(x) = Λ^-½ Uᵀ k(x, prototypes).
3. solves the same regularised least squares in that M-dimensional space, in batches, in O(n·M²) time. With M = n it gives exactly the full LS-SVM, which the tests check.

After training, the projection and weights are folded into one matrix, so the model that predicts is just 2,000 prototype images plus a 2,000 × 10 weight matrix.

**CNN.** Two convolution blocks (32 and 64 channels) and a 128-unit layer, about 0.4 M parameters, trained with AdamW and a one-cycle schedule. It uses the GPU when there is one.

**Kernel PCA denoising.** `lssvm.kpca` centres the kernel matrix of 2,000 clean training images and keeps its top eigenvectors. A noisy image is projected onto the first q of them, which keeps the main patterns and drops most of the noise. The projection lives in feature space, so it has to be turned back into an image: the pre-image is found with the fixed-point iteration of Mika et al., which is a weighted average of training images, repeated until it settles. Plain PCA does the same with a linear projection. The number of components and the kernel width are chosen on separate validation images for each noise level, and the test images are only used for the final scores.

**A fair comparison.** For each training size, both models see exactly the same images: 90% to fit and 10% to choose settings (γ and σ² for the LS-SVM, the best epoch for the CNN). Both are scored on the official 10,000 test images, with 95% bootstrap intervals and an exact McNemar test on the same test images. Up to 5,000 images the exact LS-SVM runs too, to show what the fixed-size version gives up. A second fixed-size run with random prototypes shows what the entropy selection adds.

## Design choices

| Problem | What the repo does |
|---|---|
| A quadratic program is slow to solve | LS-SVM: one symmetric linear system, one Cholesky for all classes |
| Cross-validation means many refits | Exact leave-one-out from one matrix inverse |
| Grid search wastes fits | Nelder-Mead simplex on the log parameters, compared with the grid |
| The full kernel matrix does not fit in memory | Fixed-size LS-SVM: entropy-chosen prototypes, Nyström features, batched solve |
| Comparing models on different data is unfair | Same images, same split and same test set for both models |
| A small gap can be noise | Bootstrap intervals and exact McNemar tests |
| "From scratch" code can be quietly wrong | Tests against the equations, against refitting, and against the exact model |

## Quick start

```bash
pip install -e ".[dev]"            # PyTorch too: pip install torch (with CUDA if you have a GPU)

python -m lssvm.small              # Part 1, about a minute
python -m lssvm.compare            # Part 2, downloads Fashion-MNIST (about 30 MB) the first time
python -m lssvm.compare --sizes 1000 5000    # a quicker Part 2
python -m lssvm.denoise            # Part 3
python -m lssvm.compare --sizes 60000 --m 5000 --tag m5000 --no-ablation   # Part 2 with 5,000 prototypes
```

Reports go to `reports/` and figures to `reports/figures/`. Tests run offline on small fake data: `pytest -q`.

## Project layout

```
src/lssvm/
  kernels.py     RBF, polynomial and linear kernels
  model.py       LS-SVM classifier, one-vs-rest, exact fast leave-one-out
  tuning.py      split, k-fold and LOO error; grid and simplex search
  fixed_size.py  Rényi entropy prototypes, Nyström map, batched primal solve
  cnn.py         small PyTorch CNN, training and prediction
  data.py        breast cancer, Pima diabetes, Fashion-MNIST
  small.py       Part 1 experiments
  compare.py     Part 2 experiments
  kpca.py        linear PCA and kernel PCA denoising, fixed-point pre-image
  denoise.py     Part 3 experiments
tests/           unit tests and end-to-end runs on fake data
```

## Data

- **Breast cancer** (Wisconsin diagnostic, 569 patients, 30 features), built into scikit-learn.
- **Pima Indians diabetes** (768 patients, 8 features), from OpenML.
- **Fashion-MNIST** (70,000 28×28 clothing images, 10 classes), from OpenML. The first 60,000 are the official training set and the last 10,000 the test set.

The tabular sets are split 70/30 with a fixed seed and standardised on the training part.

## References

- J. A. K. Suykens and J. Vandewalle, Least squares support vector machine classifiers, *Neural Processing Letters*, 1999.
- J. A. K. Suykens, T. Van Gestel, J. De Brabanter, B. De Moor and J. Vandewalle, *Least Squares Support Vector Machines*, World Scientific, 2002 (fixed-size LS-SVM and entropy-based prototype selection).
- B. Schölkopf, A. Smola and K.-R. Müller, Nonlinear component analysis as a kernel eigenvalue problem, *Neural Computation*, 1998.
- S. Mika, B. Schölkopf, A. Smola, K.-R. Müller, M. Scholz and G. Rätsch, Kernel PCA and de-noising in feature spaces, *NeurIPS*, 1999.
- C. K. I. Williams and M. Seeger, Using the Nyström method to speed up kernel machines, *NeurIPS*, 2001.
- G. C. Cawley and N. L. C. Talbot, Fast exact leave-one-out cross-validation of sparse least-squares support vector machines, *Neural Networks*, 2004.
- H. Xiao, K. Rasul and R. Vollgraf, Fashion-MNIST: a novel image dataset for benchmarking machine learning algorithms, 2017.

## Limitations

- The LS-SVM works on raw pixels. Features like HOG, or a CNN's own features, would help it a lot, but then it would no longer be a comparison of the two approaches as they are.
- One run per setting. The CNN's result changes a little with the seed, and the intervals only cover the test set, not training.
- The tuning grid for the image part is small (3 values of γ and 3 of σ²) to keep the run under half an hour.
- The tabular test sets are small (171 and 231 patients), so their differences are within a few patients.

## License

MIT.
