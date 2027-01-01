# Part 1: small tabular datasets

## breast (398 train, 171 test, 30 features)

| Model | Test accuracy | Test AUC |
|---|---|---|
| LS-SVM, linear kernel | 0.942 | 0.992 |
| LS-SVM, poly kernel | 0.930 | 0.981 |
| LS-SVM, rbf kernel | 0.953 | 0.996 |
| sklearn SVC (RBF) | 0.959 | 0.996 |
| logistic regression | 0.982 | 0.997 |

| Error estimate | Chosen gamma | Chosen sig2 | Estimated error | Test accuracy | Seconds |
|---|---|---|---|---|---|
| split | 1e+03 | 416 | 0.025 | 0.953 | 0.34 |
| kfold | 1e+03 | 416 | 0.023 | 0.953 | 4.88 |
| loo | 316 | 416 | 0.023 | 0.971 | 0.93 |

Grid search: 99 settings, CV error 0.023, 4.88 s. Simplex: 28 settings, CV error 0.020, 1.26 s.

## diabetes (537 train, 231 test, 8 features)

| Model | Test accuracy | Test AUC |
|---|---|---|
| LS-SVM, linear kernel | 0.740 | 0.839 |
| LS-SVM, poly kernel | 0.745 | 0.815 |
| LS-SVM, rbf kernel | 0.740 | 0.829 |
| sklearn SVC (RBF) | 0.740 | 0.835 |
| logistic regression | 0.745 | 0.838 |

| Error estimate | Chosen gamma | Chosen sig2 | Estimated error | Test accuracy | Seconds |
|---|---|---|---|---|---|
| split | 316 | 1.33e+03 | 0.210 | 0.749 | 0.8 |
| kfold | 1 | 13.3 | 0.214 | 0.740 | 10.49 |
| loo | 1 | 13.3 | 0.212 | 0.740 | 2.07 |

Grid search: 99 settings, CV error 0.214, 10.49 s. Simplex: 31 settings, CV error 0.206, 3.55 s.
