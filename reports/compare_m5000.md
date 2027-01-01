# Part 2: fixed-size LS-SVM vs CNN on Fashion-MNIST

Test set: 10,000 images. Prototypes for the LS-SVM: up to 5,000.

| Training images | Fixed-size LS-SVM | Exact LS-SVM | CNN | McNemar p |
|---|---|---|---|---|
| 60,000 | 87.9% (87.2% to 88.5%) |  | 93.6% (93.1% to 94.1%) | <0.001 |

| Training images | Model | Train s | Tune s | Predict ms / 1,000 | Size MB |
|---|---|---|---|---|---|
| 60,000 | Fixed-size LS-SVM | 198.1 | 25 | 129 | 15.9 |
| 60,000 | CNN | 61.5 |  | 23 | 1.9 |
CNN trained on cuda:0.
