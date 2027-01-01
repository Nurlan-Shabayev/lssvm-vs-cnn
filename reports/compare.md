# Part 2: fixed-size LS-SVM vs CNN on Fashion-MNIST

Test set: 10,000 images. Prototypes for the LS-SVM: up to 2,000.

| Training images | Fixed-size LS-SVM | Exact LS-SVM | CNN | McNemar p |
|---|---|---|---|---|
| 1,000 | 81.1% (80.4% to 81.9%) | 81.1% (80.4% to 81.9%) | 84.1% (83.4% to 84.8%) | <0.001 |
| 5,000 | 84.6% (83.9% to 85.3%) | 85.2% (84.5% to 85.9%) | 88.9% (88.2% to 89.5%) | <0.001 |
| 20,000 | 85.9% (85.2% to 86.6%) |  | 92.0% (91.5% to 92.5%) | <0.001 |
| 60,000 | 86.5% (85.9% to 87.2%) |  | 93.6% (93.1% to 94.1%) | <0.001 |

| Training images | Model | Train s | Tune s | Predict ms / 1,000 | Size MB |
|---|---|---|---|---|---|
| 1,000 | Fixed-size LS-SVM | 0.2 | 2 | 27 | 2.9 |
| 1,000 | Exact LS-SVM | 0.0 |  | 31 | 2.9 |
| 1,000 | CNN | 5.3 |  | 23 | 1.9 |
| 5,000 | Fixed-size LS-SVM | 17.4 | 4 | 58 | 6.4 |
| 5,000 | Exact LS-SVM | 1.1 |  | 144 | 14.3 |
| 5,000 | CNN | 20.6 |  | 22 | 1.9 |
| 20,000 | Fixed-size LS-SVM | 28.0 | 10 | 53 | 6.4 |
| 20,000 | CNN | 20.7 |  | 22 | 1.9 |
| 60,000 | Fixed-size LS-SVM | 33.8 | 28 | 53 | 6.4 |
| 60,000 | CNN | 62.0 |  | 23 | 1.9 |

Prototype choice at 60,000 images: entropy 86.5%, random 87.2% (86.5% to 87.8%).
CNN trained on cuda:0.
