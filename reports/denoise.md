# Part 3: rebuilding noisy images

PCA and kernel PCA fitted on 2,000 clean training images, components picked on 200 validation images, scored on 1,000 test images. Classifiers trained on 20,000 clean images.

Accuracy on clean test images: LS-SVM 0.861, CNN 0.926.

| Noise | Images | Components | MSE | PSNR (dB) | LS-SVM | CNN |
|---|---|---|---|---|---|---|
| 0.25 | Noisy |  | 0.0381 | 14.2 | 0.811 | 0.276 |
| 0.25 | PCA rebuild | 128 | 0.0172 | 17.6 | 0.832 | 0.656 |
| 0.25 | Kernel PCA rebuild | 256, sig2 x1 | 0.0141 | 18.5 | 0.838 | 0.739 |
| 0.5 | Noisy |  | 0.1177 | 9.3 | 0.429 | 0.135 |
| 0.5 | PCA rebuild | 32 | 0.0368 | 14.3 | 0.629 | 0.300 |
| 0.5 | Kernel PCA rebuild | 128, sig2 x1 | 0.0318 | 15.0 | 0.646 | 0.401 |
| 0.75 | Noisy |  | 0.1870 | 7.3 | 0.177 | 0.120 |
| 0.75 | PCA rebuild | 16 | 0.0539 | 12.7 | 0.356 | 0.178 |
| 0.75 | Kernel PCA rebuild | 128, sig2 x1 | 0.0520 | 12.8 | 0.363 | 0.211 |
