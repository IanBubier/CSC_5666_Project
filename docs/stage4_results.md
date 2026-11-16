# Stage 4 prototype results

This is an aggregate summary of the local prototype run. Its source artifacts
remain local under `outputs/prototype_run1/` and are intentionally excluded from
Git. The run used the two separately prepared diabetes-history tasks, the saved
80/20 task partitions, and five stratified folds within each training partition.
It does not pool NHANES and NHIS respondents or support a general classifier
selection claim.

The run used Random Forest (200 trees, balanced classes) and GaussianNB. The
selection metric was validation ROC-AUC. Values below are arithmetic means and
sample standard deviations across the five validation folds.

| Dataset | Classifier | ROC-AUC | Average precision | Balanced accuracy |
|---|---|---:|---:|---:|
| NHANES 2017-2018 diabetes history | Random Forest | 0.8329 +/- 0.0108 | 0.4841 +/- 0.0140 | 0.6672 +/- 0.0065 |
| NHANES 2017-2018 diabetes history | GaussianNB | 0.7493 +/- 0.0218 | 0.3468 +/- 0.0289 | 0.6909 +/- 0.0184 |
| NHIS 2024 diabetes history | Random Forest | 0.8315 +/- 0.0066 | 0.3717 +/- 0.0173 | 0.6368 +/- 0.0130 |
| NHIS 2024 diabetes history | GaussianNB | 0.7688 +/- 0.0030 | 0.2622 +/- 0.0040 | 0.7054 +/- 0.0043 |

Random Forest had higher validation ROC-AUC and average precision in all ten
folds. GaussianNB had higher balanced accuracy in both tasks. The pre-specified
ROC-AUC rule therefore labels all ten fold-level meta-examples `random_forest`.

## Held-out test performance

These are one-time descriptive scores from models fit on each complete saved
training partition. They were not used to calculate meta-features or select a
classifier.

| Dataset | Classifier | Test rows | ROC-AUC | Average precision | Balanced accuracy |
|---|---|---:|---:|---:|---:|
| NHANES 2017-2018 diabetes history | Random Forest | 1,079 | 0.8176 | 0.3867 | 0.6496 |
| NHANES 2017-2018 diabetes history | GaussianNB | 1,079 | 0.7295 | 0.3130 | 0.6698 |
| NHIS 2024 diabetes history | Random Forest | 6,521 | 0.8343 | 0.3566 | 0.6358 |
| NHIS 2024 diabetes history | GaussianNB | 6,521 | 0.7713 | 0.2650 | 0.7066 |

## Training-fold meta-feature means

All information quantities are in bits. Continuous predictors were discretized
into equal-frequency bins within each fold-training partition; missingness was
represented as a category.

| Dataset | Mean feature-target MI | Max feature-target MI | Mean pairwise feature MI | Mean conditional feature MI given target | Mean conditional feature-target MI | Target entropy | Mean feature entropy | Mean class-conditional JS divergence |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NHANES 2017-2018 | 0.012592 | 0.098059 | 0.058926 | 0.066530 | 0.020197 | 0.640243 | 1.852483 | 0.022787 |
| NHIS 2024 | 0.009791 | 0.059816 | 0.019326 | 0.019091 | 0.009556 | 0.511183 | 1.164294 | 0.024108 |

## Logistic selector status

The selector was correctly not fitted: binary logistic regression needs examples
of both winner labels, but Random Forest won every ROC-AUC comparison. Assigning
a false GaussianNB win merely to fit the model would invalidate the prototype.
Additional reviewed tasks whose ROC-AUC winner differs are required before this
specific meta-classifier can be trained on observed labels.

The local run used Python 3.11.9, seed 42, and five folds. The Stage 4 source used
for this run is captured in commit `4eeb219`; its local generated artifacts are
not committed.
