# Stage 4 prototype results

**Historical, superseded implementation:** the values below were produced before
the Stage 4 correctness fixes. The original discretizer could split equal values
by row order and erase missingness for constant continuous variables; inner
cross-validation also ignored repeated groups. Do not use these numbers as current
validated results or as evidence for the interpretations below. Preserve the
original report/artifacts for audit and regenerate into a new output directory
using the [current methodology](stage4_prototype.md). No corrected numerical
results have been substituted here. The referenced original run artifacts were
not available in the checkout during the review.

A fresh corrected run has now completed; see the
[correction and verification report](stage4_corrections.md) for its verified
aggregate results. This document retains the original report for historical audit.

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

## Descriptive interpretation of meta-features

These values describe the selected predictors and observed labels in these
training partitions. They do not establish causal relationships, clinical
importance, or a general reason that one classifier should win on other surveys.
The predictor sets, populations, coding schemes and target wording differ between
the two tasks, so cross-task comparisons are exploratory.

- **Feature-target mutual information:** NHANES has higher mean (0.012592 bits)
  and maximum (0.098059 bits) feature-target MI than NHIS (0.009791 and 0.059816
  bits). Under this discretization, the selected NHANES features show more average
  and strongest-single-feature association with the reported-history label. These
  are associations, not effect sizes or evidence of temporal prediction.
- **Pairwise feature mutual information:** NHANES has substantially higher mean
  pairwise MI (0.058926 versus 0.019326 bits), indicating more dependence or
  redundant information among its selected, discretized predictors. This is
  compatible with its overlapping examination and questionnaire measures; it does
  not identify which specific variables are redundant.
- **Conditional feature MI given the target:** The corresponding NHANES value is
  also higher (0.066530 versus 0.019091 bits). Thus, more of its predictor-pair
  dependence remains after conditioning on the observed target label. This is a
  descriptive dependence measure, not a test of conditional independence.
- **Conditional feature-target MI:** NHANES has higher mean `I(X_i; y | X_j)`
  (0.020197 versus 0.009556 bits), suggesting that, on average, one selected
  feature retains more label-associated information after another selected feature
  is accounted for. It is not a measure of a feature's causal or incremental
  clinical value.
- **Target entropy:** NHIS has lower target entropy (0.511183 versus 0.640243
  bits), consistent with its more imbalanced retained target distribution: 11.4%
  yes versus 16.2% yes for NHANES. Entropy here measures label uncertainty, not
  dataset difficulty by itself.
- **Mean feature entropy:** NHANES has greater mean feature entropy (1.852483
  versus 1.164294 bits), meaning more marginal variation across the selected,
  discretized feature values. Differences in coding, category counts and
  discretization contribute to this quantity, so it is not a direct measure of
  data quality or information content.
- **Class-conditional Jensen-Shannon divergence:** NHIS is slightly higher
  (0.024108 versus 0.022787 bits), which means that its feature distributions are
  marginally more separated between the two observed target classes on average.
  The small difference should not be interpreted as a classifier-performance
  explanation, particularly because the feature sets differ.

## Logistic selector status

The selector was correctly not fitted: binary logistic regression needs examples
of both winner labels, but Random Forest won every ROC-AUC comparison. Assigning
a false GaussianNB win merely to fit the model would invalidate the prototype.
Additional reviewed tasks whose ROC-AUC winner differs are required before this
specific meta-classifier can be trained on observed labels.

The local run used Python 3.11.9, seed 42, and five folds. The Stage 4 source used
for this run is captured in commit `4eeb219`; its local generated artifacts are
not committed.
