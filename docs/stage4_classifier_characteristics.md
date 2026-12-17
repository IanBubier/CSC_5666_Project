# Stage 4: dataset characteristics and base-classifier behavior

This report addresses the project question at the **base-classifier** level:
which measured characteristics of a classification task may be associated with
one classifier configuration performing better than another? It does not report
meta-classifier generalization. The task rows are related—multiple targets and
predictor sets are built from the same survey releases—so all associations below
are exploratory hypotheses for a future source-group-held-out analysis.

## Experiment

The comparison uses 108 binary survey classification tasks: 18 releases, three
diagnosis-history targets, and two predictor sets. Every configuration was fit
only on each task's saved training partition. Five-fold inner cross-validation
was used for configuration comparisons; the saved test partitions below are a
descriptive check, not data used to choose a configuration.

The original controlled configurations were specified before their benchmark
runs. The pairwise-interaction Logistic Regression was a later, explicitly
exploratory mechanism check and was not added to the meta-selector:

| Model family | Default configuration | Controlled alternate | What the contrast probes |
|---|---|---|---|
| GaussianNB | default variance smoothing | `var_smoothing=1e-7` | Sensitivity to noisy class-conditional variance estimates. |
| Logistic Regression | L2 regularization, `C=1` | `C=10`, `C=0.1`, and `C=0.01` | Whether either less or substantially more coefficient shrinkage changes an additive model's generalization. |
| Logistic Regression | additive encoded predictors | additive terms plus all pairwise encoded-feature interactions | Whether explicit pairwise effects reproduce tree-model behavior. |
| Random Forest | 200 unrestricted trees | 200 trees, `max_depth=6`, `min_samples_leaf=5` | Whether lower-complexity nonlinear rules generalize better than deeper trees. |
| XGBoost | — | 200 shallow boosted trees | Whether sequential low-order tree effects improve ranking beyond an additive model. |

## Aggregate descriptive results

Values are arithmetic means across the 108 saved held-out test tasks. ROC-AUC
and average precision evaluate score ranking; balanced accuracy evaluates the
classifier's default hard decision rule and gives equal weight to sensitivity and
specificity.

| Configuration | ROC-AUC | Average precision | Balanced accuracy |
|---|---:|---:|---:|
| GaussianNB | 0.7020 | 0.3551 | 0.5728 |
| GaussianNB, stronger smoothing | 0.7020 | 0.3551 | 0.5728 |
| Logistic Regression | 0.7171 | 0.3750 | 0.6647 |
| Logistic Regression, weaker L2 (`C=10`) | 0.7171 | 0.3750 | 0.6646 |
| Logistic Regression, stronger L2 | 0.7171 | 0.3749 | 0.6648 |
| Logistic Regression, much stronger L2 (`C=0.01`) | 0.7165 | 0.3731 | 0.6649 |
| Logistic Regression, all pairwise encoded-feature interactions | 0.7144 | 0.3722 | 0.6605 |
| Random Forest | 0.6587 | 0.3188 | 0.6023 |
| Random Forest, shallow/regularized | 0.7151 | 0.3793 | 0.6628 |
| XGBoost, shallow | 0.7149 | 0.3790 | 0.5663 |

## What the controlled contrasts suggest

### 1. Random Forest benefits from constrained complexity

The shallow/regularized forest improves over the original forest by 0.0564
ROC-AUC, 0.0605 average precision, and 0.0605 balanced accuracy. It nearly
matches Logistic Regression on all three aggregate metrics. This is consistent
with the following hypothesis: these survey tasks may contain useful nonlinear
or interaction-like effects, but the unrestricted forest is too variable for the
available sample sizes and predictor sets. A smaller depth and larger leaf size
can retain broad nonlinear splits while reducing unstable, highly specific ones.

The follow-up ablation isolates the two changes. On saved-test averages,
depth-limiting alone raises ROC-AUC from 0.6587 to 0.7130, average precision from
0.3188 to 0.3768, and balanced accuracy from 0.6023 to 0.6603. Enlarging leaves
alone also helps (0.6994 ROC-AUC, 0.3627 average precision, and 0.6494 balanced
accuracy), but less. Combining both settings gives the strongest result (0.7151,
0.3793, and 0.6628, respectively). Thus, reduced tree depth accounts for most
of the observed improvement; the larger-leaf constraint provides a smaller,
compatible additional gain. This supports a capacity-control interpretation:
these tasks appear to benefit from low-order nonlinear splits but not from the
full complexity of unrestricted trees.

The same ablation can be related directly to the training-partition
meta-features. Using each variant's mean inner-CV ROC-AUC minus the default
forest's score, adjusted for target family and predictor-set size, the depth-only
gain is largest on tasks with lower conditional feature-target MI (adjusted rank
correlation -0.615, 95% release-bootstrap interval [-0.682, -0.473]) and lower
maximum feature-target MI (-0.585, [-0.663, -0.427]). The larger-leaf-only gain
shows the same direction, though somewhat smaller (-0.536 and -0.487,
respectively). All 108 tasks have positive regularization gains in the inner-CV
comparison. This is consistent with unrestricted trees being especially variable
when apparent individual or incremental feature-target signal is weak; it is not
evidence of a causal data-generating mechanism.

### 2. The additive Logistic Regression signal is robust across a modest L2 range

The Logistic Regression sensitivity check spans weaker regularization (`C=10`),
the default (`C=1`), stronger regularization (`C=0.1`), and much stronger
regularization (`C=0.01`). Mean saved-test ROC-AUC is effectively unchanged from
`C=10` through `C=0.1` (0.7171, 0.7171, and 0.7171, respectively), while the
much stronger setting falls slightly to 0.7165 and reduces average precision to
0.3731. Thus, the initial null result is not just a one-point comparison: these
data appear to lie on a broad, stable portion of the regularization curve.

This is plausible because the task formulations use relatively few reviewed
predictors and have thousands of training respondents per task. The default
scikit-learn Logistic Regression already applies L2 shrinkage, so its coefficient
estimates may not be variable enough for more shrinkage to improve ranking.
Very strong shrinkage instead begins to suppress useful additive effects. The
result does not mean L2 regularization is generally unhelpful, nor does it prove
the data-generating process is linear; rather, within this predictor set and
sample-size regime, `C=1` is already near a performance plateau. A shallow forest
still has similar ranking performance.

### 3. Pairwise interactions alone do not reproduce the forest pattern

To test whether the forest's relative advantage could be explained simply by
explicit pairwise effects, we fit an additional L2-regularized Logistic
Regression containing all pairwise interactions among the fold-locally encoded
predictors. The representation was kept sparse, and interactions were created
inside each training fold. This model did not improve on the additive Logistic
Regression: mean saved-test ROC-AUC was 0.7144 rather than 0.7171, and it had a
higher saved-test ROC-AUC on 42 of 108 tasks. Its mean inner-CV ROC-AUC
difference from additive Logistic Regression was -0.0032.

Moreover, the interaction model's relative inner-CV performance was negatively
associated with pairwise feature MI (-0.434; release-bootstrap interval
[-0.582, -0.249]), conditional feature MI given target (-0.415; [-0.617,
-0.189]), and conditional feature-target MI (-0.416; [-0.563, -0.252]). Mean
feature entropy had no stable association (-0.090; [-0.230, 0.079]). Thus, this
bounded check does not support the simple explanation that the shallow forest's
relative advantage arises merely from omission of pairwise terms by Logistic
Regression. It remains compatible with nonlinear thresholds, selective rather
than exhaustive interactions, higher-order structure, or the variance reduction
supplied by tree ensembling.

### 4. GaussianNB's limitation is unlikely to be fixed by this smoothing change

The two GaussianNB configurations have identical aggregate results to four
decimal places. Thus, for this specific alternate smoothing value, unstable
variance estimates are not an obvious explanation for GaussianNB's gap from
Logistic Regression. Other aspects of its model—most importantly the
class-conditional independence and Gaussian-shape approximations after the
shared preprocessing—remain more plausible candidates for investigation.

A saved-test probability-quality check supports a more specific, though still
non-causal, version of this explanation. GaussianNB and Logistic Regression
have nearly identical mean Brier scores (0.20818 and 0.20892, respectively),
but GaussianNB has substantially higher mean log loss (1.81957 versus 0.60531)
and higher log loss on 98 of 108 tasks. GaussianNB also assigns probabilities
at or below 0.01 or at or above 0.99 to 61.3% of test respondents on average,
compared with 0.0014% for Logistic Regression. Thus, the evidence is not that
GaussianNB is uniformly worse under every proper probability score; rather, its
independence-based likelihood combination appears to produce many highly
confident probabilities that are penalized heavily when wrong. This is
consistent with overconfidence from repeated related evidence, but does not by
itself establish that feature dependence is its sole cause.

### 5. XGBoost separates ranking from hard-decision performance

Shallow XGBoost has ranking metrics comparable to the shallow forest and
Logistic Regression, but its balanced accuracy is much lower at the default
0.5 decision threshold. This pattern suggests that it can order cases usefully
without its default probability scale/threshold producing an equally useful
sensitivity-specificity trade-off. It should not be described simply as a worse
model. A fold-safe threshold analysis selected each threshold without the labels
of the fold being scored, then selected a final threshold from all training
out-of-fold probabilities before evaluating the saved test partition. Its mean
threshold was 0.204 (range 0.075–0.426). The mean saved-test balanced accuracy
rose from 0.5663 at the default threshold to 0.6623 after threshold selection;
the corresponding inner-CV values were 0.5681 and 0.6599. Thus most of the
earlier balanced-accuracy gap was a decision-rule/calibration issue, not poor
case ranking. The tuned XGBoost balanced accuracy is close to shallow RF
(0.6628) and Logistic Regression (0.6647).

As a descriptive check, selected thresholds were strongly positively associated
with the saved-test positive-class prevalence across tasks (Spearman
\(\rho=0.939\)). This pattern was not used to choose any threshold: every
threshold was selected from training-only out-of-fold probabilities. It is
nevertheless consistent with the intuitive reason that low-prevalence tasks
often need a lower cutoff to balance sensitivity and specificity.

## Task-level meta-feature leads

For each task, one descriptor vector was calculated from its full saved training
partition. For each candidate, the outcome was its mean inner-CV ROC-AUC minus
Logistic Regression's mean inner-CV ROC-AUC. We report rank correlations after
adjusting for target family and predictor-set size. The 95% intervals are from
1,000 bootstrap resamples of complete `source_group_id` survey releases, so
related tasks are never resampled as independent observations. These are still
descriptive associations, not causal effects or formal significance tests.

| Candidate minus LR ROC-AUC | Meta-feature | Adjusted rank association | 95% group-bootstrap interval | Interpretation to investigate |
|---|---|---:|---:|---|
| Shallow RF | Mean feature entropy | +0.366 | [+0.239, +0.458] | The shallow forest's relative ranking advantage is larger when predictors have more varied distributions. This is compatible with broad nonlinear splits being useful in heterogeneous feature spaces. |
| Shallow RF | Mean conditional feature MI given target | +0.178 | [+0.009, +0.350] | Conditional feature dependence has a smaller positive association with the forest's relative advantage, consistent with some value in combined feature patterns. |
| XGBoost | Mean conditional feature-target MI | -0.335 | [-0.524, -0.074] | The boosted model's relative ranking advantage is larger when this incremental-information descriptor is lower. This contradicts a simple "more conditional information favors boosting" hypothesis. |
| XGBoost | Mean pairwise feature MI | -0.324 | [-0.508, -0.101] | Greater raw feature dependence is associated with less XGBoost advantage relative to LR in this task collection, also contradicting the simplest interaction story. |
| GaussianNB | Mean conditional feature MI given target | +0.534 | [+0.334, +0.663] | GaussianNB's relative ranking deficit is smaller as this descriptor increases. This counterintuitive pattern merits target/release-specific inspection rather than a claim that dependence favors NB. |
| GaussianNB | Mean pairwise feature MI | +0.415 | [+0.218, +0.551] | The same caution applies: it is an observed conditional association, not evidence that GaussianNB's independence approximation is improved by dependence. |

Additional intervals that exclude zero occur for XGBoost's mean feature-target
MI (-0.283, [-0.468, -0.057]) and for GaussianNB's mean feature entropy
(+0.345, [+0.187, +0.475]), conditional feature-target MI (+0.329,
[+0.156, +0.432]), and maximum feature-target MI (+0.329, [+0.146,
+0.440]). These results reinforce that the patterns are model-specific. In
particular, the results do not support a universal rule that high mutual
information or feature dependence selects one tree model. That mixed pattern
explains why the current eight-descriptor selector does not reliably outperform
the strongest fixed model.

The task-level competition remains genuinely diverse: Logistic Regression beats
GaussianNB on ROC-AUC in 86 of 108 tasks; shallow RF beats Logistic Regression
in 51 of 108 ROC-AUC comparisons; and XGBoost beats Logistic Regression in 57
of 108. After fold-safe threshold selection, XGBoost beats Logistic Regression
on inner-CV balanced accuracy in 49 of 108 tasks, rather than zero with the
default threshold.

## Four-candidate, release-held-out selector check

The four ROC-AUC candidates—GaussianNB, Logistic Regression, shallow RF, and
shallow XGBoost—have 6, 33, 33, and 36 task-level inner-CV wins, respectively.
This supports fitting a multiclass selector: every leave-one-release-out training
split contains examples of all four winner labels. The selector was trained on
the other 17 releases' task descriptors and inner-CV winner labels, then used to
choose a saved-test classifier for the held-out release.

| Evaluation quantity | Result |
|---|---:|
| Selector winner-label accuracy | 0.5463 |
| Selector winner-label balanced accuracy | 0.6029 |
| Selector-chosen saved-test ROC-AUC | 0.71635 |
| Always Logistic Regression saved-test ROC-AUC | 0.71706 |
| Always shallow RF saved-test ROC-AUC | 0.71509 |
| Always shallow XGBoost saved-test ROC-AUC | 0.71485 |
| Always GaussianNB saved-test ROC-AUC | 0.70200 |

Thus, this selector evaluation is a successful pipeline and leakage-control
check, but it does **not** support the claim that the current eight descriptors
improve over the strongest fixed model: it is lower than always choosing Logistic
Regression by 0.00071 ROC-AUC. The result is still useful because it rules out a
simple claim of selector benefit under this protocol and directs the next work
toward better-defined mechanisms, more release groups, or revised descriptors.
The audit-ready generated artifact is local at
`data/reproductions/stage4_grouped_all_four_roc_auc_20261204/`; it records the
checksum-verified cached task descriptors used for this rerun.

A pre-specified sensitivity check used the smaller four-feature
`hypothesis_core` set (mean feature-target MI, mean conditional feature-target
MI, target entropy, and class-conditional Jensen-Shannon divergence) with the
same candidates and leave-one-release-out protocol. It performed worse than the
all-eight-descriptor selector: its selected saved-test ROC-AUC was 0.71441,
winner-label accuracy was 0.4074, and winner-label balanced accuracy was
0.4956. The result does not support the explanation that the all-feature
selector failed merely because four of the descriptors were redundant noise.
It is one pre-specified subset comparison, not a data-driven feature search.

### Descriptive selector weights

The selector artifact also records the standardized Logistic Regression
coefficients from each of the 18 leave-one-release-out fits, along with their
mean, median, standard deviation, and sign-consistency fraction. These are
**joint model weights**, conditional on the other seven descriptors, rather than
independent association estimates. The outer training sets overlap heavily, so
their apparent consistency is descriptive and should not be treated as a
confidence interval or hypothesis test.

The most consistent average weights agree with several direct association
results: the selector assigned shallow RF higher scores with higher feature
entropy (+0.484) and higher conditional feature MI given target (+0.471), and
assigned XGBoost lower scores with higher conditional feature MI given target
(-0.880) and pairwise feature MI (-0.668). GaussianNB received lower scores
with higher target entropy (-1.190) and feature entropy (-0.859), and higher
scores with higher class-conditional JS divergence (+1.109). These weights help
describe how the selector used the descriptors, but the selector's failure to
beat always selecting Logistic Regression means they are secondary to the
direct relative-performance association analysis.

The audit-ready coefficient outputs are in
`data/reproductions/stage4_grouped_all_four_roc_auc_coefficients_csv_20261208/` as
`selector_outer_fold_coefficients.parquet` and
`selector_coefficient_summary.parquet` (also exported as CSV).

## Next analysis required before stronger claims

1. Use complete survey-release `source_group_id` values as outer held-out groups
   when testing any descriptor-to-classifier-selection relationship.
2. Treat ROC-AUC, average precision, and thresholded balanced accuracy as
   different outcomes. For XGBoost, choose a decision threshold within inner
   folds rather than interpreting a default 0.5 threshold as intrinsic model
   quality.
3. Report comparisons by target and predictor set, plus uncertainty across
   release groups. Do not pool them as if all 108 rows were independent.
4. Only after that evaluation, decide whether an expanded meta-classifier should
   select among the configurations. Its goal would be to test these hypotheses,
   not merely to reproduce an aggregate winner.

## Artifact locations

The generated result tables are local and excluded from Git:

- `data/reproductions/stage4_all_tasks_20261203/`
- `data/reproductions/stage4_logistic_regression_20261204/`
- `data/reproductions/stage4_gnb_smoothed_20261204/`
- `data/reproductions/stage4_lr_strong_l2_20261204/`
- `data/reproductions/stage4_rf_shallow_20261204/`
- `data/reproductions/stage4_xgboost_shallow_20261204/`
- `data/reproductions/stage4_rf_depth6_20261205/`
- `data/reproductions/stage4_rf_leaf5_20261205/`
- `data/reproductions/stage4_xgboost_threshold_20261205/`
- `data/reproductions/stage4_meta_associations_roc_auc_20261205/`
- `data/reproductions/stage4_rf_ablation_meta_associations_roc_auc_20261205/`
- `data/reproductions/stage4_grouped_all_four_roc_auc_hypothesis_core_20261205/`
- `data/reproductions/stage4_grouped_all_four_roc_auc_coefficients_csv_20261208/`

## Report tables and figures

Install the optional reporting dependency with `pip install -e '.[report]'`, then
generate compact LaTeX/CSV tables and PDF/PNG figures from the saved artifacts:

```sh
python scripts/generate_stage4_report_artifacts.py \
  --output-dir data/reproductions/stage4_report_artifacts_20261205
```

The output directory contains three tables (base classifier performance,
meta-feature associations, and selector baselines) plus three figures (base
performance, descriptor associations, and the XGBoost threshold comparison).
These derived files are intentionally outside Git; the versioned generator is
the reproducibility record.
