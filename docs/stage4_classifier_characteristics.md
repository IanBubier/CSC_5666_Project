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

The new configurations were specified before this run:

| Model family | Default configuration | Controlled alternate | What the contrast probes |
|---|---|---|---|
| GaussianNB | default variance smoothing | `var_smoothing=1e-7` | Sensitivity to noisy class-conditional variance estimates. |
| Logistic Regression | L2 regularization, `C=1` | stronger L2, `C=0.1` | Whether coefficient shrinkage materially helps an additive model. |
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
| Logistic Regression, stronger L2 | 0.7171 | 0.3749 | 0.6648 |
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

### 2. The additive Logistic Regression signal is robust to this L2 change

Changing Logistic Regression from `C=1` to stronger L2 shrinkage (`C=0.1`) has
essentially no aggregate effect. The default linear/additive model is among the
strongest configurations, especially for balanced accuracy. This is consistent
with a setting where broad additive associations explain much of the useful
signal and the default model is not strongly overfitting. It is not evidence that
the true data-generating process is linear; a shallow forest has similar ranking
performance.

### 3. GaussianNB's limitation is unlikely to be fixed by this smoothing change

The two GaussianNB configurations have identical aggregate results to four
decimal places. Thus, for this specific alternate smoothing value, unstable
variance estimates are not an obvious explanation for GaussianNB's gap from
Logistic Regression. Other aspects of its model—most importantly the
class-conditional independence and Gaussian-shape approximations after the
shared preprocessing—remain more plausible candidates for investigation.

### 4. XGBoost separates ranking from hard-decision performance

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

The remaining descriptors have weaker or less stable associations in these
contrasts. In particular, the results do not support a universal rule that high
mutual information or feature dependence selects one tree model. That mixed
pattern explains why the current eight-descriptor selector does not reliably
outperform the strongest fixed model.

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
