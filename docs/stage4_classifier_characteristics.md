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

This is not a clean causal attribution to depth alone: `max_depth` and
`min_samples_leaf` changed together. A later ablation can vary one setting at a
time if isolating the mechanism becomes important.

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
model. The appropriate next test is to select a threshold using only inner
training folds, then evaluate that fixed choice on the saved test partition.

## Task-level meta-feature leads

For each task, one descriptor vector was calculated from its full saved training
partition. The following are Spearman correlations between a descriptor and the
**inner-CV performance difference** between two configurations. They are not
independent hypothesis tests and do not establish that a descriptor causes a
model's advantage; task target, release, predictor set, and shared respondents
are confounded here.

| Configuration contrast and outcome | Most notable descriptor associations | Reading to investigate, not a conclusion |
|---|---|---|
| Shallow RF minus Logistic Regression, ROC-AUC | mean feature entropy: +0.247; class-conditional JS divergence: +0.185 | The shallow forest's ranking advantage is somewhat larger for tasks with more varied features or greater univariate class-distribution separation. |
| Shallow RF minus Logistic Regression, balanced accuracy | conditional pairwise feature MI given target: +0.235; pairwise feature MI: +0.213 | Predictor dependence has a modest positive association with the forest's hard-decision advantage, which is compatible with trees using combined feature patterns. |
| XGBoost minus Logistic Regression, ROC-AUC | conditional pairwise feature MI given target: -0.383; pairwise feature MI: -0.336; class-conditional JS divergence: +0.334 | The dependence directions are opposite the simplest “more dependence favors boosting” story, so that story is not supported by this first analysis. |
| Logistic Regression minus GaussianNB, ROC-AUC | class-conditional JS divergence: -0.468; conditional feature-target MI: -0.350 | The Logistic Regression advantage is smaller on tasks high on these descriptors; this is a lead for examining target and survey-release confounding, not evidence that GaussianNB is preferred there. |

The task-level inner-CV comparisons are diverse enough to motivate this follow-up:
Logistic Regression beats GaussianNB on ROC-AUC in 86 of 108 tasks; shallow RF
beats Logistic Regression in 51 of 108 ROC-AUC comparisons and in 58 of 108
balanced-accuracy comparisons; XGBoost beats Logistic Regression in 57 of 108
ROC-AUC comparisons, but in none of the balanced-accuracy comparisons using its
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
