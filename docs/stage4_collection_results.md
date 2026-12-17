# Stage 4 expanded-task collection results

This report describes the regenerated Stage 4 prototype over 108 separately
constructed classification tasks: 18 survey releases, three diagnosis-history
targets, and two predictor sets. It is separate from
[the historical two-task report](stage4_results.md), whose values remain retained
only for audit.

The generated artifacts are local and ignored by Git at
`data/reproductions/stage4_all_tasks_20261203/`. Their `metadata.json` records
input checksums, package versions, source hashes, effective settings and the dirty
Git state for this run. The run used five folds, seed 42, Random Forest with 200
trees and balanced class weights, GaussianNB, and a logistic-regression selector
whose label is the higher fold-validation ROC-AUC.

## Scope and safeguards

- Each task used only its saved training partition for cross-validation and
  meta-features. Its saved test partition was used only for descriptive base-model
  scores.
- Preprocessing was fitted inside each classifier-training fold. NHANES and NHIS
  respondents were never joined.
- The 540 fold rows are correlated: related target/predictor-set tasks share a
  release-level `source_group_id`. Thus, the selector's in-sample predictions are
  evidence of pipeline wiring only, not a generalization result.
- These unweighted diagnosis-history classification tasks are a prototype study;
  they do not establish clinical prediction performance or population estimates.

## Aggregate performance

Values are arithmetic means across task-fold scores. Balanced accuracy uses each
classifier's default decision rule; ROC-AUC and average precision use predicted
probabilities and the documented encoded-positive-label convention.

| Evaluation | Classifier | ROC-AUC | Average precision | Balanced accuracy |
|---|---|---:|---:|---:|
| Five-fold validation | GaussianNB | 0.702 | 0.356 | 0.572 |
| Five-fold validation | Random Forest | 0.659 | 0.321 | 0.603 |
| Saved held-out test, descriptive only | GaussianNB | 0.702 | 0.355 | 0.573 |
| Saved held-out test, descriptive only | Random Forest | 0.659 | 0.319 | 0.602 |

The close validation and descriptive test averages are a basic consistency check.
They do not evaluate the logistic selector, which was not used to choose a model
on the saved test partitions.

## Results by target and predictor set

Validation means by target:

| Target | Classifier | ROC-AUC | Average precision | Balanced accuracy |
|---|---|---:|---:|---:|
| Asthma history | GaussianNB | 0.572 | 0.175 | 0.518 |
| Asthma history | Random Forest | 0.539 | 0.158 | 0.521 |
| Diabetes history | GaussianNB | 0.761 | 0.270 | 0.588 |
| Diabetes history | Random Forest | 0.702 | 0.222 | 0.612 |
| Hypertension history | GaussianNB | 0.772 | 0.623 | 0.611 |
| Hypertension history | Random Forest | 0.736 | 0.582 | 0.675 |

Validation means by predictor set:

| Predictor set | Classifier | ROC-AUC | Average precision | Balanced accuracy |
|---|---|---:|---:|---:|
| Core 6 | GaussianNB | 0.689 | 0.344 | 0.560 |
| Core 6 | Random Forest | 0.642 | 0.310 | 0.603 |
| Extended 10 | GaussianNB | 0.715 | 0.368 | 0.585 |
| Extended 10 | Random Forest | 0.677 | 0.331 | 0.602 |

Across these descriptive aggregates, GaussianNB has the larger ROC-AUC and
average precision; Random Forest has the larger balanced accuracy. This reflects
the specified models, features, target mappings and default decision thresholds,
not a universal classifier ranking.

## Meta-features and selector status

The mean fold-training meta-features, all in bits, were:

| Descriptor | Mean |
|---|---:|
| Mean feature-target MI | 0.0186 |
| Maximum feature-target MI | 0.0792 |
| Mean pairwise feature MI | 0.0347 |
| Mean conditional feature MI given target | 0.0365 |
| Mean conditional feature-target MI | 0.0204 |
| Target entropy | 0.6809 |
| Mean feature entropy | 1.4763 |
| Mean class-conditional JS divergence | 0.0287 |

The selector had 540 labelled fold examples: GaussianNB won 513 ROC-AUC
comparisons and Random Forest won 27. When results are first averaged within task,
GaussianNB wins 107 of 108 tasks. The logistic regression therefore fitted, but its
labels are strongly imbalanced. Its 72.6% in-sample agreement is not an estimate
of selector quality and is lower than the trivial majority-winner frequency.

The appropriate next evaluation is task-level: calculate one meta-feature vector
per task from its training partition, determine its winner with inner
cross-validation, and hold out complete `source_group_id` release groups when
evaluating the selector. That prevents related tasks from the same release from
appearing in both meta-training and meta-testing.

## Controlled configuration expansion

The follow-up comparison adds controlled configuration variants, a base-level
Logistic Regression, and shallow XGBoost. The focused interpretation is in
[the classifier-characteristics report](stage4_classifier_characteristics.md).
It distinguishes evidence about base classifier behavior from evidence about a
future meta-classifier and documents the new generated artifact locations.

The four-candidate release-held-out selector follow-up is recorded there as well.
It ran on GaussianNB, Logistic Regression, shallow Random Forest, and shallow
XGBoost with ROC-AUC winner labels. Its selected-model test ROC-AUC (0.71635)
was slightly below always choosing Logistic Regression (0.71706), so it is not
evidence of a selector improvement.
