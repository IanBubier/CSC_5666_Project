# Stage 4.1 prototype

This document extends the preserved [Stage 4 methodology](stage4_prototype.md)
with four additional classifier candidates and schema version 4. See the
[Stage 4.1 results](stage4.1_results.md) for the six-model comparison and its
saved configuration, environment and verification records.

This prototype compares six classifiers separately for each saved
`ClassificationTask`. It does not join NHANES and NHIS respondents.

| Candidate ID | Estimator and fixed settings |
| --- | --- |
| `random_forest` | `RandomForestClassifier`, 200 trees, balanced class weights |
| `gaussian_nb` | `GaussianNB` |
| `xgboost` | `XGBClassifier`, 200 trees, depth 6, learning rate 0.1, histogram trees, binary logistic objective, log-loss evaluation, L1=0 and L2=1 on leaf scores, one worker |
| `svm` | `SVC`, RBF kernel, C=1, gamma=`scale`, balanced class weights |
| `svm_l1` | `LinearSVC`, L1 penalty, squared-hinge loss, C=1, dual=False, balanced class weights, max_iter=10000 |
| `svm_l2` | `LinearSVC`, L2 penalty, otherwise the same settings as `svm_l1` |

The plain `svm` is also regularized; its distinction is the nonlinear RBF kernel.
The two linear variants isolate the coefficient penalty with the same loss and
solver configuration. These are pre-specified baselines, without hyperparameter
tuning. C is inverse regularization strength. See the official
[LinearSVC documentation](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html)
and [XGBoost API](https://xgboost.readthedocs.io/en/stable/python/python_api.html).

All six are enabled by default. The CLI accepts `--classifiers` followed by
candidate IDs, and `benchmark_task` and `run` accept a `classifiers` sequence.
For the legacy pair, pass `--classifiers random_forest gaussian_nb` or
`classifiers=("random_forest", "gaussian_nb")`. Empty, duplicate and unknown
candidate lists fail explicitly. The configured candidates are saved in metadata.

For cross-validation, it uses only `task.partition("train")` and creates five folds
by default. If training observations share a saved group, `StratifiedGroupKFold`
keeps the entire group together; otherwise it uses `StratifiedKFold`. Both shuffle
with the requested seed. Every fitting/validation partition must contain both
classes. Too few class-specific groups or a generated fold lacking a class fails
explicitly before any fitting; there is no fallback to splitting groups apart.
For each split preprocessing is fitted on the fold-training rows only.
Numeric fields are median-imputed; categorical fields are most-frequent
imputed and one-hot encoded. GaussianNB and all SVM variants additionally
standardize numeric fields. Forests and XGBoost use unscaled numeric fields.
XGBoost targets are label-encoded using fitting targets only, and predictions
are restored to the original task labels; arbitrary binary integer encodings
remain supported.

Benchmarking requires exactly two nonmissing target classes. ROC-AUC and average
precision use the larger encoded label (`classifier.classes_[1]`) as positive and
the corresponding binary target indicator. SVMs supply their decision-function
scores; other models supply positive-class probabilities. SVM scores are not
calibrated probabilities, and no internal probability-calibration splits are used.
This is an encoding convention, not an inference about medical meaning; choose
the target mapping accordingly. Each performance row records `positive_label`.
The convention preserves existing 0/1 results and also supports other integer
encodings such as 1/2 or -7/4.

Descriptors and classifier preprocessing accept only reviewed `continuous`,
`discrete`, `binary`, `nominal`, and `ordinal` predictor types. Unknown, protected,
misspelled or otherwise unsupported types fail before calculations or fitting.

Each fold-training matrix produces the following descriptors in bits: mean and
maximum feature-target mutual information, mean pairwise feature mutual
information, mean conditional feature MI given target, mean conditional
feature-target MI, target entropy, mean feature entropy and mean class-conditional
Jensen-Shannon divergence. Continuous values are discretized using quantiles of
their observed values within that fold-training matrix, with at most ten bins
(bounded by the number of distinct observed values). Duplicate boundaries are
dropped: equal values stay together regardless of row order, so actual bin counts
and frequencies can differ. Constant observed values receive one category;
missing values remain separate even for constant or entirely missing columns.
Observed category names are prefixed so a literal `__MISSING__` cannot collide
with the missing category. Pairwise measures
use all unordered pairs; conditional feature-target MI is the mean over ordered
pairs `I(X_i; y | X_j)`.

Performance and descriptor task/fold keys must match exactly, with one descriptor
row and exactly one result per classifier per task/fold. Duplicate, missing,
unmatched, nonfinite, invalid-score, and conflicting source-group records fail
explicitly rather than being silently dropped or treated as a selector limitation.
Source-group identifiers are compared by value: equivalent object, nullable-string,
Arrow-string and categorical string storage is accepted. Missing identifiers and
different values remain errors; numeric identifiers are not coerced to strings.
The winner label is the classifier with the highest fold-validation ROC-AUC.
An exact tie for the highest score prevents labelling; ties among losing models
are allowed. `build_examples` accepts an explicit `classifiers` sequence and
requires all of those candidates in every task/fold. Its default remains the
legacy RF/GaussianNB pair for existing callers; the runner passes its configured
candidates explicitly. When at least two distinct classifiers win, a standardized,
regularized logistic regression is fitted to the fold-level meta-feature records.
Only observed winner classes can be learned, and probability columns are saved
for each of them. The historical RF-minus-GaussianNB score difference is retained
when both candidates are configured. Its saved predictions are in-sample wiring evidence only:
fold rows within the same task are correlated and the two source groups cannot
support a generalization claim.

The saved 20% test partition is never used to compute descriptors or select a
classifier. The output records each pre-specified base classifier's test scores for
descriptive comparison only; it does not evaluate the selector.

## Output and provenance contract (schema version 4)

The runner writes into a new directory and refuses existing destinations:

- `fold_performance.parquet`: all configured classifier metrics per task/fold.
- `fold_metafeatures.parquet`: descriptors computed on each fitting subset.
- `fold_assignments.parquet`: one row per saved training observation, with dataset
  ID, observation ID, source-group ID, validation fold, splitter, and group ID where
  present. For fold k, validation consists of rows labelled k and fitting consists
  of all other rows for that task. Saved test observations are excluded.
- `meta_examples.parquet`: matched descriptors and winner labels when no exact tie
  prevents labelling; retained even if only one classifier wins.
- `test_performance.parquet`: all configured base classifiers' held-out metrics.
- `selector_in_sample.parquet`: present only when at least two winner classes allow fitting.
- `metadata.json`: effective settings, input bundle paths and SHA-256 checksums
  (including bundle metadata), output checksums, runtime dependency versions,
  installed distribution inventory, Python/platform, Git revision and dirty status,
  actual package source hashes and creation time. Git status is read from the
  installed source location, not the caller's working directory.

Version 4 adds the four model candidates, configurable candidate sets, SVM score
methods, XGBoost label adaptation and multiclass selector output. Earlier result
directories remain historical and unchanged; use a new directory to compare the
expanded candidate set. Version 3 added the positive-class policy and per-task positive labels to metadata,
plus `positive_label` in fold/test performance tables. Earlier version 2 artifacts
remain unchanged and describe the code recorded in their source hashes.

Classifier fold seeds are `seed + fold` (1-based); final test fits use `seed`.
The logistic selector retains its existing fixed seed 42. Numeric/categorical
column assignments, model parameters and preprocessing policies are recorded.
The discretization policy is versioned as `observed_quantiles_v2`. Input and source
hashes are checked again before publishing outputs; a change aborts publication.
Installed versions are an audit snapshot, not a portable environment lockfile.
Prepare a resolved environment before scientific runs. Generated files contain
observation identifiers for auditing and remain outside Git.

## Correction status

The original implementation used order-dependent ranks, collapsed missing values
for constant predictors, ignored groups inside cross-validation, accepted partial
meta-example merges, and omitted key reproducibility records. Regression tests
cover each correction, including an end-to-end synthetic API/CLI run. Earlier
reported numerical results remain historical and require fresh runs before reuse.
These corrections do not add independent meta-level evaluation, selector model
persistence or new meta-feature definitions. The subsequent six-candidate
extension adds classifier families without changing those evaluation limitations.
The [correction report](stage4_corrections.md) records the completed regression
tests and newly verified two-survey run, including corrected descriptor means.
