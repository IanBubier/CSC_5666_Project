# Stage 4 prototype

This prototype compares `RandomForestClassifier` and `GaussianNB` separately for
each saved `ClassificationTask`. It does not join NHANES and NHIS respondents.

For cross-validation, it uses only `task.partition("train")` and creates five folds
by default. If training observations share a saved group, `StratifiedGroupKFold`
keeps the entire group together; otherwise it uses `StratifiedKFold`. Both shuffle
with the requested seed. Every fitting/validation partition must contain both
classes. Too few class-specific groups or a generated fold lacking a class fails
explicitly before any fitting; there is no fallback to splitting groups apart.
For each split preprocessing is fitted on the fold-training rows only.
Numeric fields are median-imputed; categorical fields are most-frequent
imputed and one-hot encoded. GaussianNB additionally standardizes numeric fields.
Random Forest uses 200 trees, balanced class weights and the configured seed.

Benchmarking requires exactly two nonmissing target classes. Probability metrics
use the larger encoded label (`classifier.classes_[1]`) as positive, and both
ROC-AUC and average precision use the corresponding binary target indicator.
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
The winner label is the classifier with higher fold-validation ROC-AUC. Exact ties
are not assigned a fabricated winner. When both classifiers win at least one fold,
a standardized, regularized logistic regression is fitted to the fold-level
meta-feature records. Its saved predictions are in-sample wiring evidence only:
fold rows within the same task are correlated. Evaluating selector generalization
requires holding out entire source groups.

ROC-AUC is the default winner rule. `balanced_accuracy` is available as an
explicit alternate rule when the research question concerns equal sensitivity and
specificity at the classifiers' configured decision thresholds. It is not a
replacement for the ROC-AUC experiment merely because it changes the winner-label
distribution. `rerun-selector` can create a separately versioned selector artifact
from checksum-verified saved Stage 4 performance and meta-feature tables without
refitting the base classifiers; its metadata records the selected metric and source
artifact hashes.

`evaluate-selector` implements a stronger task-level protocol from a saved
benchmark artifact and a release-workflow task collection. It recomputes one
descriptor vector from each complete task training partition, uses saved fold
scores only to form each task's inner-CV winner label, and holds out complete
`source_group_id` release groups for the outer selector evaluation. The selected
base model is then scored on the corresponding saved task test partition. If an
outer training split lacks either winner class, evaluation fails explicitly rather
than fabricating a selector result.

The saved 20% test partition is never used to compute descriptors or select a
classifier. The output records each pre-specified base classifier's test scores for
descriptive comparison only; it does not evaluate the selector.

## Output and provenance contract (schema version 3)

The runner writes into a new directory and refuses existing destinations:

- `fold_performance.parquet`: both classifier metrics per task/fold.
- `fold_metafeatures.parquet`: descriptors computed on each fitting subset.
- `fold_assignments.parquet`: one row per saved training observation, with dataset
  ID, observation ID, source-group ID, validation fold, splitter, and group ID where
  present. For fold k, validation consists of rows labelled k and fitting consists
  of all other rows for that task. Saved test observations are excluded.
- `meta_examples.parquet`: matched descriptors and winner labels when no exact tie
  prevents labelling; retained even if only one classifier wins.
- `test_performance.parquet`: both pre-specified base classifiers' held-out metrics.
- `selector_in_sample.parquet`: present only when both winner classes allow fitting.
- `metadata.json`: effective settings, input bundle paths and SHA-256 checksums
  (including bundle metadata), output checksums, runtime dependency versions,
  installed distribution inventory, Python/platform, Git revision and dirty status,
  actual package source hashes and creation time. Git status is read from the
  installed source location, not the caller's working directory.

Version 3 adds the positive-class policy and per-task positive labels to metadata,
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
persistence, additional classifier families or new meta-feature definitions.
The [correction report](stage4_corrections.md) records the completed regression
tests and newly verified two-survey run, including corrected descriptor means.
