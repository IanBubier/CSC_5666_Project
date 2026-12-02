# Stage 4 correctness fixes and verification

**Historical report.** The diabetes bundles used in this run have been retired.
See the [current release guide](prediction_questions.md) for available tasks and reproduction instructions.

The corrected real-data prototype completed using five folds and seed 42 for both
audited diabetes-history tasks. Its artifacts are local and ignored by Git:
`outputs/prototype_corrected_20261118/`. Earlier artifacts and the historical
results report were preserved. This is functional verification, not evidence
that information-theoretic descriptors improve classifier selection.

## Corrections

- Discretization uses observed-value quantiles, drops duplicate boundaries,
  preserves equal-value ties and missingness (including constant columns),
  and separates literal category names from the missing-category marker.
- Repeated respondent groups remain together in cross-validation; all folds
  are validated before fitting, and exact assignments are saved.
- Meta-example construction rejects unmatched, duplicate, missing, conflicting
  and nonfinite records. Invalid inputs fail the run; only valid ties or a
  single winner class yield an explicit selector-unavailable status.
- Versioned run metadata records input/output checksums, effective settings,
  source hashes, Git revision/dirty status and installed dependency versions.
- README, development instructions and methodology now describe the implemented
  prototype and distinguish it from the remaining meta-level evaluation work.

## Validation

- Stage 4 targeted suite: 23 passed, including 21 new regression cases.
- Full suite with real-data integration: 201 passed initially; three tests
  hit sandbox-specific Windows path-length/temporary-file restrictions.
  All three passed when rerun outside the sandbox: 204 tests passed in total,
  no tests skipped and no unresolved test failures.
- The synthetic prototype API and CLI produced identical result tables; tests
  verified source preservation, grouping, provenance and overwrite refusal.
- The real run produced 20 fold/classifier rows, 10 descriptor rows and four
  held-out base-classifier rows. All table checksums and original input hashes
  were verified. Fold assignments cover training observations exactly once as
  validation observations, exclude saved test rows, preserve groups and agree
  with reported fitting/validation counts. Descriptor and metric values are finite.

## Corrected validation-fold means

These are unweighted descriptive results from correlated folds, not independent
meta-learning examples or a selector-generalization estimate.

| Task | Classifier | ROC-AUC | Average precision | Balanced accuracy |
|---|---|---:|---:|---:|
| nhanes_2017_2018_diabetes | gaussian_nb | 0.7493 | 0.3468 | 0.6909 |
| nhanes_2017_2018_diabetes | random_forest | 0.8329 | 0.4841 | 0.6672 |
| nhis_2024_diabetes | gaussian_nb | 0.7688 | 0.2622 | 0.7054 |
| nhis_2024_diabetes | random_forest | 0.8315 | 0.3717 | 0.6368 |

## Corrected descriptor means (bits)

| Descriptor | NHANES | NHIS |
|---|---:|---:|
| mean_feature_target_mi_bits | 0.012939 | 0.009791 |
| max_feature_target_mi_bits | 0.098059 | 0.059816 |
| mean_pairwise_feature_mi_bits | 0.063724 | 0.019326 |
| mean_conditional_feature_mi_given_target_bits | 0.071655 | 0.019091 |
| mean_conditional_feature_target_mi_bits | 0.020870 | 0.009556 |
| target_entropy_bits | 0.640243 | 0.511183 |
| mean_feature_entropy_bits | 1.827995 | 1.164294 |
| mean_class_conditional_js_divergence_bits | 0.023534 | 0.024108 |

## Selector and reproducibility status

Selector status: `not_fitted`.
Logistic selector needs examples where each base classifier wins at least once

Python 3.12.3; Git base `f2d8159f5569386bc8025d2beddd317500bb2603`; dirty working tree: `True`.
The correction source hashes and exact installed versions are preserved in
the run's metadata. A Git revision alone does not identify these uncommitted
corrections. Pin the environment and commit reviewed code before a scientific run.

See [methodology and output schemas](stage4_prototype.md) for details.

## Follow-up API review corrections

The broader code review found three further cases outside the two configured
survey tasks. Both benchmarking paths now align ROC-AUC and average precision
with the larger encoded target class and record that positive label. Descriptor
calculation and classifier preprocessing reject unsupported or unresolved semantic
types. Meta-example validation accepts equal source-group values across string
storage dtypes while still rejecting missing or different identifiers.

These fixes are covered by synthetic tests for 0/1, 1/2 and -7/4 target encodings,
invalid types and mixed string storage. New prototype outputs use schema version 3.
The real-data tables above remain the preserved version 2 run, not a rerun of this
follow-up revision. The survey targets use 0/1 labels, valid semantic types and
matching identifier storage; their numerical calculations are unaffected by these
API corrections. Their original source hashes and metadata have not been rewritten.

Follow-up validation: all 39 Stage 4 tests passed, including 16 additional
regression cases. The complete suite with real-data integration passed in one run:
**220 passed, zero failed, zero skipped** (142.66 seconds). This full run used
normal filesystem access outside the sandbox's previously demonstrated Windows
path-length/temporary-file restrictions. Dependency compatibility (`pip check`)
and Git whitespace checks also passed. No full real-data model rerun was performed
for this follow-up; the API/CLI synthetic reproducibility test exercised schema 3.
