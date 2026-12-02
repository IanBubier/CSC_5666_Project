# Stage 3 completion report

**Historical report.** The diabetes bundles used in this run have been retired.
See the [current release guide](prediction_questions.md) for available tasks and reproduction instructions.

Stage 3 is implemented and validated on Windows/Python 3.12.3. The two tasks below
were constructed from actual Stage 2 tables, saved, reloaded, and independently
reconstructed to verify their split assignments. No meta-feature engine, fitted
preprocessing, classifier, benchmark or additional survey adapter was implemented.

## Constructed tasks

| Task | Original rows | Retained rows | Predictors | No / yes | Yes proportion | Train / test | Missing predictor cells |
|---|---:|---:|---:|---|---:|---|---:|
| nhanes_2017_2018_diabetes | 9,254 | 5,393 | 47 | 4,517 / 876 | 16.2433% | 4,314 / 1,079 | 18,407 |
| nhis_2024_diabetes | 32,629 | 32,600 | 42 | 28,891 / 3,709 | 11.3773% | 26,079 / 6,521 | 8,961 |

Proportions are unweighted descriptions of the retained task samples, not population
prevalence estimates. Neither source is pooled with the other.

**NHANES 2017-2018:** DIQ010, reported history of being told by a doctor/health
professional of diabetes. Codes 1/2 map to 1/0. The task restricts to age 20+ and
excludes borderline code 3 and nonresponse. The source question has pregnancy
exclusion wording for women 20+. Exclusions, in first-applicable order: 3,685 under
20 or missing age; 172 borderline; 4 unknown. All 5,393 remaining respondents are
retained regardless of predictor missingness. Target definition verified against
[CDC DIQ_J](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DIQ_J.htm#DIQ010).

**NHIS 2024:** DIBEV_A, reported history of being told of diabetes, with the question
fill excluding gestational diabetes and prediabetes. Codes 1/2 map to 1/0. The universe
is Sample Adults 18+; configuration also checks record type and survey year. Excluded:
18 refused and 11 unknown. Counts of all original target codes exactly match page 113
of the [official Sample Adult codebook](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Dataset_Documentation/NHIS/2024/adult-codebook.pdf),
whose cached page was rendered and inspected. These are diagnosis-history tasks,
not laboratory-defined or prospectively observed disease.

## Feature types, predictors and exclusions

| Semantic type | NHANES | NHIS |
|---|---:|---:|
| Binary | 24 | 26 |
| Nominal | 7 | 13 |
| Ordinal | 1 | 1 |
| Discrete | 2 | 0 |
| Continuous | 13 | 0 |
| Unknown | 0 | 2 |

NHANES selects demographics, socioeconomic variables, comorbidity history,
anthropometry, pulse/systolic readings and total cholesterol. NHIS selects demographics,
socioeconomic context, comorbidity history, behavior and selected health-status recodes.
No cap, association screen, imputation, scaling, encoding, outlier deletion,
correlation filtering or balancing was applied. All selected values and dtypes
match their Stage 2 rows exactly, including missing values and categorical codes.

There are 173 excluded NHANES columns and 588 excluded NHIS columns. Every source
column has a decision/reason in bundle metadata. Configurations enumerate the
selected predictors and explicit risk exclusions; omitted unreviewed fields have
an explicit default reason. Exclusions include:

- Targets and dependencies, respondent IDs, weights, survey design and timing/administrative fields.
- All NHANES DIQ/DID follow-ups; NHIS diabetes medication, age-at-diagnosis, duration
  and type fields, plus conservatively excluded gestational/prediabetes fields.
- Suspected diagnostic/treatment proxies such as glycemic lab measurements and
  diabetes-management advice. Evidence classifications distinguish documented from suspected leakage.
- Affected NHANES tiny-value fields and redundant representations such as alternate
  cholesterol units and overlapping categorical recodes.

No exact equivalent predictor columns were found in either selected matrix. Exact
target copies are rejected by the generic builder; indirect/temporal leakage still
requires scientific review. Full lists, missingness per predictor and exclusion
counts are recorded in [stage3_results.json](stage3_results.json), task TOMLs and
the saved bundle metadata. See [methodology and handoff](classification.md) for the
complete selection policy and pending hypertension/asthma/coronary-disease candidates.

## Reproducible partitions

| Task | Train no / yes | Test no / yes | Actual method |
|---|---|---|---|
| NHANES | 3,613 / 701 | 904 / 175 | Stratified shuffle, seed 42, requested test fraction 0.2 |
| NHIS | 23,112 / 2,967 | 5,779 / 742 | Best of 256 seeded group-shuffle candidates by size/class-proportion deviation |

NHIS contains one pair of identical selected predictor profiles. It is conservatively
kept together without claiming that these are duplicate people. This causes the
one-row deviation from the nominal test size. NHANES has no duplicate full profiles.
No records were dropped to obtain partitions. All classes occur in both partitions;
no observations or known groups cross partitions. Small/infeasible classes fail
explicitly. Identical definitions and input records reproduce assignments.

Source-group IDs identify related tasks for future meta-model evaluation. Public
NHANES IDs do not reveal all household relationships, so unobserved relatedness
cannot be eliminated. Survey PSU/strata are preserved, not treated as household IDs.

## Outputs and teammate handoff

- [NHANES task bundle](../data/classification/nhanes_2017_2018_diabetes/)
- [NHIS task bundle](../data/classification/nhis_2024_diabetes/)
- [Combined inventory](../data/classification/inventory.json)
- [Executable loading example](../examples/inspect_classification.py)
- [Task definitions](../configs/classification/)
- [Resolved runtime environment](environment-stage3.txt)

Each task has X, y, split/group membership, protected respondent metadata, a full
source target/exclusion audit, a selected missingness-reason matrix and JSON metadata.
Parquet indices use stable observation IDs. Reload validates checksums and interface
invariants. Existing bundles are never overwritten. Generated respondent data remain
ignored by Git; versioned reports contain aggregates and source-file hashes only.

The source-neutral `ClassificationTask` exposes X, y, feature_types, metadata,
groups and splits; `partition('train')` provides aligned training X/y. Stage 4 should
consume that partition when calculating meta-features used for classifier selection.
Future benchmark preprocessing belongs inside training folds. Definitions and audit
metadata remain separate from predictors. No source-ingestion modifications are
needed to consume the interface.

## Validation performed

- Baseline before implementation: **111 passed**, including four existing real-data checks.
- Final full suite: **168 passed**, zero failures or skips with `--run-integration`.
  This consists of 161 synthetic/regression tests and seven real-data integration tests.
- New Stage 3 coverage: **55 synthetic tests and three real-data tests**, including
  configuration errors, eligibility, original codes/exclusions, binary/multiclass
  labels, class proportions, leakage exclusions, missingness/type preservation,
  IDs/index alignment, deterministic stratified/group partitions, rare/infeasible
  classes, serialization/checksums, provenance, external frames without survey IDs,
  TOML file construction and all classification CLI operations.
- The former classification-placeholder assertion was replaced by working CLI
  coverage. Existing ingestion/harmonization checks and later-stage placeholders remain.
- Real integrations verify official target frequency tables, row/feature counts,
  exact Stage 2 predictor preservation, reload and split reproducibility.
- **48 monitored raw/Stage 1/Stage 2 files are unchanged**, verified by SHA-256.
- Editable reinstall succeeded; `pip check` passed. Installed CLI commands and both
  handoff example invocations passed. Runtime requirements were not changed.
- Git diff review found no unrelated changes; no respondent datasets are staged.

The initial sandbox baseline had 18 permission failures (93 passed) from atomic
temporary-file renames; the unrestricted baseline passed all 111. Final tests were
run outside that restriction. A no-build-isolation installation attempt lacked
setuptools; normal isolated installation initially hit sandbox DNS restrictions and
then succeeded outside the sandbox. These were environment constraints, not omitted
tests. Other operating systems/Python versions and additional releases were not run.

## Remaining methodological limits

The NHANES XPT zero-decoding issue is preserved, not repaired. Affected selected
numeric values are rejected; affected non-age predictors are excluded. Retained
adult ages are unaffected by the infant-age artifact. Weights may still contain
the artifact and must be reviewed before weighted analysis. No population inference
is authorized by these unweighted exploratory splits.

NHIS AGEP_A and SLPHOURS_A retain unknown semantic types from Stage 2 and require
review before numeric metrics. Source-provided top coding, imputation and special
codes remain. Some missingness mechanisms and related respondents cannot be
identified completely in public files. Current comorbidities and behaviors can be
consequences of diagnosis; prospective prediction needs a new temporal review.
The two task populations and questionnaire wording are not interchangeable.

These artifacts establish reproducible research inputs, not evidence that any
classifier or information-theoretic feature improves selection. Work stops at Stage 3.

## Files added or updated

Added seven classification implementation modules (model, settings, build, splitting,
storage, pipeline and CLI), two task TOMLs, two test modules, a loading example,
methodology/completion documents, aggregate results and an environment snapshot.
Updated the classification package exports, main CLI, legacy contract annotations,
activated-stage test, README, research scope and AGENTS instructions. Stage 1/2
processing implementations and survey configurations were preserved.
