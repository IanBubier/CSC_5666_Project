# End-to-end functional verification: Stages 0-3

**Historical report.** The diabetes bundles used in this run have been retired.
See the [current release guide](prediction_questions.md) for available tasks and reproduction instructions.

The pipeline is ready for teammates to consume the two **configured, cross-sectional
classification tasks**, subject to the scientific qualifications below. The audit
started from clean commit `420c7a5`, independently reran the baseline, corrected
demonstrated defects, and exercised actual raw files through all stages using the CLI.
No Stage 4 functionality, classifiers, preprocessing models or additional survey
cycles were implemented.

## A. Stage completion status

| Stage | Status | Qualification and evidence |
|---|---|---|
| 0: infrastructure | Fully verified | Editable installation, dependency compatibility, imports, console/module entry points, TOML/path validation, logging/errors, Git ignores and executable handoff checked on Windows/Python 3.12.3. Other platforms are unverified. |
| 1: ingestion | Fully verified for supported local inputs | Actual eight-component NHANES and NHIS Sample Adult files passed key/cardinality, preservation, exact-value and Parquet checks. Canonical XPT zero decoding corrected. Minimal unrelated CSV also passed public pipeline tests. Remote refresh was not exercised in this audit. |
| 2: documentation/harmonization | Partially verified | Transformation mechanics, missing-code accounting, protected values, types of selected predictors, manifests and round trips verified. Interpretation of every source variable is not established: 33 NHANES and 89 NHIS types remain unknown outside the selected predictors; two NHIS definitions are incomplete. |
| 3: classification | Fully verified for configured tasks | Targets, populations, exclusion audits, predictor preservation, type alignment, source separation, grouped/stratified splits, serialization and ID-based handoff verified. This is not clinical validation or evidence of predictive performance. |

## B. Current classification inventory

| Dataset ID | Source | Rows | Predictors | Classes | Class 0 / class 1 | Missing predictor cells | Missing cell percentage | Train / test |
|---|---|---:|---:|---:|---|---:|---:|---|
| nhanes_2017_2018_diabetes | NHANES 2017-2018 | 5,393 | 47 | 2 | 4,517 / 876 | 18,407 | 7.2620% | 4,314 / 1,079 |
| nhis_2024_diabetes | NHIS 2024 | 32,600 | 42 | 2 | 28,891 / 3,709 | 8,961 | 0.6545% | 26,079 / 6,521 |

The denominator for missing-cell percentage is rows times predictors, not the
percentage of respondents with any missing value. Positive-class proportions are
16.2433% and 11.3773%, respectively; these are unweighted task-sample proportions,
not population estimates. All predictor missingness is preserved.

NHANES feature types: 24 binary, 7 nominal, 1 ordinal, 2 discrete, 13 continuous.
NHIS feature types: 26 binary, 13 nominal, 1 ordinal, 2 discrete. No selected predictor
has unknown type after the audit. This does not eliminate top coding, source
imputation, response uncertainty or temporal interpretation concerns.

Current artifact locations:

- `data/verification/nhanes_final_a/classification/nhanes_2017_2018_diabetes/`
- `data/verification/nhis_final_a/classification/nhis_2024_diabetes/`
- Combined inventory: `data/verification/inventory.json`.

Matching `_final_b` directories contain independent repeated runs. Original artifacts
under `data/harmonized`, `data/standardized` and `data/classification` remain unchanged
and are historical. The canonical TOMLs and public ID loader resolve the audited
outputs, not those legacy bundles. All generated respondent artifacts remain ignored
by Git. [Machine-readable audit results](verification_results.json) include exact
counts, selected columns, missingness, exclusions, joins, checksums and warning lists.

### Target and population verification

NHANES DIQ010 codes 1/2 map to labels 1/0, restricted to screening age 20+. Of 9,254
source respondents, 3,685 fail the age restriction, 172 have borderline responses,
and four have unknown responses; 5,393 remain. The whole-source code frequencies
match the CDC table (893 yes, 7,816 no, 184 borderline and four unknown before the
project age restriction). The label represents reported diagnosis history; pregnancy
exclusion wording and eligibility were reviewed in the [official DIQ_J codebook](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DIQ_J.htm#DIQ010).

NHIS DIBEV_A codes 1/2 map to labels 1/0 for Sample Adults 18+, HHSTAT_A=1,
RECTYPE=10, SRVY_YR=2024. All 32,629 source records are retained through Stage 2;
18 refusals and 11 unknown targets are excluded in Stage 3. The resulting 3,709 yes
and 28,891 no responses match page 113 of the [official 2024 Adult codebook](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Dataset_Documentation/NHIS/2024/adult-codebook.pdf).
The question fill excludes gestational diabetes and prediabetes. The two surveys'
populations and questionnaire wording are not interchangeable.

Original target codes, standardized values, source positions/identifiers, missingness
reasons and first-applicable exclusion reasons are preserved for every source row.
No respondents are excluded for missing predictors; no class balancing occurs.

### Stage 1 joins and source preservation

NHANES contains 9,254 unique SEQN records and 220 columns; demographics supplies the
base population. Every join is one-to-one and retains all base records.

| Component | Component rows / matched base rows | Unmatched base rows | Records outside base |
|---|---:|---:|---:|
| MCQ_J | 8,897 | 357 | 0 |
| DIQ_J | 8,897 | 357 | 0 |
| BMX_J | 8,704 | 550 | 0 |
| BPX_J | 8,704 | 550 | 0 |
| GHB_J | 6,401 | 2,853 | 0 |
| GLU_J | 3,036 | 6,218 | 0 |
| TCHOL_J | 7,435 | 1,819 | 0 |

NHIS has 32,629 unique HHX records and 630 columns. Identifiers retain leading zeros;
supplemental joins remain prohibited. Repeated-record exclusions, duplicate/missing
keys, missing/malformed files and collision policies have synthetic negative tests.
No real configured component had a collision or repeated respondent key.

All **66 pre-existing raw and derived files** monitored at audit start still match
their SHA-256 hashes. New corrected outputs were written to separate directories.
Stage 2 preserves protected values relative to its corrected Stage 1 input; it does
not alter survey weights itself. Final a/b runs match exactly for source tables,
standardized tables, missingness matrices, X/y, audit/observations, groups and splits.
Run timestamps, output paths and provenance manifests appropriately differ.

### Documentation and transformation verification

| Survey | Variables inventoried | Verified definitions | Incomplete | Absent | Entry coverage | Verified coverage | Unknown types |
|---|---:|---:|---:|---:|---:|---:|---:|
| NHANES | 220 | 220 | 0 | 0 | 100% | 100% | 33 |
| NHIS | 630 | 628 | 2 | 0 | 100% | 99.6825% | 89 |

Verified here means parsed label/description/eligibility without recorded field
conflicts, not independent validation of every scientific interpretation. Semantic
types and original/output storage types remain separate fields. Incomplete NHIS
definitions are REPWRKDYTC_A and LEGMSTAT_A, whose source Universe Description is
blank; coded universe expressions are retained. Some multi-page notes remain partial.

Representative direct checks included NHANES DIQ010, RIDAGEYR, DMDEDUC2 and MCQ
question universes in cached/live official HTML, and NHIS DIBEV_A, AGEP_A (page 21),
PHSTAT_A (32), DIBINS_A (117) and SLPHOURS_A (517) in the official PDF. Page 117 was
rendered and visually inspected; target page 113 was also inspected during Stage 3.
AGEP_A retains 85 as 85+; sleep retains survey rounding and the code 1 for less than
one hour. Neither is newly discretized. See [NHANES demographics](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.htm)
and [medical-condition documentation](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/MCQ_J.htm).

Every newly missing cell is checked against that variable's documented missing codes
and manifest operation counts; no initially missing value is filled. Synthetic
fixtures additionally establish that legitimate 9/99 values survive when another
variable uses them as sentinels. Original values remain in checksummed Stage 1 files.
Unknown values are retained and reported: the corrected NHANES report flags one
range discrepancy in each of WTINT2YR, WTMEC2YR and WTSAF2YR. These protected values
are not silently changed or used as ordinary predictors. NHIS reports no unrecognized
codes. Detailed warnings and unresolved representations are in the audit JSON.

### Leakage and splits

No confirmed direct or diagnosis-dependent skip leakage was found in the selected
predictor sets. Review considered documented question universes and meanings, not
only names. Known diagnosis-age/type/treatment follow-ups are excluded: for example,
NHIS DIBINS_A has an explicit universe depending on PREDIB_A or DIBEV_A, and NHANES
DIQ follow-ups include diagnosis-related skips. Glycemic diagnostic measurements and
diabetes-management advice remain conservatively excluded. Every source column has
a decision/reason; risk evidence distinguishes documented leakage from suspected risks.

General health, comorbidities, current behaviors and examination measurements may
follow diagnosis. They are potential temporal/availability risks for prospective
prediction, not proof of a future-risk model. The historical exclusion of some
otherwise potentially useful features, including family diabetes history, is
conservative and can be reconsidered in a separately reviewed task definition.
No automatic target-correlation or performance-based selection is performed.

Both tasks request seed 42 and a 20% test fraction. NHANES uses stratified shuffle.
NHIS has one identical predictor-profile pair, kept together through grouped
splitting; this explains the 6,521 rather than 6,520 test rows. The pair is not
asserted to represent duplicate people. Train/test class counts are 3,613/701 and
904/175 for NHANES; 23,112/2,967 and 5,779/742 for NHIS (no/yes). All classes occur
in both partitions. IDs and known groups do not overlap. Rare/infeasible classes
fail explicitly; no fallback balancing or full-data preprocessing is fitted.

Source-group IDs are `nhanes_2017_2018` and `nhis_2024`. Related tasks from the same
respondents must reuse them. Public data cannot reveal all NHANES household
relationships. PSU/strata are preserved outside X; they are not household IDs.

## C. Test results and evidence

- Baseline: **168 passed**, zero failed/skipped, before corrections.
- Expanded full suite with coverage: **181 passed**, zero failed/skipped.
- Final plain full-suite run against promoted artifacts: **181 passed**, zero failed/skipped (343.51 seconds).
- Breakdown: **171 synthetic/regression checks and 10 real-data integration checks**.
- Real integrations cover source/component equality, legacy/current Stage 2 auditing,
  current classification tasks, original artifact preservation, corrected-zero
  verification and exact equality of both final CLI runs for each survey.
- The unrelated CSV synthetic integration executes the public `python -m survey_ml
  run-pipeline` command twice from outside the project. It ingests 62 records with
  numerical/categorical predictors, no respondent ID/weights/cycles, and a non-CDC
  `outcome` target. It produces 60 rows, two predictors and class counts 40/20;
  missing predictors and legitimate sentinel-like values survive. Reproducible
  splits, Parquet reload, configured ID lookup and refusal to overwrite are checked.
- Eight successful real CLI workflows were executed during the audit, including
  the four final a/b runs. Reusing an existing real destination correctly failed
  without overwriting it. Tests also cover missing-source failure manifests.
- Editable installation, pip compatibility check, console entry point, both executable
  handoff examples, config loading and Git exclusions passed. No respondent data
  were added to Git.

Parent-process statement coverage is approximately **81%** (see
[coverage detail](verification_coverage.txt)); it excludes code executed only in
subprocess CLI runs. Coverage is not proof of correctness. Some live network inventory
refresh/download branches, exotic XPORT layouts, parser failure combinations and
rare scientific response conventions remain untested. Real-data checks used existing
official local files; this audit did not redownload raw datasets. CDC documentation
was consulted online and from cached, checksummed files. The web reader could not
load the large NHIS PDF, so its local official copy was inspected directly.

Tests used normal filesystem access outside the desktop sandbox's known temporary
rename restriction. Isolated pip installation also needed network access outside
the sandbox. PyCharm's GUI was not launched; its documented run configuration uses
the tested module entry point and working-directory conventions. No required tests
remain unexecuted; other operating systems/Python
versions, additional releases, remote refresh and downstream scientific evaluation
are explicitly unverified.

## D. Defects and corrections

| Problem and cause | Correction / affected code or data | Regression evidence |
|---|---|---|
| pandas XPORT numeric conversion produced a tiny positive value for canonical all-zero bytes; prior tolerance-based comparisons did not expose it | `ingestion/xport.py` checks numeric field source bytes and corrects only all-zero fields. Manifests record per-component counts. 19,626 cells in 18 NHANES columns corrected in separate exports; raw/legacy files unchanged. | Exact zero, negative, tiny nonzero and special-missing fixtures; real exact comparisons; all changed legacy cells equal the known artifact and new values equal zero. |
| Independent stage commands relied on pinned old manifests and manual handoff | `run-pipeline` creates an isolated output root and generated TOMLs, binding each stage to the preceding successful manifest. Failure status is written; existing roots are refused. | Complete unrelated CSV CLI run, missing-source failure and four final real a/b workflows. |
| Source-neutral contract existed, but no unrelated source could traverse the public ingestion pipeline | Minimal local-only `tabular_csv` adapter plus `variable_json` documentation provider. No plugin framework or repository-specific downloader. | Full public CLI fixture with no survey keys, weights or real cycles; save/reload and stable source-position IDs. |
| Generic classification rejected every tiny numeric value, including legitimate measurements | `features.reject_tiny_numeric` is an explicit opt-in source-quality restriction; default preserves small values. | Existing rejection test retained for enabled policy; new valid 1e-75 preservation test. |
| Two selected NHIS quantities had conservative unknown types despite sufficient codebook evidence | Reviewed AGEP_A and SLPHOURS_A discrete rules with explicit top/floor/rounding notes; separately regenerated NHIS outputs. | Real value-range/type checks, original-code audit, exact predictor-to-standardized equality and reproducible splits. |
| Assembly contract could preserve IDs/counts while altering base values, including in-place mutation; no-ID provenance falsely implied unique keys | Snapshot base table before assembly, require exact base-column/value equality, and use honest no-ID evidence text. | A mutating adapter is rejected; existing join tests and real source comparisons remain intact. |
| Handoff exposed directory loading but not configured task lookup by ID | Public `list_tasks` and `load_task_by_id`; CLI lists artifact locations; example reads only classification APIs. | Synthetic configured lookup, invalid/missing IDs, real console/API examples. |
| New external metadata could fail with opaque shape/type errors | Validate JSON object and response-table structure; return contextual metadata errors. | Three malformed-dictionary regressions. |

The zero fix follows the IBM numeric-field layout in [SAS TS-140](https://support.sas.com/techsup/technote/ts140.pdf).
It is not magnitude-based rounding. Real numeric fields in this release are verified;
unsupported noncontiguous layouts fail. The helper checks pandas reader layout
attributes, so future pandas versions/layouts require regression validation.

Existing tests were not removed. Real component comparisons were strengthened with
`check_exact=True`; the tiny-value policy test now explicitly enables the preserved
restriction and adds a default-preservation case. No targets or predictor sets were
changed simply to obtain passing tests.

## E. Remaining limitations: blockers versus improvements

There are **no known functional blockers for consuming the configured tasks** in
the verified local environment. Reproduction elsewhere requires the listed raw
files, documentation snapshots, inventories, rules and installed dependencies.
Loading a different output root must be explicit; generated configs/manifests are
run-specific. The legacy artifacts should not be mistaken for the corrected outputs.

Scientific qualifications remain: unweighted cross-sectional sampling; source
top coding/imputation; imperfect ascertainment of diagnosis; possible post-diagnosis
predictors; unresolved public-data relatedness; survey-specific population/wording
differences; unselected unknown types; incomplete source notes; three retained weight
range discrepancies. Study-specific design/weight review, temporal validation and
broader independent datasets are required for corresponding scientific claims.
These are blockers for unsupported population/prospective/generalization claims,
not blockers to loading and exploring the documented classification inputs.

Optional future improvements include broader OS/version testing, more parser/error
coverage, richer grouping information if legitimately available, and review of
additional candidate targets. They do not authorize additional stages in this task.

## F. Teammate handoff and reproducibility

The runnable [example](../examples/inspect_classification.py) uses only public
classification APIs. From the project root:

```python
from survey_ml.classification import list_tasks, load_task_by_id
available = list_tasks()
task = load_task_by_id("nhanes_2017_2018_diabetes")
X, y = task.X, task.y
types, metadata = task.feature_types, task.metadata
provenance, splits = task.provenance, task.splits
related_source = metadata["source_group_id"]
X_train, y_train = task.partition("train")
```

For a newly reproduced output, supply `root="<run-directory>/classification"`.
Use training observations only for future meta-features used to choose a classifier;
any fitted preprocessing belongs inside the corresponding training folds.
The [README](../README.md) contains the complete two-command CLI reproduction
sequence, terminal/PyCharm setup, current paths and installation commands.

To add a target, copy a reviewed task TOML, choose an explicit mapping/eligibility,
review every included predictor and relevant skips, assign a unique ID and correct
source-group ID, and validate/build in a fresh destination. To use a local unrelated
CSV, configure one `tabular_csv` component and inventory, supply `variable_json`
definitions and justified semantic rules, and use the same `run-pipeline` command.
`tests/test_verification.py::test_unrelated_csv_entire_public_cli_pipeline` is the
executable configuration example. The historic `[survey]`/`release` keys represent
source name and dataset version for this adapter, not an assumed survey cycle.

This handoff establishes reproducible inputs and interfaces. It makes no claim
about classifier accuracy or the usefulness of information-theoretic meta-features.
