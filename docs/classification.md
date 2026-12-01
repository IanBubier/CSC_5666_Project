# Stage 3: classification tasks and teammate interface

The functional audit supersedes legacy output locations. Current bundles are under
data/verification/nhanes_final_a/classification and data/verification/nhis_final_a/classification.
Use list_tasks()/load_task_by_id() to resolve the reviewed task configs. See
[the verification report](verification_report.md) for current validation evidence.

Stage 3 creates separate, auditable tasks from the validated Stage 2 tables. It
does not fit preprocessing, calculate research meta-features, or train classifiers.
The current tasks classify **reported diagnosis history at the survey interview**,
not incident disease, undiagnosed disease, clinical laboratory status, or causal risk.

## Task definitions and evidence

The versioned definitions are in `configs/classification/`. A task has a stable
dataset ID, version, source/release and source-group ID, source paths, target mapping,
eligibility rules, explicitly selected predictors, exclusion reasons, and split settings.
All paths resolve against the TOML location. `validate-task` validates the definition
without reading data; construction also validates inputs and their checksums.

| Task | Target and population | Mapping | Invalid responses |
|---|---|---|---|
| nhanes_2017_2018_diabetes | DIQ010, adults aged 20+ at screening | 1 (yes) -> 1; 2 (no) -> 0 | 3 borderline, 7 refused, 9 unknown, and missing excluded |
| nhis_2024_diabetes | DIBEV_A, Sample Adult 18+, HHSTAT_A=1, RECTYPE=10, SRVY_YR=2024 | 1 (yes) -> 1; 2 (no) -> 0 | 7 refused, 8 not ascertained, 9 unknown, and missing excluded |

NHANES asks about ever having been told of diabetes by a health professional. The
pregnancy-exclusion wording applies to women aged 20+; the public DIQ010 universe
starts at age 1. Restricting this task to 20+ also matches the adult education and
several comorbidity question universes. It is an explicit project restriction, not
the original survey population. See [CDC DIQ_J documentation](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DIQ_J.htm#DIQ010).

NHIS asks about ever being told of diabetes by a health professional, with a fill
excluding gestational diabetes and prediabetes. Its public-use codebook page 113
defines DIBEV_A and its Sample Adult universe. The cached PDF and SAS formats were
cross-checked; the PDF page was also rendered and visually inspected. See the
[2024 CDC documentation page](https://www.cdc.gov/nchs/nhis/documentation/2024-nhis.html)
and [Sample Adult codebook](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Dataset_Documentation/NHIS/2024/adult-codebook.pdf).
These definitions are similar but not equivalent. Respondents are never pooled.
Proxy responses may be present; the label describes reported history, not confirmed disease.

The selected source manifest pins the standardized table, dictionary, missingness
matrix and original Stage 1 table by SHA-256. Original target codes are copied from
that unchanged Stage 1 table into an all-source-row audit. The audit also contains
standardized targets, missingness reasons, source position, identifier and an
exclusion reason. Eligibility rules run in configuration order; the first failure
wins. Invalid targets are then excluded. Counts are mutually exclusive and sum to
the original population. Previously undocumented nonmissing target codes cause an
error, not an automatic exclusion. Missing predictors never cause row exclusions.

## Predictor review and scientific limits

The configurations enumerate 47 NHANES and 42 NHIS predictors without a feature
count cap. They cover reviewed demographics, socioeconomic context, comorbidities,
and examination measures (NHANES) or reported behaviors (NHIS). Source metadata,
semantic types, units, value labels, eligibility and documentation references are
copied into each task. Every source column has a selection/exclusion decision.

Direct targets, target dependencies, identifiers, grouping fields, weights and
design/administrative fields are prohibited in X. The whole NHANES diabetes module
is excluded. NHIS diabetes treatment, diagnosis-age and type fields are excluded;
prediabetes and gestational-history fields are also conservatively excluded.
`features.risk_evidence` distinguishes documented leakage, suspected leakage,
representation issues and redundant representations. The default exclusion reason
means a field has not been selected after initial review; it does not assert that
every omitted field leaks the target. Exact target copies are rejected, and exact
equivalent predictor pairs are reported without dropping them. No correlation,
mutual-information or predictive-performance feature selection is performed.

Glycemic laboratory measures and diabetes-management advice are excluded as
suspected diagnostic/treatment proxies. One of each redundant race, cholesterol-unit,
BMI-category, food-security and activity recode is selected where applicable.
BMI plus height/weight and repeated blood-pressure readings remain because they
are distinct documented measurements/derivations, not exact duplicate columns.
Full feature lists and explicit exclusions are in TOML and the bundle metadata.

Comorbidities and current behaviors/measurements may follow diagnosis. This is a
cross-sectional history-classification prototype: it must not be reused for
prospective prediction without a separate temporal and availability review.
Undocumented indirect leakage cannot be ruled out automatically. Survey subsampling,
nonresponse and questionnaire skips still affect missingness.

The audited Stage 1 reader now verifies canonical numeric zero bytes rather than
rounding tiny values. Newly regenerated tables contain corrected zeros; historical
artifacts remain unchanged. Initial predictor exclusions are retained as an explicitly
historical selection decision, not evidence that the corrected source is still broken.
An optional features.reject_tiny_numeric restriction is available for reviewed
source-quality policies; the default preserves legitimate small measurements.

NHIS AGEP_A and SLPHOURS_A are now reviewed discrete fields. Age retains the 85+ top
code; sleep retains survey rounding and the code 1 for less than one hour. NHANES
age remains top-coded at 80. Original source codes remain available in Stage 1.
Some NHIS recodes incorporate CDC's upstream processing/imputation; no additional
imputation is done here. Categorical values retain Stage 2 codes and dtypes.

## Partitions and relationships

Both tasks request a 20% test split with seed 42. Rows are sorted by stable
observation IDs before splitting. IDs use `source_group_id:respondent_id`; string
IDs retain leading zeros. For an unrelated frame without IDs, the generic builder
requires an input checksum and uses `source_group_id:checksum:row:position`.
Such positional IDs are valid only for those exact source bytes and row order.

Ordinary splitting uses stratified shuffle. Configured `group_columns` require
`group_stratified`. Exact identical predictor profiles are conservatively grouped
even without explicit group columns, regardless of target value. These profiles
are not asserted to be the same person. No rows are removed. Explicit groups and
identical-profile groups are unioned so neither can cross partitions.

For a paired predictor extension, `split.profile_columns` can list a nonempty
subset of the selected predictors. Grouping then compares those columns, preserving
the baseline groups when added predictors distinguish previously identical profiles.
The default uses all selected predictors. The ten-predictor definitions use the six
baseline columns, the same seed and the same eligibility and target rules. The
saved duplicate-profile count still refers to the entire predictor table.

For grouped data, 256 reproducible GroupShuffleSplit candidates are considered.
Candidates missing a class in either partition are rejected. The first candidate
minimizing test-size deviation plus the sum of absolute class-proportion deviations
in both partitions is selected. This uses labels solely for stratification, not
for feature selection or model fitting. There is no global optimality guarantee;
no feasible candidate causes an actionable error. Classes with fewer than two
observations fail; no unstratified fallback, balancing, oversampling or undersampling
is used. Every class must occur in each partition.

One pair of NHIS observations has identical selected predictor profiles, triggering
grouped splitting. The result is 6,521 test rows rather than exactly 6,520. NHANES has
no identical full profiles. Saved groups and assignments are validated on reload.
Public identifiers cannot identify every related NHANES household member. PSU and
strata are retained but are not assumed to be household identifiers; the current
split is not a design-based or geographic generalization evaluation.

Source-group IDs are `nhanes_2017_2018` and `nhis_2024`. Future tasks from the same
source release must reuse the corresponding group ID for meta-model evaluation.
Different target IDs do not establish statistical independence, and two releases
cannot establish broad classifier-selection generalization. Further cycles may
also have related sampling structure requiring broader grouping.

Survey weights and design variables live in `observations`, never X. The prototype
splits and counts are unweighted. NHANES examination predictors require appropriate
MEC/design review before population inference; fasting weights are preserved but
fasting glucose predictors are excluded. NHIS weights remain original strings.
No population prevalence estimates are claimed.

## Storage and interface

Each `data/classification/<dataset_id>/` bundle contains:

- `X.parquet`, `y.parquet`: predictors and integer target labels.
- `splits.parquet`, `groups.parquet`: stable observation membership and groups.
- `observations.parquet`: original identifiers, protected metadata, source position.
- `audit.parquet`: every source respondent and its inclusion/exclusion decision.
- `missingness.parquet`: Stage 2 reason matrix restricted to selected observations/features.
- `metadata.json`: definition, source provenance and checksums, semantic metadata,
  decisions, counts, actual splitting algorithm, Python/dependency versions and Git state.

All tabular artifacts preserve a named `observation_id` index. X/y/splits/groups/
observations/missingness have identical indices. Audit covers all source respondents.
Parquet round trips are compared before publishing the complete bundle via a directory
rename. Checksums are verified on reload. Existing bundles are never overwritten;
use a new output root for reproduction or a new task version/ID for scientific changes.
Avoid concurrent writes to the same destination. A failed multi-task run may leave
earlier fully validated bundles, but never publishes a partial task as complete.

`data/classification/inventory.json` has one record per task, with source, target,
counts/proportions, predictor missingness, semantic-type counts and split sizes.
These are descriptive QC summaries, not the Stage 4 extraction engine.

```python
from survey_ml.classification import load_task_by_id

task = load_task_by_id("nhanes_2017_2018_diabetes")
X, y = task.X, task.y
feature_types, metadata = task.feature_types, task.metadata
groups, splits = task.groups, task.splits
X_train, y_train = task.partition("train")
assert X_train.index.equals(y_train.index)
assert not set(X_train.index) & set(task.partition("test")[0].index)
```

Stage 4 and benchmarking should import this package, not CDC ingestion code.
Calculate any meta-features used for classifier selection on `partition("train")`
only. Within future cross-validation, calculate them on the corresponding inner
training subset. Fit imputation, encoding, scaling, discretization and predictive
feature selection inside the relevant training folds. No such transformations
are fitted here. `examples/inspect_classification.py` is an executable handoff.

## Commands

Run these from the project root in PowerShell (the editable install is unchanged):

```powershell
.\.venv\Scripts\survey-ml.exe list-tasks
.\.venv\Scripts\survey-ml.exe validate-task --config configs/classification/nhanes_2017_2018_diabetes.toml
.\.venv\Scripts\survey-ml.exe build-task --config configs/classification/nhanes_2017_2018_diabetes.toml
# Equivalent single-task command: run classification --config <task.toml>
.\.venv\Scripts\survey-ml.exe build-tasks --config-dir configs/classification
.\.venv\Scripts\survey-ml.exe task-summary --task-dir data/verification/nhanes_final_a/classification/nhanes_2017_2018_diabetes
.\.venv\Scripts\survey-ml.exe validate-task-data --task-dir data/verification/nhis_final_a/classification/nhis_2024_diabetes
.\.venv\Scripts\survey-ml.exe inspect-task --task-dir data/verification/nhis_final_a/classification/nhis_2024_diabetes
.\.venv\Scripts\survey-ml.exe task-inventory --task-dir data/verification/nhanes_final_a/classification/nhanes_2017_2018_diabetes --task-dir data/verification/nhis_final_a/classification/nhis_2024_diabetes --output outputs/task_inventory.json
.\.venv\Scripts\python.exe examples/inspect_classification.py
.\.venv\Scripts\python.exe -m pytest --run-integration
```

Build commands need absent destinations; the validated local bundles already exist.
For an in-memory reproducibility check use `construct(config_path, export=False)`.
In PyCharm use module `survey_ml`, the same command arguments, the project root as
working directory, and `.venv/Scripts/python.exe`. On other systems substitute the
environment's Python/entry-point path. Exit 2 indicates invalid inputs/definitions.

## Adding tasks and external tables later

Copy a reviewed task TOML; choose a unique ID/version and reuse its source-group ID
when respondents overlap. Pin the correct Stage 2 manifest and snapshots. Document
the target, explicit code map, missing/ambiguous exclusions, population and leakage
review. Select predictors from the dictionary and record exclusions/evidence.
Configure the split and any known grouping columns, validate, build, reload, inspect
the audit, and add synthetic and local integration tests.

The current target builder supports documented single-column binary or multiclass
code maps. Multi-variable clinical/derived targets are deliberately not inferred.
A future derived rule needs an explicit source-neutral callable, a complete
`target.dependencies` list, documented thresholds and synthetic tests; target
dependencies are already prohibited from X. This extension was not implemented.

For a future unrelated repository, implement the existing SourceAdapter contract
(`validate_component`, `validate_table`, `assemble`) returning SourceDataset with
column provenance and optional identifier. Register it in the ingestion adapter
factory and explicitly extend configuration validation/documentation handling for
that source. Pass its documented standardized DataFrame and dictionary to
`build_task(frame, dictionary, definition, reasons=..., provenance=...)`; neither
survey variables, weights nor multiple components are required. File construction
uses the existing Stage 2 manifest schema. The audit added a minimal local tabular_csv adapter and variable_json documentation
provider to demonstrate this path through the public CLI; no repository-specific
adapter, plugin framework or additional target rule was added.

## Candidate tasks left pending

| Candidate | Available evidence | Remaining work |
|---|---|---|
| Asthma history | NHANES MCQ010: ever told, age 1+; NHIS ASEV_A: ever told, adults 18+; yes/no codes 1/2 | Choose populations; exclude current-asthma, attack, emergency-care and onset-age follow-ups; assess relationship to diabetes task |
| Coronary disease history | NHANES MCQ160C: age 20+; NHIS CHDEV_A: adults 18+; yes/no codes 1/2 | Distinguish CHD from angina, heart attack, heart failure and stroke; review follow-ups/related-label predictors |
| Hypertension | NHIS HYPEV_A: adults 18+, code 1 includes respondents taking medication; BPX measurements exist in NHANES but the BPQ diagnosis component was not ingested | Resolve self-report versus measured definitions; handle repeated measurements and zero-decoding issue; do not equate the sources |

Candidate evidence is from the cached official [NHANES MCQ_J dictionary](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/MCQ_J.htm)
and NHIS codebook pages 34, 41 and 45. These candidates were not constructed:
each needs its own predictor/leakage review. No additional downloads or cycles are required for the two completed tasks.
