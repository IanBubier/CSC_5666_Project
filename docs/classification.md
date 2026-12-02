# Stage 3: classification tasks and teammate interface

The [release guide](prediction_questions.md) documents all 108 registered tasks.
Use `list_tasks()` to find their configured paths and `load_task_set()` to load
a collection by diagnosis, release or predictor set.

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

The 18 releases each have paired six- and ten-predictor tasks for diabetes,
hypertension and asthma. Eligibility starts at age 20. The task maps an explicit
yes to 1 and no to 0. The release guide documents response exclusions, wording
differences and the handling of borderline diabetes.

The selected source manifest pins the standardized table, dictionary, missingness
matrix and original Stage 1 table by SHA-256. Original target codes are copied from
that unchanged Stage 1 table into an all-source-row audit. The audit also contains
standardized targets, missingness reasons, source position, identifier and an
exclusion reason. Eligibility rules run in configuration order; the first failure
wins. Invalid targets are then excluded. Counts are mutually exclusive and sum to
the original population. Previously undocumented nonmissing target codes cause an
error, not an automatic exclusion. Missing predictors never cause row exclusions.

## Predictor review and scientific limits

The six shared predictors and four additional predictors for each target
are listed in the [release guide](prediction_questions.md). The extended tasks
include the two other diagnosis histories. These interview responses may reflect
conditions or consequences that occurred after the target diagnosis.

Identifiers, known grouping fields, survey weights, design variables, the target
and its direct dependencies stay outside X. Each task records predictor types,
missingness and column-level selection decisions. Each predictor retains its
reviewed Stage 2 representation. Learned preprocessing belongs inside training folds.

## Partitions and relationships

The registered tasks request a 20% test split with seed 42. Rows are sorted by stable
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

Each release shares one source-group ID across its diagnoses and predictor sets.
Keep NHIS 2019 and 2020 together in meta-level evaluation because some adults
were reinterviewed. Survey weights and design variables remain outside X.
All reported counts are unweighted.

## Storage and interface

Each registered task bundle contains:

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

The `task-inventory` command writes one record per requested task, with source, target,
counts/proportions, predictor missingness, semantic-type counts and split sizes.
These are descriptive QC summaries, not the Stage 4 extraction engine.

```python
from survey_ml.classification import load_task_by_id

task = load_task_by_id("nhanes_2017_2018_diabetes_core6")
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
.\.venv\Scripts\survey-ml.exe validate-task --config configs/classification/nhanes_2017_2018_diabetes_core6.toml
.\.venv\Scripts\survey-ml.exe build-task --config configs/classification/nhanes_2017_2018_diabetes_core6.toml
# Equivalent single-task command: run classification --config <task.toml>
.\.venv\Scripts\survey-ml.exe build-tasks --config-dir configs/classification
.\.venv\Scripts\survey-ml.exe task-summary --task-dir data/core6/nhanes_2017_2018/classification/nhanes_2017_2018_diabetes_core6
.\.venv\Scripts\survey-ml.exe validate-task-data --task-dir data/core6/nhis_2024/classification/nhis_2024_diabetes_core6
.\.venv\Scripts\survey-ml.exe inspect-task --task-dir data/core6/nhis_2024/classification/nhis_2024_diabetes_core6
.\.venv\Scripts\survey-ml.exe task-inventory --task-dir data/core6/nhanes_2017_2018/classification/nhanes_2017_2018_diabetes_core6 --task-dir data/core6/nhis_2024/classification/nhis_2024_diabetes_core6 --output outputs/task_inventory.json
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

Coronary disease history is a predictor in the current collection. Defining it
as a new target would require its own eligibility and leakage review, including
removing the coronary disease question from the predictors.
