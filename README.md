# Survey ML research pipeline

Python 3.11+ pipeline for graduate research on dataset characteristics and classifier
selection. Our implementation responsibility ends at **Stage 3**: ingestion,
documentation/harmonization, and reusable classification tasks. Meta-features,
classifiers and meta-models belong to other team members and are not implemented.

See the [functional verification report](docs/verification_report.md) for evidence,
defects corrected, dataset inventory and remaining scientific limitations. Earlier
stage completion reports are historical snapshots, not current output specifications.

## Environment

From the project root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest
```

Use `.venv/bin/python` and `.venv/bin/survey-ml` on macOS/Linux. Windows/Python
3.12.3 is verified; other environments are not. The dev extra includes pytest and
coverage. [The resolved environment](docs/environment-verification.txt) records the
audited versions; dependency bounds are not a lock for future scientific runs.

In PyCharm open this directory, select `.venv/Scripts/python.exe`, use pytest as
the test runner, and set the project root as the working directory. A run
configuration may use module `survey_ml` with the same arguments shown below.
The editable install permits imports without PYTHONPATH changes.

## Inputs and the complete reproducible workflow

Existing local inputs are eight NHANES 2017-2018 XPT components (DEMO, MCQ, DIQ,
BMX, BPX, GHB, GLU, TCHOL; suffix `_J`) and the NHIS 2024 Sample Adult ZIP.
Preserve them under the configured `data/raw` directories. Stage 2 also needs the
eight cached NHANES HTML dictionaries, NHIS `Adult.sas`, and the full Sample Adult
codebook PDF. Configured inventories and reviewed harmonization rules are versioned.
No additional survey cycles are required. `download --config <survey.toml>` can
retrieve the configured CDC components and their linked dictionaries; the full NHIS
codebook/SAS documentation paths must also exist before harmonization.

The following sequence executes raw files through all three stages. Choose absent
output directories; existing destinations are intentionally rejected.

```powershell
.\.venv\Scripts\survey-ml.exe run-pipeline --survey-config configs/nhanes_2017_2018.toml --task-config configs/classification/nhanes_2017_2018_diabetes.toml --output-dir data/reproductions/nhanes_run1
.\.venv\Scripts\survey-ml.exe run-pipeline --survey-config configs/nhis_2024.toml --task-config configs/classification/nhis_2024_diabetes.toml --output-dir data/reproductions/nhis_run1
```

This command binds each stage to the manifest just produced, without manual
DataFrame edits or choosing the newest manifest heuristically. Each destination has
`ingested/`, `standardized/`, `classification/`, `metadata/`, `reports/`, generated
`configs/`, and `workflow.json`. Repeat with new directories to verify reproducibility.
Generated configs make the individual stage calls reviewable and repeatable.

Individual-stage commands remain available:

```powershell
.\.venv\Scripts\survey-ml.exe validate-config --config configs/nhanes_2017_2018.toml
.\.venv\Scripts\survey-ml.exe run ingestion --config configs/nhanes_2017_2018.toml
.\.venv\Scripts\survey-ml.exe run harmonization --config configs/nhanes_2017_2018.toml
.\.venv\Scripts\survey-ml.exe validate-task --config configs/classification/nhanes_2017_2018_diabetes.toml
# A new classification destination is required before construction:
.\.venv\Scripts\survey-ml.exe run classification --config <reviewed-task.toml>
```

The survey templates now point at the audited outputs below. Direct Stage 1/2
exports may replace their configured derived files after validation; task bundles
and `run-pipeline` destinations never overwrite existing artifacts. Prefer the full
workflow for separate reproducible runs. Legacy `data/harmonized`, `data/standardized`
and `data/classification` artifacts remain unchanged as historical records.

## Current tasks and handoff

| Dataset ID | Rows | Predictors | Current artifact root |
|---|---:|---:|---|
| nhanes_2017_2018_diabetes | 5,393 | 47 | data/verification/nhanes_final_a/classification |
| nhis_2024_diabetes | 32,600 | 42 | data/verification/nhis_final_a/classification |

Both targets describe reported diabetes diagnosis history, not clinical laboratory
status or future disease. Predictors retain missing values and semantic types.
Weights/design variables, identifiers, target audit, groups and splits are separate.

```powershell
.\.venv\Scripts\survey-ml.exe list-tasks
.\.venv\Scripts\survey-ml.exe validate-task-data --task-dir data/verification/nhanes_final_a/classification/nhanes_2017_2018_diabetes
.\.venv\Scripts\survey-ml.exe inspect-task --task-dir data/verification/nhis_final_a/classification/nhis_2024_diabetes
.\.venv\Scripts\python.exe examples/inspect_classification.py
.\.venv\Scripts\python.exe examples/inspect_classification.py --dataset-id nhis_2024_diabetes
```

```python
from survey_ml.classification import list_tasks, load_task_by_id

print(list_tasks())  # Configured IDs and artifact locations; no source data loaded.
task = load_task_by_id("nhanes_2017_2018_diabetes")
X, y = task.X, task.y
feature_types, metadata = task.feature_types, task.metadata
provenance, splits, groups = task.provenance, task.splits, task.groups
source_group = metadata["source_group_id"]
X_train, y_train = task.partition("train")
```

Defaults resolve `configs/classification` from the working directory. Supply an
explicit `config_dir` elsewhere, or `root="data/reproductions/nhanes_run1/classification"`
to load a newly reproduced bundle by ID. Teammates need no ingestion internals.
Use only training observations for classifier-selection meta-features and fit
future preprocessing inside training folds. Related tasks share source-group IDs.

## Extension, validation and limits

Add tasks with reviewed TOML target mappings, eligibility, feature lists/exclusions,
split settings and provenance. See [classification methodology](docs/classification.md).
An unrelated local CSV can use `survey.name="tabular_csv"`, one component, a reviewed
inventory, `variable_json` documentation and semantic-type rules. No survey identifier,
weight or joins are required. The legacy `release` key denotes a dataset version,
not a required survey cycle. The complete synthetic CLI example is exercised by
`tests/test_verification.py`; see [the audit guide](docs/verification_report.md).

```powershell
.\.venv\Scripts\python.exe -m pytest --run-integration
.\.venv\Scripts\python.exe -m coverage run --source=survey_ml -m pytest --run-integration
.\.venv\Scripts\python.exe -m coverage report -m
```

Routine tests use synthetic fixtures. Real-data tests opt in and require the local
documented artifacts, including both verification runs; they perform no downloads.
Coverage from the parent test process omits code executed only in subprocess CLI runs.
Logs contain aggregate information, not respondent records. Error cases exit nonzero
(the Python CLI returns 2 for configuration/data errors).

The XPT zero defect is corrected from original bytes in newly verified outputs;
legacy exports retain the former artifact. No broad tiny-value rounding occurs.
NHIS age and sleep-hours types are reviewed integers, preserving survey top/floor
coding. Other unselected variables retain unresolved metadata; some PDF definitions
are incomplete. Public identifiers cannot resolve all relatedness. These exploratory
unweighted cross-sectional tasks do not establish population prevalence, prospective
prediction validity or classifier-selection generalization.

Follow [AGENTS.md](AGENTS.md). Raw/derived data, outputs, environments and coverage
artifacts are excluded from Git. Keep source, small configs, tests and methodology
versioned. See [ingestion details](docs/ingestion.md) and [harmonization details](docs/harmonization.md).
