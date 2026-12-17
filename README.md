# Survey ML research pipeline

Python 3.11+ pipeline for graduate research on dataset characteristics and classifier
selection. **Stages 1–3** provide ingestion, documentation/harmonization, and reusable
classification tasks. **Stage 4** calculates eight information-theoretic descriptors,
benchmarks GaussianNB, Logistic Regression, shallow Random Forest, and shallow XGBoost,
and evaluates a logistic meta-classifier with complete survey releases held out. The
current experiments are exploratory: they test whether descriptors are *associated*
with relative classifier performance, not whether they cause it or improve selection
beyond a fixed baseline.

The current collection has **54 six-predictor datasets and 54 paired ten-predictor datasets**. Each of 11 NHANES cycles
and seven NHIS years contributes both predictor sets for diabetes, hypertension and
asthma diagnosis history among adults aged 20 or older. Each dataset belongs to a
single release, giving 108 registered tasks in total. See the
[dataset guide and release counts](docs/prediction_questions.md) and the
[verification report for the original workflow](docs/verification_report.md).

## Start here: choose what you want to do

This is a local Python program with two interfaces:

- **Terminal commands (CLI):** prepare datasets, validate files, inspect tasks and
  run the classifier-selection prototype.
- **Python API:** prepare datasets from configuration, or load validated Pandas
  tables into a script or notebook for downstream research. No server or API key
  is required.

There is no graphical application. PyCharm can run the same commands or Python code.
If you only need to develop meta-features or classifiers, install the package and
load a completed task; you do not need to rerun ingestion.

| I want to... | Go to |
|---|---|
| Install and run the project | [Set up your environment](#set-up-your-environment) |
| Use the prepared datasets in Python | [Load a task through the Python API](#load-a-task-through-the-python-api) |
| Load several datasets in one Python call | [Load a set of tasks](#load-a-set-of-tasks) |
| Build all releases for one diagnosis | [Find and inspect the current datasets](#find-and-inspect-the-current-datasets) |
| Use the ten-predictor datasets | [Compare predictor sets](#compare-predictor-sets) |
| Rebuild datasets from raw files | [Run the complete preparation workflow](#run-the-complete-preparation-workflow) |
| Prepare a dataset from Python | [Prepare and load a dataset from Python](#prepare-and-load-a-dataset-from-python) |
| Find other available Python functions | [Python API reference](#python-api-reference) |
| Implement the remaining research stages | [Teammate development guide](#teammate-development-guide) |
| Run tests or diagnose a problem | [Check your work and troubleshoot](#check-your-work-and-troubleshoot) |

## Set up your environment

Open the project directory (the folder containing this README and `pyproject.toml`)
in a terminal. All commands below assume that directory is your working directory.
With Python 3.11 or newer installed, run these commands in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\survey-ml.exe --help
```

Use `.venv/bin/python` and `.venv/bin/survey-ml` on macOS/Linux. Windows/Python
3.12.3 is verified; other environments are not. The dev extra includes pytest and
coverage. [The resolved environment](docs/environment-verification.txt) records the
audited versions; dependency bounds are not a lock for future scientific runs.

In PyCharm open this directory, select `.venv/Scripts/python.exe`, use pytest as
the test runner, and set the project root as the working directory. A run
configuration may use module `survey_ml` with the same arguments shown below.
The editable install permits imports without PYTHONPATH changes; edits to source
code are immediately available in this environment. The commands use the virtual
environment explicitly, so activating it is optional.

**Getting the data:** Git contains code and configurations, but excludes raw files
and generated datasets. A teammate needs either complete classification task bundles
shared by the team, or the raw files and documentation listed below to reproduce them.
Copy a whole task directory, including `metadata.json` and every Parquet file, and
keep its contents unchanged. See the explicit-root loading example below if your
copy is in a different location.

## Load a task through the Python API

The API is the set of Python functions and objects exposed by this package. Put
the following code in a script or notebook using the project's interpreter:

```python
from survey_ml.classification import core6_partition, list_tasks, load_task_by_id

print(list_tasks())  # Configured IDs and locations; does not load the data.
task = load_task_by_id("nhanes_2017_2018_diabetes_core6")

X_train, y_train = task.partition("train")
X_test, y_test = task.partition("test")
feature_types = task.feature_types
provenance = task.provenance
source_group = task.metadata["source_group_id"]

print(X_train.shape, y_train.shape)

# For a comparison across releases, request common predictor names and coding.
X_common, y_common, common_types = core6_partition(task, "train")
```

The six predictors are age, recorded sex, lifetime smoking of at least 100 cigarettes,
and histories of coronary heart disease, heart attack and stroke. The outcome is
the reported diagnosis named in the task ID (yes = 1, no = 0).
`task.partition()` returns the saved survey columns for the requested split.
`core6_partition()` uses that same split, groups age into 20–39, 40–59, 60–79
and 80+, and aligns the survey response labels while preserving missing predictors.
Use `common_types` with `X_common`. The Stage 4 CLI uses the saved survey columns.

The loader checks bundle checksums and validates alignment. It returns a
`ClassificationTask` with these attributes:

| Attribute | What you receive |
|---|---|
| `X`, `y` | Full predictor DataFrame and target Series, indexed by observation ID |
| `feature_types` | Dictionary mapping each predictor to its semantic type |
| `splits` | Saved train/test assignment for each observation |
| `groups` | Group assignments where available; may be `None` for other tasks |
| `observations` | Observation identifiers and supporting survey metadata |
| `audit`, `missingness` | Source-row inclusion/exclusion decisions and predictor missingness information |
| `metadata`, `provenance` | Task definition, source-group identity, and reproducibility records |

Missing predictors have not been imputed or encoded for a classifier. Use training
observations for classifier-selection meta-features, fit preprocessing inside
training folds, and reserve test observations for held-out evaluation.

By default, task configurations are found in `configs/classification` relative to
the working directory. Supply `config_dir` if running elsewhere. To load a shared
or newly reproduced bundle from another location, supply the **parent directory
containing the dataset-ID folder**:

```python
task = load_task_by_id(
    "nhanes_2017_2018_diabetes_core6",
    root="data/reproductions/nhanes_run1/classification",
)
```

You can also run the existing aggregate-only example:

```powershell
.\.venv\Scripts\python.exe examples/inspect_classification.py
.\.venv\Scripts\python.exe examples/inspect_classification.py --dataset-id nhis_2024_diabetes_core6
```

### Load a set of tasks

`load_task_set()` returns a dictionary keyed by dataset ID. For example, load
all 18 six-predictor asthma tasks and access the training data for each release:

```python
from survey_ml.classification import load_task_set

tasks = load_task_set(question="asthma", predictor_set="core6")
for dataset_id, task in tasks.items():
    X_train, y_train = task.partition("train")
    print(dataset_id, X_train.shape)
```

Combine any of `question`, `survey`, `release`, and `predictor_set` to select a
collection. For example, `load_task_set(question="diabetes", survey="nhis",
release="2024")` loads the six- and ten-predictor pair. NHANES release labels
use hyphens, such as `"2017-2018"`. With no filters the call loads all 108
reviewed tasks into memory. Each task keeps its own respondents, columns and
splits.

For a custom set, pass the IDs of the tasks you want in the desired order. By default the API locates each bundle through its
configuration. For a shared copy or completed question batch, pass the directory
containing the task folders as `root`:

```python
tasks = load_task_set(
    ["nhis_2023_asthma_core6", "nhis_2024_asthma_core6"],
    root="data/question_batches/asthma_demo/classification",
)
```

All selected bundles must be available and pass the task loader's checks.
A missing or damaged bundle raises `TaskError` for the call.

## Run the complete preparation workflow

For one release and prediction question, the workflow follows these steps:

```text
Raw files -> ingested respondent tables -> standardized tables -> classification tasks
```

### Supply the inputs

Choose the survey release and prediction question first. The survey TOML names the
source files, documentation and harmonization rules. The task TOML names the target,
eligibility rules and predictors. The [source inventories](docs/inventories/) identify
the release-specific inputs. Where an inventory includes an `acquisition` list, stage
each file at its listed project-relative path and check its SHA-256 digest.

| Six-predictor tasks | Survey TOML under `configs/` | Required local inputs |
|---|---|---|
| NHANES | `<release>_core6.toml`, e.g. `nhanes_1999_2000_core6.toml` | DEMO, DIQ, BPQ, MCQ and SMQ XPT components and their HTML codebooks |
| NHIS | `nhis_<year>_core6.toml` for 2019–2022 and 2025. Use `nhis_2023.toml` or `nhis_2024.toml` for the two earlier preparations. | Annual Sample Adult ZIP, component documentation, Sample Adult SAS definitions and full codebook PDF |

For either survey, select `configs/classification/<release>_<question>_core6.toml`.
For the ten-predictor version, use both `configs/<release>_extended10.toml` and
`configs/classification/<release>_<question>_extended10.toml` with the same raw files.
These survey configs apply the extended harmonization rules.

### Run all three stages

The following sequence executes raw files through all three stages. Choose absent
output directories; existing destinations are intentionally rejected.

```powershell
.\.venv\Scripts\survey-ml.exe run-pipeline --survey-config configs/nhanes_2017_2018_core6.toml --task-config configs/classification/nhanes_2017_2018_diabetes_core6.toml --output-dir data/reproductions/nhanes_run1
.\.venv\Scripts\survey-ml.exe run-pipeline --survey-config configs/nhis_2024.toml --task-config configs/classification/nhis_2024_diabetes_core6.toml --output-dir data/reproductions/nhis_run1
```

This command binds each stage to the manifest just produced, without manual
DataFrame edits or choosing the newest manifest heuristically. Each destination has
`ingested/`, `standardized/`, `classification/`, `metadata/`, `reports/`, generated
`configs/`, and `workflow.json`. Repeat with new directories to verify reproducibility.
Generated configs make the individual stage calls reviewable and repeatable.

When several prediction questions use the same survey release and predictor set,
prepare that release once and pass each reviewed task definition to
`run-release-pipeline`. It binds every task to the fresh Stage 1 and Stage 2
artifacts created in that output directory; it does not rely on dated manifests in
the task templates.

```powershell
.\.venv\Scripts\survey-ml.exe run-release-pipeline --survey-config configs/nhanes_1999_2000_core6.toml --task-config configs/classification/nhanes_1999_2000_diabetes_core6.toml --task-config configs/classification/nhanes_1999_2000_hypertension_core6.toml --task-config configs/classification/nhanes_1999_2000_asthma_core6.toml --output-dir data/reproductions/nhanes_1999_2000_core6_all_targets
```

Use a new output directory for every run. The resulting `workflow.json` contains a
`task_bundles` mapping from each dataset ID to its saved classification bundle.

### Prepare and load a dataset from Python

`survey_ml.workflow.run_pipeline()` is the preparation API used by the
`run-pipeline` CLI command. It accepts two configuration paths and a fresh output
directory. It returns a **workflow report dictionary and the path to
`workflow.json`**, not a `ClassificationTask`. Load the saved task afterward:

```python
from pathlib import Path
from survey_ml.workflow import run_pipeline
from survey_ml.classification import load_task

report, report_path = run_pipeline(
    Path("configs/nhanes_2017_2018_core6.toml"),
    Path("configs/classification/nhanes_2017_2018_diabetes_core6.toml"),
    Path("data/reproductions/nhanes_python_run1"),
)
task = load_task(report["stages"]["classification"])
X_train, y_train = task.partition("train")
print(report["status"], report_path, X_train.shape)
```

The example requires the configured local raw files and documentation. It does
not download missing inputs. The workflow validates source/task agreement,
ingests data, harmonizes variables, constructs and reloads the task, and records
the manifests linking those stages. Existing output roots are rejected. Failures
after stage execution begins leave a failed `workflow.json`; errors during initial
configuration checks can occur before a report exists. Use a new destination
after correcting a failed run.

For a teammate's CSV, use the same function with their source and task TOMLs.
There is no automatic `prepare(csv_path)` API: variable meanings, missing codes,
target mappings, eligibility and predictor choices require reviewed configuration.
See [adding a source](#add-another-classification-task-or-source) below.

### Run an individual stage

Individual-stage commands remain available. Stage 2 requires a successful Stage 1
output and matching manifest; Stage 3 requires the configured Stage 2 artifacts.
For a fresh end-to-end run, the commands above manage those dependencies for you.

```powershell
.\.venv\Scripts\survey-ml.exe validate-config --config configs/nhanes_2017_2018_core6.toml
.\.venv\Scripts\survey-ml.exe run ingestion --config configs/nhanes_2017_2018_core6.toml
.\.venv\Scripts\survey-ml.exe run harmonization --config configs/nhanes_2017_2018_core6.toml
.\.venv\Scripts\survey-ml.exe validate-task --config configs/classification/nhanes_2017_2018_diabetes_core6.toml
# A new classification destination is required before construction:
.\.venv\Scripts\survey-ml.exe run classification --config <reviewed-task.toml>
```

The survey templates now point at the audited outputs below. Direct Stage 1/2
exports may replace their configured derived files after validation; task bundles
and `run-pipeline` destinations never overwrite existing artifacts. Prefer the full
workflow for separate reproducible runs. Historical source tables are retained in `data/harmonized` and `data/standardized`.

## Python API reference

The recommended entry points are `run_pipeline()` for preparation and the exports
from `survey_ml.classification` for consumption. Other module-level functions
below support individual stages when you need explicit control over their inputs
and manifests. Internal parsing/building helpers are not a shortcut around those
validation and provenance requirements.

| Import location | Function or object | Behavior / return value |
|---|---|---|
| `survey_ml.workflow` | `run_pipeline(survey_path, task_path, output_dir)` | Runs Stages 1-3 into a new root; returns `(report, report_path)` |
| `survey_ml.classification` | `list_tasks(config_dir="configs/classification")` | Lists configured IDs and artifact paths without loading datasets |
| `survey_ml.classification` | `load_task_set(dataset_ids=None, *, question=None, survey=None, release=None, predictor_set=None, root=None, config_dir=..., matrix=...)` | Loads explicit IDs or a filtered release-matrix collection into a dictionary of validated tasks |
| `survey_ml.classification` | `load_task_by_id(dataset_id, root=None, *, config_dir="configs/classification")` | Loads and validates a task using configuration or an explicit artifact parent directory |
| `survey_ml.classification` | `load_task(directory)` | Loads and validates the task directory that directly contains `metadata.json` |
| `survey_ml.classification` | `ClassificationTask` | Object containing X/y, types, splits, groups and audit/provenance metadata |
| `ClassificationTask` instance | `task.validate()` | Checks in-memory task invariants; returns the task or raises an error |
| `ClassificationTask` instance | `task.partition("train")` or `task.partition("test")` | Returns aligned copies of X/y for the saved partition; fits no preprocessing |
| `survey_ml.classification` | `core6_partition(task, "train")` | Returns comparison X, y and feature types for a reviewed six-predictor task, using common column names, age bands and response labels |
| `survey_ml.config` | `load_config(path)` | Loads/validates a survey/source TOML and resolves its raw-data path |
| `survey_ml.classification.settings` | `load_definition(path)` | Loads/validates a task TOML; returns `(config, resolved_paths)` |
| `survey_ml.ingestion.pipeline` | `run_ingestion(config, config_path, *, action="export", components=None, download=False, refresh=False)` | Runs the selected ingestion action; returns `(manifest, manifest_path)` |
| `survey_ml.harmonization.pipeline` | `generate_dictionary(config, config_path)` | Writes the variable dictionary; returns `(dictionary, dictionary_path)` |
| `survey_ml.harmonization.pipeline` | `run_harmonization(config, config_path, *, export=True)` | Harmonizes against configured Stage 1 provenance; returns `(manifest, manifest_path)` |
| `survey_ml.classification.pipeline` | `construct(path, *, export=True)` | Builds a validated task from a task TOML and Stage 2 artifacts; returns `ClassificationTask`; saves by default |
| `survey_ml.classification.batch` | `build_question(question, output_dir, *, predictor_set="core6", config_dir, matrix)` | Rebuilds the reviewed tasks for the selected predictor set for one diagnosis from prepared inputs. Returns the batch inventory and writes it to `inventory.json`. The config directory and matrix default to project paths. |
| `survey_ml.classification.storage` | `save_task(task, directory)` | Validates and saves a task to a new directory; returns that directory's path |

For example, load a shared bundle without a task configuration lookup:

```python
from survey_ml.classification import load_task, TaskError

try:
    task = load_task(
        "data/core6/nhis_2024/classification/nhis_2024_diabetes_core6"
    )
    task.validate()  # Loading already validates; useful again after in-memory edits.
except TaskError as exc:
    raise SystemExit(f"Cannot use this task: {exc}")
```

`load_task()` verifies saved-file checksums; `task.validate()` checks the current
in-memory object and does not reread those files. Avoid constructing
`ClassificationTask` manually for raw inputs: the preparation pipeline supplies
the required audits, metadata and provenance.

To rebuild only a task from already prepared inputs, call
`construct(Path("configs/classification/my_task.toml"))` from
`survey_ml.classification.pipeline`. That configuration must reference matching
Stage 2 artifacts and a successful manifest. `export=False` constructs and
validates without saving a task bundle. Saving separately requires importing
`save_task` from its storage module; it is not a package-level export.

Individual ingestion/harmonization calls take a configuration returned by
`load_config(path)` **and that same configuration path**. Paths inside TOMLs are
resolved relative to their configuration files; paths passed directly by the
caller are relative to the current working directory unless absolute. The
individual-stage APIs do not automatically update downstream manifest references.
Prefer `run_pipeline()` when executing all stages together.

Configuration failures use `ConfigurationError` from `survey_ml.config`;
ingestion failures use `IngestionError` from `survey_ml.ingestion.errors`; task
failures use `TaskError` from `survey_ml.classification`. These derive from
`ValueError`. Python callers should also account for filesystem `OSError`s and
other validation `ValueError`s; errors are raised rather than returned as CLI
exit codes. The workflow re-raises stage failures. For application-level logging,
configure Python's `logging` module in your calling script; the CLI configures
logging itself. Do not log respondent-level data.

## Find and inspect the current datasets

To rebuild all reviewed six-predictor datasets for one diagnosis, open a terminal
in the project root and use a fresh destination:

```powershell
.\.venv\Scripts\survey-ml.exe build-question asthma --output-dir data/question_batches/asthma_demo
```

Add `--predictor-set extended10` and choose another fresh output directory to build the ten-predictor tasks. The default is `core6`. Use `diabetes`, `hypertension`, or `asthma`. This Stage 3 command requires the
prepared tables, dictionaries and manifests referenced in the release configs.
It selects reviewed rows from the prediction-question matrix and rebuilds each
release independently. In the current matrix each question has 18 reviewed
releases (11 NHANES cycles and seven NHIS years). On a fresh checkout, use
`run-pipeline` to reproduce a single task from raw files. A separate reproduction
directory does not automatically update the input paths in the batch's task TOMLs.
The batch writes one bundle per successful
release under `classification/`. Its `inventory.json` lists built, skipped and
failed releases, reasons, source and retained counts, exclusions, class counts,
predictor missingness and train/test counts. A failed eligible release gives
the command exit code 2; other releases are still attempted. Choose a new
destination for a retry. An interrupted inventory has status `running`.

```python
from survey_ml.classification import load_task_by_id

task = load_task_by_id("nhis_2024_asthma_core6",
                       root="data/question_batches/asthma_demo/classification")
```

The [prediction-question inventory](docs/prediction_questions.md) lists the paired adult diabetes, hypertension and asthma tasks,
including retained counts by release and instructions for reproducing a task. The counts are unweighted.

```powershell
.\.venv\Scripts\survey-ml.exe list-tasks
.\.venv\Scripts\survey-ml.exe validate-task-data --task-dir data/core6/nhanes_2017_2018/classification/nhanes_2017_2018_diabetes_core6
.\.venv\Scripts\survey-ml.exe inspect-task --task-dir data/core6/nhis_2024/classification/nhis_2024_diabetes_core6
```

Each task folder contains `X.parquet`, `y.parquet`, `splits.parquet`,
`observations.parquet`, `audit.parquet`, `missingness.parquet`, `metadata.json`,
and, where groups exist, `groups.parquet`. Parquet stores tables; JSON stores task
definitions, feature types, provenance and file checksums. Use the loader instead
of manually assembling these files.

`list-tasks` lists configured tasks; it does not prove their files are present.
For a six-predictor task, the configured bundle is
`data/core6/<release>/classification/<dataset_id>/`. Ten-predictor bundles are under
`data/extended10/<release>/paired/classification/<dataset_id>/`. A new workflow or
question batch writes into its chosen output directory. Pass that run's
`classification` directory as `root` to load its copy by ID.

## Teammate development guide

### Compare predictor sets

Load the two versions by ID. Each pair contains the same adults, target labels,
respondent groups and train/test assignments. The extended bundle adds four
columns and preserves missing values. The configured location is
`data/extended10/<release>/paired/classification/<dataset_id>/`.

```python
from survey_ml.classification import load_task_by_id

baseline = load_task_by_id("nhis_2024_diabetes_core6")
extended = load_task_by_id("nhis_2024_diabetes_extended10")
X6, y6 = baseline.partition("train")
X10, y10 = extended.partition("train")
assert X6.equals(X10[X6.columns]) and y6.equals(y10)
```

NHANES adds adult education and family income relative to the poverty threshold.
NHIS adds Census region and self-rated general health. Both add the other two
diagnosis histories. Use the extended sets for comparisons within a survey and
keep paired versions together for meta-level evaluation. See the
[release guide](docs/prediction_questions.md) and
[verified ten-predictor inventory](docs/inventories/extended10_verified.json).

### Stage 4 experiments and reproduction

Stage 4 uses only completed Stage 3 task bundles. The expanded experiment uses
108 independently constructed binary tasks: 18 survey releases, three
diagnosis-history targets, and the two reviewed predictor sets. The task bundles,
raw sources, and generated results are deliberately excluded from Git. Build the
bundles first using the Stage 1–3 release workflow above; use a new output directory
for every run.

Install the optional dependencies before running the expanded experiment:

```sh
python -m pip install -e '.[dev,models,report]'
```

The original two-classifier prototype remains useful as a small end-to-end check.
It benchmarks Random Forest and GaussianNB, calculates fold-local descriptors, and
can fit an explicitly **in-sample** logistic selector from the resulting fold records.
The example below uses two six-predictor diabetes tasks. Supply other prepared bundles
by repeating `--task-dir`.

With completed task bundles available locally, run it into a new output directory:

```powershell
.\.venv\Scripts\survey-ml.exe run-prototype --task-dir data/core6/nhanes_2017_2018/classification/nhanes_2017_2018_diabetes_core6 --task-dir data/core6/nhis_2024/classification/nhis_2024_diabetes_core6 --output-dir outputs/prototype_run1
```

It writes fold performance, fold-local meta-features, exact cross-validation
assignments, test performance for both pre-specified base classifiers, and
logistic-selector records when every fold has a unique ROC-AUC winner and both
classifiers win at least once. Check `metadata.json` for the selector status and reason.
In the verified run of this example, one classifier won every fold. Both classifiers'
scores were saved, and the selector status was `not_fitted`.
It never overwrites an existing result folder. Repeated respondent groups stay
together within cross-validation. See [Stage 4 methodology](docs/stage4_prototype.md)
for the corrected discretization and reproducibility contract. The
[correction report](docs/stage4_corrections.md) records a historical run using the
retired task definitions. Earlier numbers in [the historical results](docs/stage4_results.md)
predate these fixes and should not be used as the current descriptor results.

For the full 108-task analysis, put the release-workflow outputs under one task
collection directory (shown below as `data/reproductions/local_task_collection`).
Run the commands in order, replacing output paths with fresh directories. Each
command records its settings, checksums, assignments, and dependency information in
its output artifact.

```sh
# 1. Baseline GaussianNB and Random Forest; also computes fold-local descriptors.
task_args=()
for task in data/reproductions/local_task_collection/*/classification/*(/); do
  task_args+=(--task-dir "$task")
done
python -m survey_ml run-prototype \
  "${task_args[@]}" \
  --output-dir data/reproductions/stage4_base \
  --folds 5 --seed 42

# 2. Additional base classifiers and controlled Random Forest ablations.
for classifier in logistic_regression random_forest_shallow xgboost_shallow \
  random_forest_depth6 random_forest_leaf5; do
  python -m survey_ml benchmark-classifier \
    --task-collection-dir data/reproductions/local_task_collection \
    --output-dir "data/reproductions/stage4_${classifier}" \
    --classifier "$classifier" --folds 5 --seed 42
done

# 3. Select XGBoost's hard-decision threshold using training out-of-fold scores only.
python -m survey_ml benchmark-threshold \
  --task-collection-dir data/reproductions/local_task_collection \
  --output-dir data/reproductions/stage4_xgboost_threshold \
  --classifier xgboost_shallow --folds 5 --seed 42

# 4. Evaluate the four-candidate logistic selector on whole held-out releases.
python -m survey_ml evaluate-selector \
  --task-collection-dir data/reproductions/local_task_collection \
  --prototype-dir data/reproductions/stage4_base \
  --additional-performance-dir data/reproductions/stage4_logistic_regression \
  --additional-performance-dir data/reproductions/stage4_random_forest_shallow \
  --additional-performance-dir data/reproductions/stage4_xgboost_shallow \
  --output-dir data/reproductions/stage4_grouped_selector \
  --selection-metric roc_auc --classifier-set all_four

# 5. Associate training-partition descriptors with relative inner-CV ROC-AUC.
python -m survey_ml analyze-meta-associations \
  --task-collection-dir data/reproductions/local_task_collection \
  --descriptor-artifact-dir data/reproductions/stage4_grouped_selector \
  --performance-dir data/reproductions/stage4_base \
  --performance-dir data/reproductions/stage4_logistic_regression \
  --performance-dir data/reproductions/stage4_random_forest_shallow \
  --performance-dir data/reproductions/stage4_xgboost_shallow \
  --output-dir data/reproductions/stage4_meta_associations \
  --reference-classifier logistic_regression --metric roc_auc \
  --seed 42 --bootstrap-replicates 1000

# The Random Forest ablation uses the default forest as its reference candidate.
python -m survey_ml analyze-meta-associations \
  --task-collection-dir data/reproductions/local_task_collection \
  --descriptor-artifact-dir data/reproductions/stage4_grouped_selector \
  --performance-dir data/reproductions/stage4_base \
  --performance-dir data/reproductions/stage4_random_forest_depth6 \
  --performance-dir data/reproductions/stage4_random_forest_leaf5 \
  --output-dir data/reproductions/stage4_rf_ablation_meta_associations \
  --reference-classifier random_forest --metric roc_auc \
  --seed 42 --bootstrap-replicates 1000

# 6. Create figures and LaTeX/CSV tables from those fresh artifacts.
python scripts/generate_stage4_report_artifacts.py \
  --reproductions-dir data/reproductions \
  --base-dir stage4_base \
  --logistic-dir stage4_logistic_regression \
  --shallow-rf-dir stage4_random_forest_shallow \
  --xgboost-dir stage4_xgboost_shallow \
  --depth6-dir stage4_random_forest_depth6 \
  --leaf5-dir stage4_random_forest_leaf5 \
  --threshold-dir stage4_xgboost_threshold \
  --association-dir stage4_meta_associations \
  --rf-ablation-association-dir stage4_rf_ablation_meta_associations \
  --selector-dir stage4_grouped_selector \
  --output-dir data/reproductions/stage4_report_artifacts
```

The shell loop in step 1 uses zsh's `*(/)` directory filter. In Bash, replace the
loop header with `for task in data/reproductions/local_task_collection/*/classification/*; do`
and ensure that directory contains only task directories. The full interpretation,
expected artifact names, controlled ablations, and report-figure procedure are in
[Stage 4 classifier characteristics](docs/stage4_classifier_characteristics.md).
The generated numbers are descriptive; report release-held-out selector results
against fixed-model baselines, and do not treat the 108 related task rows as
independent samples.

The Stage 4 Python APIs are:

| Import location | Function | Return value |
|---|---|---|
| `survey_ml.metafeatures` | `calculate(X, y, feature_types, continuous_bins=10)` | Eight named descriptors; requires a binary target and at least two predictors |
| `survey_ml.benchmarking` | `benchmark_task(task, folds=5, seed=42)` | Performance and descriptor DataFrames; `return_assignments=True` adds a third fold-assignment DataFrame |
| `survey_ml.benchmarking` | `evaluate_test(task, classifier, seed=42)` | Held-out metrics for one pre-specified classifier |
| `survey_ml.meta_selection` | `build_examples(performance, descriptors)` | Fully matched task/fold records with ROC-AUC winner labels; rejects invalid inputs and exact ties |
| `survey_ml.meta_selection` | `fit_logistic_selector(examples)` | Fitted pipeline and explicitly in-sample predictions; requires both winner classes |
| `survey_ml.prototype` | `run(task_directories, output_dir, folds=5, seed=42)` | Runs/saves the complete prototype and returns its metadata dictionary |

Pass optional arguments by keyword. Example: `calculate(X_train, y_train,
task.feature_types)` uses the task API shown earlier. For an end-to-end run, pass
complete task-bundle directory paths to `run()`, just as with CLI `--task-dir`.
No Stage 4 calculation is implicitly performed by `run_pipeline()`.

Stage 4 requires reviewed predictor types (`continuous`, `discrete`, `binary`,
`nominal`, `ordinal`) and binary targets. The larger encoded target label is the
positive class for both ROC-AUC and average precision; the result tables and
version 3 metadata record that label. Define the target mapping intentionally.
Source-group equality compares identifier values rather than Pandas string dtypes.

| Directory | Teammate responsibility | Expected inputs and outputs |
|---|---|---|
| `src/survey_ml/metafeatures/` | Information-theoretic descriptors | Training fold X/y and feature types -> named descriptor values |
| `src/survey_ml/benchmarking/` | Base-classifier training, evaluation, and threshold checks | Classification tasks -> fold-level comparable performance results |
| `src/survey_ml/meta_selection/` | Logistic selector and descriptor associations | Task descriptors plus classifier results -> selection/association artifacts |

The upstream packages `ingestion/`, `harmonization/`, and `classification/` are
implemented. Consume their public classification interface rather than duplicating
source-specific loading. Some unselected variables still need scientific metadata
review before use in additional tasks.

Shared files such as `__main__.py`, `cli.py`, `config.py`, and `workflow.py` live in
the **parent `src/survey_ml/` directory**, not inside `metafeatures/`:

- `__main__.py` enables `python -m survey_ml`.
- `cli.py` routes terminal commands. `run-prototype` runs the baseline pair;
  `benchmark-classifier`, `benchmark-threshold`, `evaluate-selector`, and
  `analyze-meta-associations` run the expanded Stage 4 experiment.
- `config.py` handles existing configuration loading/validation. Add explicit
  validation for new experiment settings as needed.
- `workflow.py` currently coordinates only Stages 1-3. Downstream orchestration
  is future work; preserve the existing preparation workflow when extending it.

### How to add a downstream component

1. Read [AGENTS.md](AGENTS.md) and agree on the component's mathematical definitions,
   configuration and output schema before implementation.
2. Write reusable functions in the appropriate package above. Load tasks through
   `load_task_by_id()` and start from `task.partition("train")`.
3. Store small, versioned settings in `configs/`. Keep seeds, metrics, estimator
   settings and missingness policies explicit rather than hard-coded.
4. Add synthetic unit/regression tests in `tests/`, an executable example in
   `examples/`, and methodology/usage documentation in `docs/`.
5. Connect the implementation to a thin CLI command and test that public path.
   Record input checksums, configuration, code revision and dependency versions
   with generated results.

Suggested output locations are `data/meta_features/` for descriptor tables and
`outputs/` for evaluation results, reports and model artifacts. These are generated
files and remain outside Git. `data/meta_features/.gitkeep` preserves the planned
general output directory. The prototype currently writes `fold_metafeatures.parquet`
inside its chosen output directory instead.

### Agree on the downstream data contract

A meta-feature table would typically have one row per task/training partition and
one column per descriptor. Adding a descriptor means implementing and testing a
calculation, then including its named result in that row. Keep these generated
values separate from the existing task's `metadata.json`, which describes the
input bundle and its checksums.

Agree on identifiers that join descriptors to performance results: dataset ID,
source-group ID, input artifact identity, experiment ID and partition/fold. Record
descriptor definitions/settings and undefined-value reasons. Classifier results
also need estimator settings, evaluation metrics, fold scores and failures. These
are requirements for general experiment extensions. The current prototype implements
a narrower task/fold contract with exact key matching and versioned run metadata.

For information-theoretic descriptors, define entropy bases, discretization,
missingness, equivalent-number-of-variables and noise-signal conventions explicitly.
Do not replace undefined calculations with fabricated finite values.

For benchmarking, fit imputation, encoding, scaling and feature selection inside
training folds. Respect known groups and use comparable evaluation protocols.
Do not use held-out test scores to tune classifiers or choose among them.

For meta-selection, the prototype produces one example per task and validation
fold. To test whether information-theoretic descriptors improve selection, evaluate
on held-out releases. Compare a selector using simple/statistical descriptors with
one that also uses information-theoretic descriptors, and with the best single
classifier chosen from the training releases. Keep all folds, diagnoses and
predictor versions from a release together. Group NHIS 2019 and 2020 together
because some adults were reinterviewed. Implementing this meta-level evaluation
is remaining work. See the [release grouping guidance](docs/prediction_questions.md).

## Add another classification task or source

Copy an existing task TOML in `configs/classification/`, assign a unique dataset ID,
and review target mappings, eligibility, feature lists/exclusions, split settings
and provenance. Related tasks must retain the appropriate source-group ID. Validate
the definition with `validate-task`, then build into a fresh destination using
`run-pipeline` or `run classification`. See [classification methodology](docs/classification.md).
An unrelated local CSV can use `survey.name="tabular_csv"`, one component, a reviewed
inventory, `variable_json` documentation and semantic-type rules. No survey identifier,
weight or joins are required. The legacy `release` key denotes a dataset version,
not a required survey cycle. The complete synthetic CLI example is exercised by
`tests/test_verification.py`; see [the audit guide](docs/verification_report.md).

For a new CSV, prepare these inputs before calling `run_pipeline()`:

1. Preserve the original CSV and create an inventory identifying its single
   respondent-level component. Use `tabular_csv` as the adapter name and a stable
   dataset version in `release`; downloads and supplemental joins are unsupported
   for this adapter.
2. Provide a `variable_json` dictionary with a `variables` object keyed by column
   name. Each entry needs `label`, `description`, `eligibility`, and a `responses`
   list of string `code`/`label` pairs (an empty list is allowed where appropriate).
   Supply justified semantic typing and missing-value rules rather than assuming
   numeric storage means a continuous measurement.
3. Create the source TOML with `[survey]`, `[experiment]`, `[ingestion]`, and
   `[harmonization]` settings referencing the CSV, inventory, dictionary and rules.
4. Create the task TOML with source identity, target mappings, eligibility where
   applicable, reviewed predictors, split settings, and a distinct dataset ID.
5. Run the preparation API or CLI into a fresh directory, inspect its validation
   reports and exclusion counts, then load the task through the same API used for
   NHANES and NHIS.

The `csv_workflow` fixture and
`test_unrelated_csv_entire_public_cli_pipeline` in
[tests/test_verification.py](tests/test_verification.py) provide a complete working
configuration example. They use synthetic data for demonstration, not scientific
variable definitions to copy blindly. There is no interactive configuration wizard
or inference of medical meanings from column names.

## Check your work and troubleshoot

Run routine synthetic tests after changes. The optional integration suite also
checks real data and requires the documented local artifacts:

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m pytest --run-integration
.\.venv\Scripts\python.exe -m coverage run --source=survey_ml -m pytest --run-integration
.\.venv\Scripts\python.exe -m coverage report -m
```

Routine tests cover synthetic fixtures and versioned configuration. The integration
suite also needs local raw files, verification runs, prepared source tables and all
paired six- and ten-predictor bundles at their configured paths. It performs no downloads.
Coverage from the parent test process omits code executed only in subprocess CLI runs.
Logs contain aggregate information, not respondent records. Error cases exit nonzero
(the Python CLI returns 2 for configuration/data errors).

| Problem | What to check |
|---|---|
| Python cannot import `survey_ml` | Use the `.venv` interpreter and install the project with `pip install -e ".[dev]"`. |
| Task/configuration not found | Run from the project root or supply explicit paths; task data are not included in Git. |
| Output directory already exists | Choose a fresh run directory. Preserve prior bundles for comparison. |
| Task checksum mismatch | Restore or reproduce the complete bundle; do not edit checksums to accept changed files. |
| A Stage 4 command is unavailable | Use the explicit Stage 4 commands above (`run-prototype`, `benchmark-classifier`, `benchmark-threshold`, `evaluate-selector`, and `analyze-meta-associations`); the older `run metafeatures`, `run benchmarking`, and `run meta-selection` aliases are not implemented. |

## Scientific scope and further reading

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
