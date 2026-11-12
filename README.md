# Survey ML research project

Python 3.11+ project investigating dataset meta-features and classifier selection.
Stage 1 implements ingestion, within-source assembly, validation, and Parquet
storage for NHANES 2017â€“2018 and NHIS 2024. The surveys remain independent.
Stages 2 and 3 now provide conservative standardization and two audited
diabetes-history classification tasks. No new imputation, meta-feature extraction,
or models are implemented. See [Stage 3 methodology](docs/classification.md) and
[completion report](docs/stage3_completion.md).

## Installation

From the project root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
```

On macOS/Linux use .venv/bin/python and .venv/bin/survey-ml. Activation is optional.
Pandas, NumPy, SciPy, scikit-learn, and PyArrow are runtime dependencies; pytest is
in the dev extra. Dependency bounds are not a lock. The validated Windows Python
3.12.3 environment is recorded in [environment-stage1.txt](docs/environment-stage1.txt).
Other Python/OS combinations have not been executed.

In PyCharm, open this directory, select .venv/Scripts/python.exe, and select pytest
as test runner. A Python run configuration can use module survey_ml, parameters
`run ingestion --config configs/nhis_2024.toml`, and the project root as working
directory. The editable install avoids needing PYTHONPATH changes.

## Run Stage 1

```powershell
.\.venv\Scripts\survey-ml.exe inspect-config --config configs/nhanes_2017_2018.toml
.\.venv\Scripts\survey-ml.exe list-components --config configs/nhanes_2017_2018.toml
.\.venv\Scripts\survey-ml.exe inventory --config configs/nhanes_2017_2018.toml
.\.venv\Scripts\survey-ml.exe run ingestion --config configs/nhanes_2017_2018.toml --download
.\.venv\Scripts\survey-ml.exe run ingestion --config configs/nhis_2024.toml --download
.\.venv\Scripts\python.exe -m pytest --run-integration
```

The full command validates source files, assembles records, checks the final table,
exports Parquet, and writes a manifest. --download retrieves missing files and
linked dictionaries from official HTTPS CDC URLs. Existing files are reused and
validated. Without --download, only local files are used. Place original files
under raw_dir using the configured filenames.

Select components with repeated --component flags, e.g.
`--component BMX_J --component GHB_J`. Demographics is always included as the base.
The default NHANES selection is DEMO_J, MCQ_J, DIQ_J, BMX_J, BPX_J, GHB_J, GLU_J,
and TCHOL_J. NHIS uses the official Sample Adult ZIP, preserved without extraction.

All commands below accept --config:

| Command | Behavior |
|---|---|
| validate-config | Validate TOML; no data/network access |
| inspect-config | Show settings and resolved paths |
| list-components | Show configured source files |
| inventory | Print saved catalogue; --refresh retrieves current CDC listings |
| download | Retrieve missing selected files and validate each; no joins |
| validate-source | Validate local source files; no joins |
| assemble | Validate and join in memory; reports only |
| export | Assemble, validate, and export; equivalent to run ingestion |

Data commands accept --component, --download, and --refresh. Refresh requires
downloads (implicit for download). Changed source bytes are archived under
raw_dir/versions/SHA256/filename and used in that invocation; originals are never
overwritten. Ordinary later runs still use the original configured file. To adopt
an archived version, use a reviewed config/raw_dir containing the intended inputs.

Exit code 0 indicates success; 2 indicates a configuration/data error. Stages after classification
remain unimplemented and return 2. --log-level DEBUG goes before the subcommand.
Logs contain aggregate counts, not respondent records.

## Outputs

```text
data/raw/nhanes_2017_2018/       # XPTs, provenance sidecars, dictionaries
data/raw/nhis_2024/             # Sample Adult ZIP and dictionary
data/harmonized/nhanes_2017_2018.parquet
data/harmonized/nhis_2024.parquet
outputs/ingestion/<dataset_id>/<run_id>/
    manifest.json
    inventory.json
    excluded.json
```

These are **unharmonized source tables**; harmonized is the existing storage directory
name. Each run has a distinct manifest. Parquet is atomically replaced only after a
full write/read equality check. Repeated runs reuse raw files but deliberately repeat
validation and assembly. Avoid simultaneous exports to one dataset_id/output path.

Manifests record source/release, sizes, SHA-256, source/documentation URLs, retrieval
times where known, download status, config, seed, Python/library versions, Git revision
and dirty state, missingness per variable, join coverage, column provenance, warnings,
exclusions, and failures. Local files have unknown acquisition times. Dictionaries
are cached when downloading; unavailable snapshots are reported explicitly.

Inspect counts and schema without printing respondent data:

```powershell
.\.venv\Scripts\python.exe -c "import pandas as pd; d = pd.read_parquet('data/harmonized/nhanes_2017_2018.parquet'); print(d.shape); print(d.dtypes)"
```

See [methodology](docs/ingestion.md), [completion report](docs/stage1_completion.md),
[NHANES inventory](docs/inventories/nhanes_2017_2018.md), and
[NHIS inventory](docs/inventories/nhis_2024.md). Machine-readable JSON and separate
exclusion inventories accompany the catalogue reports.

## Development

The project lives directly in this directory with the established src/survey_ml
layout. Ingestion is separated into settings, I/O, validation, adapters, contracts,
inventory, and orchestration. Harmonization and classification are separate packages;
later-stage package directories remain reserved. Paths
resolve relative to TOML config files. Data, generated outputs, environments, and
caches are ignored by Git; small inventories, docs, configs, code, and tests are tracked.

Follow [AGENTS.md](AGENTS.md). Routine tests use synthetic fixtures and no network.
Seven real-data tests are skipped by default; --run-integration checks local CDC files,
exports, manifests, checksums and classification bundles. Activated-stage placeholder
assertions were replaced with working positive/negative CLI checks; later stages remain tested.

## Stage 2: variable documentation and standardized tables

See [Stage 2 methodology](docs/harmonization.md) and the
[completion report](docs/stage2_completion.md) for definitions, quality checks, and
unresolved variables. HTML and PDF parsers require the updated editable install.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\survey-ml.exe run harmonization --config configs/nhanes_2017_2018.toml
.\.venv\Scripts\survey-ml.exe run harmonization --config configs/nhis_2024.toml
.\.venv\Scripts\python.exe -m pytest --run-integration
```

Stage 1 files remain in data/harmonized. Stage 2 writes separate tables and missingness
reason matrices under data/standardized, complete dictionaries under data/metadata,
and audit reports under outputs/harmonization. No respondents or columns are removed.
Protected identifiers, release metadata, survey weights, and design fields remain
unchanged. Unknown types/codes are retained and reported.

**Unresolved source limitation:** the current Pandas XPT reader reproduces a tiny-value artifact
when decoding a synthetic zero. Similar NHANES values are preserved and flagged;
this needs a separately validated ingestion correction before relevant analyses.
Stage 3 avoids affected predictors and verifies retained adult ages without changing
the inputs. Do not treat 100% dictionary-entry coverage as complete scientific interpretation.

## Stage 3: reusable classification tasks

The local validated bundles are `data/classification/nhanes_2017_2018_diabetes/`
(5,393 rows, 47 predictors) and `data/classification/nhis_2024_diabetes/`
(32,600 rows, 42 predictors). Both use reported diagnosis history and preserve
missing predictors. Survey metadata, original target audits, groups and train/test
membership are stored separately. Tasks remain independent of any classifier.

```powershell
.\.venv\Scripts\survey-ml.exe list-tasks
.\.venv\Scripts\survey-ml.exe validate-task --config configs/classification/nhanes_2017_2018_diabetes.toml
.\.venv\Scripts\survey-ml.exe task-summary --task-dir data/classification/nhanes_2017_2018_diabetes
.\.venv\Scripts\survey-ml.exe validate-task-data --task-dir data/classification/nhis_2024_diabetes
.\.venv\Scripts\python.exe examples/inspect_classification.py
.\.venv\Scripts\python.exe -m pytest --run-integration
```

On a fresh output location, construct one task using `build-task --config <task.toml>`
or `run classification --config <task.toml>`, or all using
`build-tasks --config-dir configs/classification`. Builds refuse existing bundle
destinations; use a new output root for reproduction. `construct(path, export=False)`
checks reproducibility in memory. Source manifest paths in configs pin the validated
local Stage 2 runs; after reproducing earlier stages elsewhere, explicitly update
those paths to the reviewed new manifest/dictionary snapshots.

```python
from survey_ml.classification import load_task
task = load_task("data/classification/nhanes_2017_2018_diabetes")
X_train, y_train = task.partition("train")
feature_types, metadata = task.feature_types, task.metadata
split_assignments = task.splits
```

Use training observations only for future classifier-selection meta-features.
See [the handoff](docs/classification.md) for target definitions, leakage exclusions,
group-aware splitting, survey limitations, adding tasks and external-data contracts.
