# Survey ML research project

Python 3.11+ scaffold for investigating dataset meta-features and classifier
selection using NHANES 2017–2018 and NHIS 2024. These are independent surveys.
Only packaging, TOML configuration validation, logging, and the CLI are implemented.
No survey processing, medical targets, models, or scientific results exist yet.

The current working directory is the project root (there is no extra nested
survey_ml_project folder). It uses a conventional src layout:

```text
data/                    # ignored data; tracked directory markers only
  raw/nhanes_2017_2018/
  raw/nhis_2024/
  harmonized/
  classification/
  meta_features/
configs/                 # survey + experiment TOML files
src/survey_ml/
  ingestion/
  harmonization/
  classification/
  metafeatures/
  benchmarking/
  meta_selection/
tests/
docs/
outputs/                 # ignored generated artifacts
```

## Local installation

From the project root, in Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\survey-ml.exe --help
.\.venv\Scripts\survey-ml.exe validate-config --config configs/nhanes_2017_2018.toml
.\.venv\Scripts\python.exe -m survey_ml validate-config --config configs/nhis_2024.toml
```

On macOS/Linux, use `.venv/bin/python` and `.venv/bin/survey-ml` instead.
Activation is optional. Pandas, NumPy, SciPy, scikit-learn, and PyArrow are declared
for future pipeline work; pytest is installed by the dev extra. Installation needs
package-index access or a populated local cache. Dependency bounds are compatibility
ranges, not a reproducible lock. Before a scientific run, record the environment:

```powershell
.\.venv\Scripts\python.exe -m pip freeze > outputs/environment.txt
```

In PyCharm, open this directory, select `.venv/Scripts/python.exe` as the interpreter,
and install the editable package as above. Create a Python run configuration with
module `survey_ml`, parameters `validate-config --config configs/nhis_2024.toml`, and
the project root as working directory. Select pytest as the test runner.

## CLI contract

`survey-ml --version` prints the package version. `validate-config` checks required
TOML settings and returns 0 on success; invalid configs return 2 with an actionable
error. Use `--log-level DEBUG` before the subcommand to change logging verbosity.

```powershell
.\.venv\Scripts\survey-ml.exe run ingestion --config configs/nhanes_2017_2018.toml
```

The reserved `run` command accepts ingestion, harmonization, classification,
metafeatures, benchmarking, and meta-selection. **Every stage currently returns 2
with an explicit “not implemented” message.** It does not read or write datasets.
This preserves a stage interface without pretending the pipeline is complete.

See [research scope](docs/research_scope.md) for configuration semantics and future
methodology decisions. See [AGENTS.md](AGENTS.md) for persistent development rules.
Keep source data immutable and never join respondents across the two surveys.
Raw and generated data under data/, outputs/, virtual environments, caches, and
build artifacts are excluded from Git. Store generated files in those directories.
The existing Git repository is reused; setup creates no commits.
