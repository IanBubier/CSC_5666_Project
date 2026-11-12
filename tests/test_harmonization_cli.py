import json
from pathlib import Path

import pandas as pd
import pytest

from survey_ml.cli import main
from survey_ml.ingestion.io import sha256


@pytest.fixture
def stage2_config(tmp_path):
    directory = tmp_path / "input"
    directory.mkdir()
    path = directory / "original.parquet"
    frame = pd.DataFrame({"ID": pd.Series(["001", "002", "003"], dtype="string"), "TEST": [1.0, 2.0, 9.0]})
    frame.to_parquet(path, index=False)
    manifest = {"status": "success", "source": "synthetic", "release": "1", "dataset_id": "synthetic",
                "validation": {"identifier": "ID"}, "output": {"sha256": sha256(path)},
                "column_sources": {c: {"component": "base", "original_name": c} for c in frame},
                "files": [{"component": "base", "filename": "original.csv"}]}
    (tmp_path / "stage1.json").write_text(json.dumps(manifest))
    from test_harmonization import HTML
    (tmp_path / "codebook.html").write_text(HTML)
    (tmp_path / "rules.toml").write_text('''schema_version = 1
source = "synthetic"
release = "1"
[variables.ID]
semantic_type = "identifier"
justification = "Synthetic documented identifier"
''')
    path = tmp_path / "config.toml"
    path.write_text('''schema_version = 1
[survey]
name = "synthetic"
release = "1"
raw_dir = "raw"
[experiment]
name = "synthetic"
random_seed = 42
[harmonization]
input_path = "input/original.parquet"
source_manifest = "stage1.json"
output_dir = "standardized"
report_dir = "reports"
dictionary_path = "metadata/dictionary.json"
rules_path = "rules.toml"
[[harmonization.documents]]
component = "base"
path = "codebook.html"
format = "nhanes_html"
url = "https://www.cdc.gov/example"
''')
    return path


def test_stage2_cli_pipeline_preserves_original(stage2_config):
    original = stage2_config.parent / "input/original.parquet"
    fingerprint = sha256(original)
    assert main(["run", "harmonization", "--config", str(stage2_config)]) == 0
    assert sha256(original) == fingerprint
    output = pd.read_parquet(stage2_config.parent / "standardized/synthetic.parquet")
    assert output.ID.tolist() == ["001", "002", "003"]
    assert output.TEST.isna().tolist() == [False, False, True]
    reasons = pd.read_parquet(stage2_config.parent / "standardized/synthetic.missingness.parquet")
    assert reasons.TEST.iloc[2] == "unknown"
    report = json.loads(next((stage2_config.parent / "reports").rglob("manifest.json")).read_text())
    assert report["input_unchanged"]


@pytest.mark.parametrize("command", ["variable-dictionary", "validate-types", "missingness-report", "export-standardized"])
def test_stage2_commands(stage2_config, command):
    assert main([command, "--config", str(stage2_config)]) == 0
    if command in {"validate-types", "missingness-report"}:
        assert not (stage2_config.parent / "standardized").exists()


def test_inspect_variable_and_compare_cli(stage2_config, capsys):
    assert main(["variable-dictionary", "--config", str(stage2_config)]) == 0
    assert main(["inspect-variable", "--config", str(stage2_config), "--variable", "TEST"]) == 0
    assert '"semantic_type": "binary"' in capsys.readouterr().out
    path = stage2_config.parent / "metadata/dictionary.json"
    assert main(["compare-schemas", "--left", str(path), "--right", str(path)]) == 0


def test_modified_input_rejected(stage2_config):
    path = stage2_config.parent / "input/original.parquet"
    frame = pd.read_parquet(path)
    frame.loc[0, "TEST"] = 2.0
    frame.to_parquet(path, index=False)
    assert main(["run", "harmonization", "--config", str(stage2_config)]) == 2
    assert not (stage2_config.parent / "standardized").exists()


def test_source_overwrite_path_rejected(stage2_config):
    stage2_config.write_text(stage2_config.read_text().replace('output_dir = "standardized"', 'output_dir = "input"'))
    assert main(["validate-config", "--config", str(stage2_config)]) == 2
