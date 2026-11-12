from pathlib import Path
import subprocess
import sys

import pytest

from survey_ml.cli import STAGES, main

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "nhis_2024.toml"


def test_validate_config(capsys):
    assert main(["validate-config", "--config", str(CONFIG)]) == 0
    assert "Configuration valid" in capsys.readouterr().out


def test_missing_config_has_actionable_error(tmp_path, caplog):
    assert main(["validate-config", "--config", str(tmp_path / "missing.toml")]) == 2
    assert "Cannot read configuration" in caplog.text


@pytest.mark.parametrize("stage", [s for s in STAGES if s not in {"ingestion", "harmonization", "classification"}])
def test_stages_fail_explicitly_without_creating_files(stage, tmp_path, monkeypatch, caplog):
    monkeypatch.chdir(tmp_path)
    assert main(["run", stage, "--config", str(CONFIG)]) == 2
    assert "not implemented" in caplog.text
    assert list(tmp_path.iterdir()) == []


def test_installed_module_from_outside_project(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "survey_ml", "--help"],
        cwd=tmp_path, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0
    assert "validate-config" in result.stdout
