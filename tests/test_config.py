from pathlib import Path

import pytest

from survey_ml.config import ConfigurationError, load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["nhanes_2017_2018", "nhis_2024"])
def test_example_config_paths_do_not_depend_on_cwd(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = load_config(ROOT / "configs" / f"{name}.toml")
    assert config["survey"]["raw_dir"] == ROOT / "data" / "raw" / name
    assert config["experiment"]["random_seed"] == 42


@pytest.mark.parametrize("contents", [
    "invalid [", "schema_version = 1", "schema_version = true",
    'schema_version = 1\n[survey]\nname = ""',
])
def test_invalid_config(contents, tmp_path):
    path = tmp_path / "invalid.toml"
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(ConfigurationError):
        load_config(path)


@pytest.mark.parametrize("seed", ["true", "-1", "4294967296", '"42"'])
def test_invalid_seed(seed, tmp_path):
    contents = (ROOT / "configs" / "nhis_2024.toml").read_text()
    path = tmp_path / "seed.toml"
    path.write_text(contents.replace("random_seed = 42", f"random_seed = {seed}"))
    with pytest.raises(ConfigurationError, match="random_seed"):
        load_config(path)


def test_missing_file(tmp_path):
    with pytest.raises(ConfigurationError, match="Cannot read configuration"):
        load_config(tmp_path / "missing.toml")
