import io
import json
from pathlib import Path
import zipfile

import pandas as pd
import pytest

from survey_ml.cli import main
from survey_ml.config import ConfigurationError, load_config
from survey_ml.ingestion.adapters import get_adapter
from survey_ml.ingestion.contracts import SourceDataset
from survey_ml.ingestion.errors import IngestionError
from survey_ml.ingestion.io import acquire, export_parquet, load_table, sha256
from survey_ml.ingestion.pipeline import run_ingestion
from survey_ml.ingestion.validation import left_join, validate_frame


def component(fmt="csv", filename="sample.csv"):
    return {"id": "sample", "filename": filename, "format": fmt, "structure": "respondent",
            "url": "https://ftp.cdc.gov/sample.csv", "documentation_url": "https://www.cdc.gov/sample.html"}


@pytest.fixture
def nhis_config(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "adult.csv").write_text("HHX,SRVY_YR,RECTYPE,WTFA_A,CODE\n0000001,2024,10,1.25,99\n0000002,2024,10,2.5,\n")
    (tmp_path / "inventory.json").write_text(json.dumps({"source": "nhis", "release": "2024", "files": [
        {"filename": "adult.csv", "structure": "respondent"}]}))
    path = tmp_path / "config.toml"
    path.write_text('''schema_version = 1
[survey]
name = "nhis"
release = "2024"
raw_dir = "raw"
[experiment]
name = "synthetic"
random_seed = 42
[ingestion]
dataset_id = "synthetic_nhis"
base_component = "adult"
output_dir = "derived"
report_dir = "reports"
inventory_path = "inventory.json"
[[ingestion.components]]
id = "adult"
filename = "adult.csv"
format = "csv"
structure = "respondent"
documentation_url = "https://www.cdc.gov/example"
''')
    return path


def test_valid_synthetic_xpt(tmp_path, xpt_writer):
    path = xpt_writer(tmp_path / "sample.xpt", ["SEQN", "VALUE"], [(1, 2.5), (2, None)])
    frame = load_table(path, component("xpt"))
    assert frame["SEQN"].tolist() == [1.0, 2.0]
    assert frame.loc[0, "VALUE"] == 2.5
    assert pd.isna(frame.loc[1, "VALUE"])


@pytest.mark.parametrize("zipped", [False, True])
def test_csv_preserves_codes_and_identifier(tmp_path, zipped):
    content = b"ID,CODE,VALUE\n001,NA,\n002,99,1.0\n"
    path = tmp_path / ("data.zip" if zipped else "data.csv")
    if zipped:
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("data.csv", content)
    else:
        path.write_bytes(content)
    frame = load_table(path, component("csv_zip" if zipped else "csv"))
    assert frame.ID.tolist() == ["001", "002"]
    assert frame.CODE.tolist() == ["NA", "99"]
    assert pd.isna(frame.loc[0, "VALUE"])
    assert frame.loc[1, "VALUE"] == "1.0"


@pytest.mark.parametrize("content", [b"", b"A,A\n1,2\n", b"A,B\n1\n", b"A,B\n1,2,3\n", b"A,B\n\n"])
def test_bad_csv_rejected(tmp_path, content):
    path = tmp_path / "bad.csv"
    path.write_bytes(content)
    with pytest.raises(IngestionError):
        load_table(path, component())


def test_missing_file(tmp_path):
    with pytest.raises(IngestionError, match="Missing source"):
        load_table(tmp_path / "missing.csv", component())


def test_html_is_not_xpt(tmp_path):
    path = tmp_path / "bad.xpt"
    path.write_bytes(b"<html>Error</html>")
    with pytest.raises(IngestionError, match="Invalid XPT"):
        load_table(path, component("xpt"))


@pytest.mark.parametrize("left,right,match", [
    ({"X": [1]}, {"ID": [1]}, "Missing join key"),
    ({"ID": [1, 1]}, {"ID": [1, 1]}, "Duplicate"),
    ({"ID": [1]}, {"ID": [1, 1]}, "Duplicate"),
    ({"ID": [1]}, {"ID": [None]}, "Missing identifiers"),
    ({"ID": [1]}, {"ID": ["1"]}, "types differ"),
    ({"ID": [1], "X": [2]}, {"ID": [1], "X": [3]}, "collisions"),
])
def test_unsafe_joins_rejected(left, right, match):
    with pytest.raises(IngestionError, match=match):
        left_join(pd.DataFrame(left), pd.DataFrame(right), "ID", "component")


def test_left_join_preserves_base_and_reports_unmatched():
    base = pd.DataFrame({"ID": [2, 1, 3], "X": [1, 2, 3]})
    other = pd.DataFrame({"ID": [1, 4], "Y": [5, 6]})
    result, report = left_join(base, other, "ID", "other")
    assert result.ID.tolist() == [2, 1, 3]
    assert report["unmatched_base_rows"] == 2
    assert report["component_rows_outside_base"] == 1
    assert report["matched_base_rows"] == 1
    assert report["added_columns"] == ["Y"]


def test_explicit_collision_prefix_keeps_both_values():
    result, report = left_join(pd.DataFrame({"ID": [1], "X": [2]}), pd.DataFrame({"ID": [1], "X": [3]}), "ID", "lab", "prefix")
    assert result.X.tolist() == [2]
    assert result.lab__X.tolist() == [3]
    assert report["collisions"] == ["X"]


def test_prefix_collision_is_rejected():
    with pytest.raises(IngestionError, match="Prefixing"):
        left_join(pd.DataFrame({"ID": [1], "X": [2], "lab__X": [4]}), pd.DataFrame({"ID": [1], "X": [3]}), "ID", "lab", "prefix")


def test_parquet_roundtrip_without_identifier(tmp_path):
    frame = pd.DataFrame({"A": pd.Series(["01", None], dtype="string"), "B": [1.0, 2.0]})
    assert validate_frame(frame)["identifier"] is None
    path = tmp_path / "data.parquet"
    report = export_parquet(frame, path)
    pd.testing.assert_frame_equal(frame, pd.read_parquet(path))
    assert report["sha256"] == sha256(path)


@pytest.mark.parametrize("old,new", [
    ('dataset_id = "synthetic_nhis"', 'dataset_id = "../escape"'),
    ('filename = "adult.csv"', 'filename = "../adult.csv"'),
    ('format = "csv"', 'format = "unknown"'),
    ('structure = "respondent"', 'structure = "anything"'),
    ('base_component = "adult"', 'base_component = "missing"'),
    ('documentation_url = "https://www.cdc.gov/example"', 'documentation_url = "https://cdc.gov.fake.test/data"'),
])
def test_malformed_ingestion_settings(nhis_config, old, new):
    nhis_config.write_text(nhis_config.read_text().replace(old, new))
    with pytest.raises(ConfigurationError):
        load_config(nhis_config)


def test_real_cli_local_nhis_and_repeat_execution(nhis_config, capsys):
    assert main(["run", "ingestion", "--config", str(nhis_config)]) == 0
    assert main(["run", "ingestion", "--config", str(nhis_config)]) == 0
    reports = list((nhis_config.parent / "reports").rglob("manifest.json"))
    assert len(reports) == 2
    manifest = json.loads(reports[0].read_text())
    assert manifest["validation"]["rows"] == 2
    assert manifest["validation"]["unique_identifiers"] == 2
    assert manifest["validation"]["missing"]["CODE"]["count"] == 1
    assert manifest["files"][0]["download_status"] == "local"
    assert pd.read_parquet(manifest["output"]["path"]).HHX.tolist() == ["0000001", "0000002"]


@pytest.mark.parametrize("command", ["validate-config", "inspect-config", "list-components", "inventory", "validate-source", "assemble", "export"])
def test_cli_commands(nhis_config, command, capsys):
    assert main([command, "--config", str(nhis_config)]) == 0


def test_failure_manifest_on_duplicate_identifier(nhis_config):
    path = nhis_config.parent / "raw/adult.csv"
    path.write_text(path.read_text().replace("0000002", "0000001"))
    with pytest.raises(IngestionError, match="Duplicate identifiers"):
        run_ingestion(load_config(nhis_config), nhis_config)
    report = json.loads(next((nhis_config.parent / "reports").rglob("manifest.json")).read_text())
    assert report["status"] == "failed"
    assert report["files"][0]["validation"]["duplicate_identifier_rows"] == 2
    assert not (nhis_config.parent / "derived").exists()


def test_suffixless_demographics_is_specific_to_first_cycle():
    adapter = get_adapter("nhanes")
    adapter.validate_component({"id": "DEMO"}, {"base_component": "DEMO", "release": "1999-2000"})
    with pytest.raises(IngestionError, match="demographics"):
        adapter.validate_component({"id": "DEMO"}, {"base_component": "DEMO", "release": "2001-2002"})


def test_adapter_dispatch_and_source_isolation():
    assert get_adapter("nhanes").identifier == "SEQN"
    assert get_adapter("nhis").identifier == "HHX"
    with pytest.raises(IngestionError, match="Unsupported"):
        get_adapter("other")
    with pytest.raises(IngestionError, match="Missing join key"):
        get_adapter("nhanes").assemble({"DEMO_J": pd.DataFrame({"HHX": ["0000001"]})}, {"base_component": "DEMO_J"})
    with pytest.raises(IngestionError, match="supplementary"):
        get_adapter("nhis").assemble({"adult": pd.DataFrame(), "income": pd.DataFrame()}, {"base_component": "adult"})


def test_adapter_cannot_skip_final_validation(nhis_config, monkeypatch):
    class BadAdapter:
        identifier = "HHX"

        def validate_component(self, component, settings):
            pass

        def validate_table(self, name, frame, settings):
            pass

        def assemble(self, tables, settings):
            frame = tables["adult"].copy()
            frame.loc[1, "HHX"] = frame.loc[0, "HHX"]
            return SourceDataset(frame, settings["dataset_id"], "HHX", {c: {} for c in frame})

    monkeypatch.setattr("survey_ml.ingestion.pipeline.get_adapter", lambda _: BadAdapter())
    with pytest.raises(IngestionError, match="Duplicate identifiers"):
        run_ingestion(load_config(nhis_config), nhis_config)


def test_nhanes_pipeline_and_repeated_exclusion(tmp_path, xpt_writer):
    raw = tmp_path / "raw"
    raw.mkdir()
    xpt_writer(raw / "DEMO_J.XPT", ["SEQN", "WEIGHT"], [(1, 2), (2, 3)])
    xpt_writer(raw / "LAB_J.XPT", ["SEQN", "LAB"], [(2, 5), (3, 6)])
    xpt_writer(raw / "REPEAT_J.XPT", ["SEQN", "VALUE"], [(1, 3), (1, 4)])
    config = {"schema_version": 1, "survey": {"name": "nhanes", "release": "2017-2018", "raw_dir": raw},
              "experiment": {"name": "synthetic", "random_seed": 42},
              "ingestion": {"dataset_id": "synthetic", "base_component": "DEMO_J", "output_dir": "out", "report_dir": "reports", "inventory_path": "inventory.json", "components": []}}
    for name in ("DEMO_J", "LAB_J", "REPEAT_J", "DECLARED_REPEAT_J"):
        item = component("xpt", name + ".XPT")
        item.update(id=name, structure="candidate" if name == "REPEAT_J" else "repeated" if name == "DECLARED_REPEAT_J" else "respondent")
        config["ingestion"]["components"].append(item)
    inventory = {"source": "nhanes", "release": "2017-2018", "files": [{"filename": c["filename"], "structure": "unverified"} for c in config["ingestion"]["components"]]}
    (tmp_path / "inventory.json").write_text(json.dumps(inventory))
    config_path = tmp_path / "config.toml"
    config_path.write_text("# Synthetic configuration supplied directly by the test")
    manifest, _ = run_ingestion(config, config_path)
    assert manifest["validation"]["rows"] == 2
    assert manifest["validation"]["columns"] == 3
    assert len(manifest["excluded"]) == 2
    assert manifest["operations"][0]["component_rows_outside_base"] == 1
    assert manifest["operations"][0]["unmatched_base_rows"] == 1


class Response(io.BytesIO):
    def __init__(self, content, length=None):
        super().__init__(content)
        self.headers = {"Content-Length": str(len(content) if length is None else length)}

    def geturl(self):
        return "https://ftp.cdc.gov/sample.csv"


def mock_download(monkeypatch, content, length=None):
    class Opener:
        def open(self, url, timeout):
            return Response(content, length)
    monkeypatch.setattr("survey_ml.ingestion.io.build_opener", lambda *args: Opener())


def test_download_cache_refresh_and_immutable_source(tmp_path, monkeypatch):
    mock_download(monkeypatch, b"ID,X\n001,2\n")
    original, first = acquire(tmp_path, component(), download=True)
    original_bytes = original.read_bytes()
    _, cached = acquire(tmp_path, component(), download=True)
    assert cached["download_status"] == "cached"
    assert cached["retrieved_at_utc"] == first["retrieved_at_utc"]
    mock_download(monkeypatch, b"ID,X\n001,3\n")
    refreshed, report = acquire(tmp_path, component(), download=True, refresh=True)
    assert report["download_status"] == "downloaded_new_version"
    assert refreshed != original
    assert original.read_bytes() == original_bytes
    assert refreshed.read_bytes() == b"ID,X\n001,3\n"


def test_incomplete_download_not_published(tmp_path, monkeypatch):
    mock_download(monkeypatch, b"ID,X\n001,2\n", length=1000)
    with pytest.raises(IngestionError, match="Incomplete"):
        acquire(tmp_path, component(), download=True)
    assert list(tmp_path.iterdir()) == []


def test_modified_cached_file_rejected(tmp_path, monkeypatch):
    mock_download(monkeypatch, b"ID,X\n001,2\n")
    path, _ = acquire(tmp_path, component(), download=True)
    path.write_bytes(b"ID,X\n001,3\n")
    with pytest.raises(IngestionError, match="checksum changed"):
        acquire(tmp_path, component())


@pytest.mark.parametrize("column,value", [("SRVY_YR", "2023"), ("RECTYPE", "20"), ("HHX", "1")])
def test_nhis_wrong_release_record_type_or_identifier_rejected(nhis_config, column, value):
    path = nhis_config.parent / "raw/adult.csv"
    frame = pd.read_csv(path, dtype="string")
    frame[column] = value
    frame.to_csv(path, index=False)
    assert main(["validate-source", "--config", str(nhis_config)]) == 2


def test_ambiguous_zip_rejected(tmp_path):
    path = tmp_path / "data.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("one.csv", "ID\n1\n")
        archive.writestr("two.csv", "ID\n2\n")
    with pytest.raises(IngestionError, match="exactly one CSV"):
        load_table(path, component("csv_zip"))


def test_empty_csv_table_rejected(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("ID,VALUE\n")
    with pytest.raises(IngestionError, match="nonempty"):
        load_table(path, component())


def test_output_inside_raw_rejected(nhis_config):
    nhis_config.write_text(nhis_config.read_text().replace('output_dir = "derived"', 'output_dir = "raw/derived"'))
    with pytest.raises(ConfigurationError, match="outside the raw"):
        load_config(nhis_config)


def test_wrong_inventory_release_rejected(nhis_config):
    path = nhis_config.parent / "inventory.json"
    path.write_text(path.read_text().replace("2024", "2023"))
    with pytest.raises(IngestionError, match="source/release"):
        run_ingestion(load_config(nhis_config), nhis_config)


def test_inventory_save_preserves_evidence(tmp_path):
    from survey_ml.ingestion.inventory import save_inventory
    path = tmp_path / "inventory.json"
    record = {"source": "nhanes", "release": "2017-2018", "retrieved_at_utc": "test", "files": [
        {"component_id": "REPEAT_J", "category": "synthetic", "structure": "repeated", "published_size": None,
         "documentation_url": "https://www.cdc.gov/example", "structure_evidence": "synthetic inspection"}]}
    save_inventory(record, path)
    assert json.loads(path.read_text()) == record
    assert len(json.loads(path.with_name("inventory_excluded.json").read_text())) == 1
