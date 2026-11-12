"""Opt-in checks using local official inputs, separate from synthetic tests."""

import json
from pathlib import Path

import pandas as pd
import pytest

from survey_ml.config import load_config
from survey_ml.ingestion.io import load_table, sha256
from survey_ml.ingestion.settings import ingestion_settings
from survey_ml.ingestion.validation import validate_frame

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.integration
@pytest.mark.parametrize("stem,key", [("nhanes_2017_2018", "SEQN"), ("nhis_2024", "HHX")])
def test_real_cdc_inputs_match_export(stem, key):
    path = ROOT / "configs" / (stem + ".toml")
    config = load_config(path)
    settings = ingestion_settings(config, path)
    output_path = settings["output_dir"] / (stem + ".parquet")
    assert output_path.exists(), "Run the Stage 1 pipeline first"
    output = pd.read_parquet(output_path)
    validate_frame(output, key)
    records = []
    for path in (settings["report_dir"] / stem).glob("*/manifest.json"):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest["status"] == "success" and "output" in manifest:
            records.append((manifest["finished_at_utc"], manifest))
    assert records, "No successful export manifest found"
    manifest = max(records, key=lambda record: record[0])[1]
    assert sha256(output_path) == manifest["output"]["sha256"]
    assert manifest["validation"]["rows"] == len(output)
    for entry in manifest["files"]:
        component = next(c for c in settings["components"] if c["id"] == entry["component"])
        raw = Path(entry["path"])
        assert sha256(raw) == entry["sha256"]
        frame = load_table(raw, component)
        validate_frame(frame, key)
        if component["id"] == settings["base_component"]:
            pd.testing.assert_frame_equal(frame.reset_index(drop=True), output[frame.columns], check_exact=True)
            assert len(frame) == len(output)
        else:
            # Independently confirm every joined variable, including unmatched nulls.
            aligned = frame.set_index(key).reindex(output[key]).reset_index()
            pd.testing.assert_frame_equal(aligned, output[frame.columns], check_exact=True)
    assert all(op["result_rows"] == len(output) for op in manifest["operations"])
