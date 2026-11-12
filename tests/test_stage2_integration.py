"""Real-data Stage 2 audit checks; opt in after executing the Stage 2 CLI."""

import json
from pathlib import Path

import pandas as pd
import pytest

from survey_ml.ingestion.io import sha256
from survey_ml.harmonization.metadata import PROTECTED, code_key

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.integration
@pytest.mark.parametrize("stem,key", [("nhanes_2017_2018", "SEQN"), ("nhis_2024", "HHX")])
def test_actual_standardized_output_is_auditable(stem, key):
    candidates = []
    for path in (ROOT / "outputs/harmonization" / stem).glob("*/manifest.json"):
        record = json.loads(path.read_text())
        if record["status"] == "success" and "standardized" in record:
            candidates.append(record)
    assert candidates, "Run Stage 2 before integration testing"
    manifest = max(candidates, key=lambda m: m["finished_at_utc"])
    assert sha256(manifest["input_path"]) == manifest["input_sha256"]
    assert sha256(manifest["standardized"]["path"]) == manifest["standardized"]["sha256"]
    assert sha256(manifest["dictionary"]["path"]) == manifest["dictionary"]["sha256"]
    assert sha256(manifest["missingness_reasons"]["path"]) == manifest["missingness_reasons"]["sha256"]
    original = pd.read_parquet(manifest["input_path"])
    output = pd.read_parquet(manifest["standardized"]["path"])
    reasons = pd.read_parquet(manifest["missingness_reasons"]["path"])
    dictionary = json.loads(Path(manifest["dictionary"]["path"]).read_text())
    report = json.loads(Path(manifest["quality_report"]["path"]).read_text())
    assert len(output) == len(original)
    assert list(output) == list(original) == list(reasons)
    assert output[key].equals(original[key]) and output[key].is_unique
    assert len(dictionary["variables"]) == len(original.columns)
    for column in original:
        meta = dictionary["variables"][column]
        if meta["semantic_type"] in PROTECTED:
            pd.testing.assert_series_equal(output[column], original[column])
        added = output[column].isna() & original[column].notna()
        allowed = original[column].map(lambda value: code_key(value) if pd.notna(value) else None).isin(meta["missing_codes"])
        assert not (added & ~allowed).any(), column
        assert int(added.sum()) == sum(op.get("count", 0) for op in report["variables"][column]["operations"] if op["operation"] == "documented_missing_code")
        assert not (original[column].isna() & output[column].notna()).any(), column
        if not report["variables"][column]["operations"]:
            pd.testing.assert_series_equal(output[column], original[column])
    # Sanity checks of the source-specific extraction, independent of observed frequencies.
    example = "DIQ010" if stem.startswith("nhanes") else "DIBEV_A"
    assert dictionary["variables"][example]["missing_codes"]["9"] == "unknown"
    assert dictionary["variables"][example]["value_labels"]["1"].lower() == "yes"
