"""Validate paired release tasks and the original coding of the added predictors."""
import csv
import json
from pathlib import Path

import pandas as pd
import pytest

from survey_ml.classification.settings import load_definition
from survey_ml.classification.storage import load_task


ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "configs/classification"
with (ROOT / "docs/inventories/prediction_question_matrix.tsv").open(encoding="utf-8") as stream:
    ROWS = list(csv.DictReader(stream, delimiter="\t"))


def task_prefix(row):
    return f"{row['survey']}_{row['release'].replace('-', '_')}_{row['question']}"


def test_extended_release_definitions():
    inventory = json.loads((ROOT / "docs/inventories/extended10_verified.json").read_text())
    assert {item["dataset_id"] for item in inventory} == {task_prefix(r) + "_extended10" for r in ROWS}
    for row in ROWS:
        assert row["extended10_status"] == "extended10_prepared"
        prefix = task_prefix(row)
        core, _ = load_definition(DIRECTORY / f"{prefix}_core6.toml")
        extended, _ = load_definition(DIRECTORY / f"{prefix}_extended10.toml")
        shared = row["shared_predictors"].split()
        assert extended["features"]["include"] == (
            shared + row["survey_specific_predictors"].split() + row["other_diagnosis_predictors"].split())
        assert len(extended["features"]["include"]) == 10
        assert extended["split"] == {**core["split"], "profile_columns": shared}
        assert extended["target"] == core["target"] and extended["eligibility"] == core["eligibility"]
        assert extended["source"]["source_group_id"] == core["source"]["source_group_id"]


@pytest.mark.integration
@pytest.mark.parametrize("row", ROWS, ids=task_prefix)
def test_extended_bundle_matches_source_and_baseline(row):
    prefix = task_prefix(row)
    tasks = []
    for suffix in ("core6", "extended10"):
        task_id = f"{prefix}_{suffix}"
        _, paths = load_definition(DIRECTORY / f"{task_id}.toml")
        tasks.append(load_task(paths["output_dir"] / task_id))
    baseline, extended = tasks
    assert baseline.provenance["input_hashes"]["original_path"] == extended.provenance["input_hashes"]["original_path"]
    for field in ("observations", "y", "groups", "splits", "audit"):
        assert getattr(baseline, field).equals(getattr(extended, field))
    assert extended.X[baseline.X.columns].equals(baseline.X)
    assert extended.missingness[baseline.X.columns].equals(baseline.missingness)
    additions = row["survey_specific_predictors"].split() + row["other_diagnosis_predictors"].split()
    original = pd.read_parquet(paths["original_path"], columns=additions)
    retained = original.iloc[extended.observations.source_position].set_axis(extended.X.index)
    for column in additions:
        raw = pd.to_numeric(retained[column], errors="raise")
        actual = pd.to_numeric(extended.X[column], errors="raise").astype("Float64")
        missing = {} if column in {"REGION", "INDFMPIR"} else {7: "refused", 9: "unknown"}
        if row["survey"] == "nhis" and missing:
            missing[8] = "not_ascertained"
        expected = raw.mask(raw.isin(missing)).astype("Float64")
        pd.testing.assert_series_equal(actual, expected)
        reasons = pd.Series("observed", index=raw.index, dtype="string")
        reasons.loc[raw.isna()] = "unresolved"
        for code, reason in missing.items():
            reasons.loc[raw.eq(code).fillna(False)] = reason
        assert reasons.equals(extended.missingness[column].astype("string"))
        if column == "INDFMPIR":
            assert actual.dropna().between(0, 5).all() and extended.feature_types[column] == "continuous"
        elif column in {"PHSTAT_A", "DMDEDUC2"}:
            assert extended.feature_types[column] == "ordinal"
            assert extended.X[column].cat.ordered and list(extended.X[column].cat.categories) == list("12345")
        else:
            domain = {1, 2, 3, 4} if column == "REGION" else ({1, 2, 3} if column == "DIQ010" else {1, 2})
            assert actual.dropna().isin(domain).all()
