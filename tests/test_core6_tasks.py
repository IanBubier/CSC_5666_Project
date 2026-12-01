"""Check the registered four-release milestone against its reviewed task matrix."""
import csv
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
from survey_ml.classification import ClassificationTask, TaskError, core6_partition, load_task_by_id
from survey_ml.classification.settings import load_definition


ROOT = Path(__file__).resolve().parents[1]
RELEASES = {"2015-2016", "2017-2018", "2023", "2024"}


def test_comparison_rejects_unreviewed_code_or_reversed_labels():
    columns = ["AGEP_A", "SEX_A", "SMKEV_A", "CHDEV_A", "MIEV_A", "STREV_A"]
    X = pd.DataFrame([[40, "2", "9", "2", "1", "2"]], columns=columns)
    labels = {c: {"value_labels": {"1": "Yes", "2": "No"}} for c in columns[2:]}
    labels["SEX_A"] = {"value_labels": {"1": "Male", "2": "Female"}}
    task = Mock(spec=ClassificationTask)
    task.dataset_id = "synthetic_core6"
    task.metadata = {"definition": {"source": {"name": "nhis", "release": "2023"}},
                     "feature_dictionary": labels}
    task.partition.return_value = (X, pd.Series([0]))
    with pytest.raises(TaskError, match="SMKEV_A"):
        core6_partition(task)
    X.loc[0, "SMKEV_A"] = "1"
    labels["SMKEV_A"]["value_labels"] = {"1": "No", "2": "Yes"}
    with pytest.raises(TaskError, match="SMKEV_A"):
        core6_partition(task)


def test_core6_definitions_match_question_matrix():
    matrix = ROOT / "docs/inventories/prediction_question_matrix.tsv"
    with matrix.open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream, delimiter="\t") if row["release"] in RELEASES]
    assert len(rows) == 12
    for row in rows:
        group = f"{row['survey']}_{row['release'].replace('-', '_')}"
        name = f"{group}_{row['question']}_core6"
        definition, _ = load_definition(ROOT / "configs/classification" / f"{name}.toml")
        features = row["shared_predictors"].split()
        assert definition["task"]["dataset_id"] == name
        assert definition["source"]["source_group_id"] == group
        assert definition["target"]["variable"] == row["target"]
        assert definition["target"]["mapping"] == {"1": 1, "2": 0}
        assert definition["features"]["include"] == features
        assert any(rule["column"] == features[0] and rule["operator"] == "ge" and rule["value"] == 20
                   for rule in definition["eligibility"])


@pytest.mark.integration
@pytest.mark.parametrize("group", ["nhanes_2015_2016", "nhanes_2017_2018", "nhis_2023", "nhis_2024"])
@pytest.mark.parametrize("question", ["asthma", "hypertension", "diabetes"])
def test_core6_comparison_against_original_responses(group, question):
    nhanes = group.startswith("nhanes")
    task_id = f"{group}_{question}_core6"
    directory = ROOT / "configs/classification"
    definition, paths = load_definition(directory / f"{task_id}.toml")
    task = load_task_by_id(task_id, config_dir=directory)
    features = definition["features"]["include"]
    target = definition["target"]["variable"]
    original = pd.read_parquet(paths["original_path"], columns=[*features, target])
    numeric = original.apply(pd.to_numeric, errors="raise")
    age = numeric[features[0]]
    eligible = age.between(20, 80 if nhanes else 85) & numeric[target].isin([1, 2])
    assert set(task.observations.source_position) == set(original.index[eligible])
    assert len(task.audit) == len(original)
    expected_reason = numeric[target].map({
        1: "included", 2: "included", 7: "target_missing:refused",
        8: "target_missing:not_ascertained", 9: "target_missing:unknown",
    })
    if nhanes and question == "diabetes":
        expected_reason.loc[numeric[target] == 3] = "target:borderline"
    expected_reason.loc[~age.between(20, 80 if nhanes else 85).fillna(False)] = "age_below_20_or_missing"
    audited = task.audit.set_index("source_position").exclusion_reason.sort_index()
    assert expected_reason.notna().all()
    assert audited.equals(expected_reason)
    for partition in ("train", "test"):
        X, y, types = core6_partition(task, partition)
        positions = task.observations.loc[X.index, "source_position"]
        rows = numeric.loc[positions].set_axis(X.index)
        assert X.index.equals(y.index)
        assert y.eq(rows[target].eq(1)).all()
        assert list(types.values()) == ["ordinal", "binary", "binary", "binary", "binary", "binary"]
        expected_age = rows[features[0]].map(lambda v: "20–39" if v < 40 else "40–59" if v < 60
                                             else "60–79" if v < 80 else "80+")
        assert X["age_band"].astype("string").equals(expected_age.astype("string"))
        for column, concept in zip(features[1:], X.columns[1:]):
            mapping = {1: "Male", 2: "Female"} if concept == "recorded_sex" else {1: "Yes", 2: "No"}
            assert rows[column].dropna().isin([1, 2, 7, 9] if nhanes else [1, 2, 7, 8, 9]).all()
            expected = rows[column].map(mapping).astype("string")
            assert X[concept].astype("string").equals(expected)
