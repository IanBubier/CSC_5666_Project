"""Check the registered four-release milestone against its reviewed task matrix."""
import csv
from pathlib import Path


from survey_ml.classification.settings import load_definition


ROOT = Path(__file__).resolve().parents[1]
RELEASES = {"2015-2016", "2017-2018", "2023", "2024"}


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
