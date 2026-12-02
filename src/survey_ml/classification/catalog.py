"""Release matrix shared by collection loading and question batch construction."""

import csv
from pathlib import Path
import re

from survey_ml.classification.model import TaskError

QUESTIONS = ("diabetes", "hypertension", "asthma")
PREDICTOR_SETS = ("core6", "extended10")
MATRIX = Path("docs/inventories/prediction_question_matrix.tsv")


def read_matrix(matrix):
    with Path(matrix).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def select_releases(rows, question, predictor_set):
    releases = {}
    for row in rows:
        if row["question"] != question:
            continue
        group = f"{row['survey']}_{row['release'].replace('-', '_')}"
        if not re.fullmatch(r"[a-z0-9_]+", group) or group in releases:
            raise TaskError(f"Invalid or duplicate release in question matrix: {group}")
        if predictor_set == "extended10":
            row = {**row, "status": row.get("extended10_status", "candidate")}
        if row["status"] not in ("candidate", f"{predictor_set}_prepared"):
            raise TaskError(f"Unknown matrix status for {group}: {row['status']}")
        releases[group] = row
    return releases
