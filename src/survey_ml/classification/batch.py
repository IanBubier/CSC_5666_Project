"""Build reviewed Stage 3 tasks by prediction question using prepared survey tables."""

import logging
from pathlib import Path

from survey_ml.classification.catalog import MATRIX, PREDICTOR_SETS, QUESTIONS, read_matrix, select_releases
from survey_ml.classification.build import summarize
from survey_ml.classification.model import TaskError
from survey_ml.classification.pipeline import construct
from survey_ml.classification.storage import load_task_by_id, save_task
from survey_ml.ingestion.io import sha256, write_json

LOGGER = logging.getLogger(__name__)


def build_question(question, output_dir, *, predictor_set="core6", config_dir=Path("configs/classification"), matrix=MATRIX):
    if question not in QUESTIONS:
        raise TaskError(f"Unknown prediction question: {question}")
    if predictor_set not in PREDICTOR_SETS:
        raise TaskError(f"Unknown predictor set: {predictor_set}")
    releases = select_releases(read_matrix(matrix), question, predictor_set)
    if not releases:
        raise TaskError(f"No releases listed for {question}")
    if not any(row["status"] == f"{predictor_set}_prepared" for row in releases.values()):
        raise TaskError(f"No reviewed {predictor_set} definitions listed for {question}")
    root = Path(output_dir)
    report = {"schema_version": 1, "question": question, "predictor_set": predictor_set, "matrix_sha256": sha256(matrix),
              "status": "running", "releases": []}
    root.mkdir(parents=True, exist_ok=False)
    inventory = root / "inventory.json"
    write_json(inventory, report)
    failed = False
    for group, row in releases.items():
        dataset_id = f"{group}_{question}_{predictor_set}"
        entry = {"dataset_id": dataset_id, "source": row["survey"], "release": row["release"]}
        report["releases"].append(entry)
        if row["status"] == "candidate":
            entry.update(status="skipped", reason=f"Candidate release; {predictor_set} preparation is pending.")
        else:
            try:
                path = Path(config_dir) / f"{dataset_id}.toml"
                task = construct(path, export=False)
                definition = task.metadata["definition"]
                predictors = row["shared_predictors"].split()
                if predictor_set == "extended10":
                    if definition["split"].get("profile_columns") != row["shared_predictors"].split():
                        raise TaskError(f"Extended task must group on the shared predictors: {dataset_id}")
                    predictors += row["survey_specific_predictors"].split() + row["other_diagnosis_predictors"].split()
                if (task.dataset_id != dataset_id or task.metadata["source_group_id"] != group
                        or definition["source"]["release"] != row["release"]
                        or definition["source"]["name"] != row["survey"]
                        or definition["target"]["variable"] != row["target"]
                        or list(task.X) != predictors):
                    raise TaskError(f"Task definition disagrees with the matrix: {dataset_id}")
                parent = root / "classification"
                save_task(task, parent / dataset_id)
                saved = load_task_by_id(dataset_id, root=parent)
                entry.update(summarize(saved), status="built", source_rows=len(saved.audit),
                             exclusion_counts=saved.metadata["exclusion_counts"],
                             bundle=f"classification/{dataset_id}",
                             config_sha256=saved.provenance["config_sha256"])
            except (ValueError, OSError, KeyError) as exc:
                failed = True
                entry.update(status="failed", reason=str(exc))
                LOGGER.error("%s: %s", dataset_id, exc)
        write_json(inventory, report)
    report["status"] = "failed" if failed else "success"
    write_json(inventory, report)
    return report
