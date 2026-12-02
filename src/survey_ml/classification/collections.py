"""Load related, separately validated classification tasks as one collection."""

from collections.abc import Iterable

from survey_ml.classification.catalog import MATRIX, PREDICTOR_SETS, QUESTIONS, read_matrix, select_releases
from survey_ml.classification.model import ClassificationTask, TaskError
from survey_ml.classification.storage import list_tasks, load_task_by_id


def load_task_set(dataset_ids=None, *, question=None, survey=None, release=None,
                  predictor_set=None, root=None, config_dir="configs/classification",
                  matrix=MATRIX) -> dict[str, ClassificationTask]:
    """Return a dataset-ID keyed dictionary for explicit IDs or reviewed matrix rows.

    With filters, omitted dimensions include all reviewed values. Explicit IDs can
    also name custom tasks. root optionally overrides all artifact parents.
    Every selected bundle must load successfully before the dictionary is returned.
    """
    if dataset_ids is not None:
        if any(v is not None for v in (question, survey, release, predictor_set)):
            raise TaskError("Choose explicit dataset IDs or collection filters")
        if isinstance(dataset_ids, (str, bytes)) or not isinstance(dataset_ids, Iterable):
            raise TaskError("Pass dataset_ids as a sequence of IDs")
        ids = list(dataset_ids)
        if any(not isinstance(i, str) for i in ids) or len(ids) != len(set(ids)):
            raise TaskError("Collection IDs must be unique strings")
    else:
        if question is not None and question not in QUESTIONS:
            raise TaskError(f"Unknown prediction question: {question}")
        if predictor_set is not None and predictor_set not in PREDICTOR_SETS:
            raise TaskError(f"Unknown predictor set: {predictor_set}")
        rows = read_matrix(matrix)
        ids = []
        for outcome in QUESTIONS if question is None else (question,):
            for variant in PREDICTOR_SETS if predictor_set is None else (predictor_set,):
                for group, row in select_releases(rows, outcome, variant).items():
                    if (row["status"] == f"{variant}_prepared"
                            and (survey is None or survey == row["survey"])
                            and (release is None or str(release) == row["release"])):
                        ids.append(f"{group}_{outcome}_{variant}")
    if not ids:
        raise TaskError("No datasets selected; check the IDs or collection filters")

    if root is None:
        roots = {entry["dataset_id"]: entry["root"] for entry in list_tasks(config_dir)}
        missing = [i for i in ids if i not in roots]
        if missing:
            raise TaskError(f"Unconfigured dataset IDs: {', '.join(missing)}")
    else:
        roots = dict.fromkeys(ids, root)
    return {i: load_task_by_id(i, root=roots[i]) for i in ids}
