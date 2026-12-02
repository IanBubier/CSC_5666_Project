"""Checksum-verified task bundles. All tables carry observation_id explicitly."""

import json
from pathlib import Path
import tempfile
import pandas as pd
from survey_ml.classification.model import ClassificationTask, TaskError
from survey_ml.ingestion.io import sha256, write_json


def save_task(task, directory):
    task.validate()
    directory = Path(directory)
    if directory.exists():
        raise TaskError(f"Task output already exists: {directory}; use a new output directory/version")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".task-", dir=directory.parent) as temporary:
        stage = Path(temporary) / task.dataset_id
        stage.mkdir()
        tables = {"X": task.X, "y": task.y.to_frame(), "splits": task.splits.to_frame(),
                  "observations": task.observations, "audit": task.audit, "missingness": task.missingness}
        if task.groups is not None:
            tables["groups"] = task.groups.to_frame()
        hashes = {}
        for name, table in tables.items():
            path = stage / f"{name}.parquet"
            table.to_parquet(path, index=True)
            pd.testing.assert_frame_equal(table, pd.read_parquet(path))
            hashes[path.name] = sha256(path)
        write_json(stage / "metadata.json", {"task": task.metadata, "feature_types": task.feature_types, "files": hashes})
        restored = load_task(stage)
        pd.testing.assert_frame_equal(restored.X, task.X)
        stage.replace(directory)
    return directory


def load_task(directory):
    directory = Path(directory)
    try:
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        if not isinstance(metadata, dict) or not all(
            isinstance(metadata.get(key), dict) for key in ("task", "feature_types", "files")
        ):
            raise TaskError("Invalid task bundle metadata")
        required = {"X.parquet", "y.parquet", "splits.parquet", "observations.parquet", "audit.parquet", "missingness.parquet"}
        if not required.issubset(metadata["files"]) or set(metadata["files"]) - (required | {"groups.parquet"}):
            raise TaskError("Invalid task bundle file inventory")
        if (directory / "groups.parquet").exists() and "groups.parquet" not in metadata["files"]:
            raise TaskError("Task inventory omits saved groups")
        tables = {}
        for name, digest in metadata["files"].items():
            path = directory / name
            if sha256(path) != digest:
                raise TaskError(f"Task checksum mismatch: {name}")
            tables[name.removesuffix(".parquet")] = pd.read_parquet(path)
        return ClassificationTask(metadata["task"]["dataset_id"], tables["X"], tables["y"]["target"],
                                  metadata["feature_types"], metadata["task"],
                                  tables["groups"]["group_id"] if "groups" in tables else None,
                                  tables["splits"]["partition"], tables["observations"], tables["audit"],
                                  tables["missingness"]).validate()
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise TaskError(f"Cannot load classification task {directory}: {exc}") from exc


def list_tasks(config_dir="configs/classification"):
    """List configured artifact locations without reading source data."""
    from survey_ml.classification.settings import list_definitions
    return [{"dataset_id": config["task"]["dataset_id"], "config": str(path),
             "root": str(paths["output_dir"]),
             "artifact_dir": str(paths["output_dir"] / config["task"]["dataset_id"])}
            for path, config, paths in list_definitions(config_dir)]


def load_task_by_id(dataset_id, root=None, *, config_dir="configs/classification"):
    """Load a task from an explicit artifact root without exposing ingestion."""
    import re
    if not isinstance(dataset_id, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_]*", dataset_id):
        raise TaskError("Invalid dataset_id")
    if root is None:
        matches = [t for t in list_tasks(config_dir) if t["dataset_id"] == dataset_id]
        if not matches:
            raise TaskError("Task ID is not configured; specify a task root or config directory")
        root = matches[0]["root"]
    task = load_task(Path(root) / dataset_id)
    if task.dataset_id != dataset_id:
        raise TaskError("Requested dataset ID differs from saved metadata")
    return task
