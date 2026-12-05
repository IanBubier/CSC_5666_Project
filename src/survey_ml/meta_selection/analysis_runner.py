"""Auditable runner for descriptor/performance association tables."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
import tempfile

import pandas as pd

from survey_ml.ingestion.io import sha256, write_json
from survey_ml.meta_selection.analysis import descriptor_associations
from survey_ml.meta_selection.runner import _bundle_hashes, _environment, discover_task_directories


def _checked_table(directory: Path, name: str) -> tuple[pd.DataFrame, dict]:
    metadata_path, table_path = directory / "metadata.json", directory / name
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read artifact metadata: {metadata_path}") from exc
    if metadata.get("files", {}).get(name) != sha256(table_path):
        raise ValueError(f"Artifact checksum mismatch: {table_path}")
    return pd.read_parquet(table_path), {"path": str(directory),
                                         "files": {"metadata.json": sha256(metadata_path), name: sha256(table_path)}}


def _task_attributes(directories: list[Path]) -> pd.DataFrame:
    rows = []
    for directory in directories:
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        definition = metadata["task"]["definition"]
        dataset_id = definition["task"]["dataset_id"]
        matches = re.findall(r"(?:^|_)(asthma|diabetes|hypertension)(?:_|$)", dataset_id)
        if len(matches) != 1:
            raise ValueError(f"Cannot identify one target family from task dataset_id: {dataset_id}")
        rows.append({"dataset_id": dataset_id, "target_family": matches[0],
                     "predictor_count": len(definition["features"]["include"])})
    attributes = pd.DataFrame(rows)
    if attributes.dataset_id.duplicated().any():
        raise ValueError("Task collection contains duplicate dataset IDs")
    return attributes


def run_descriptor_associations(task_collection_dir, descriptor_artifact_dir, performance_dirs, output_dir, *,
                                reference_classifier: str = "logistic_regression", metric: str = "roc_auc",
                                seed: int = 42, bootstrap_replicates: int = 1000):
    """Write group-aware descriptor/performance association tables into a new directory."""
    if metric not in ("roc_auc", "balanced_accuracy", "average_precision"):
        raise ValueError(f"Unsupported performance metric: {metric}")
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise ValueError(f"Association output already exists: {output_dir}; choose a new directory")
    directories = discover_task_directories(task_collection_dir)
    inputs = [{"path": str(path), "files": _bundle_hashes(path)} for path in directories]
    attributes = _task_attributes(directories)
    descriptor_table, descriptor_source = _checked_table(Path(descriptor_artifact_dir).resolve(), "task_metafeatures.parquet")
    performance_parts, performance_sources = [], []
    for directory in performance_dirs:
        table, source = _checked_table(Path(directory).resolve(), "fold_performance.parquet")
        performance_parts.append(table)
        performance_sources.append(source)
    if not performance_parts:
        raise ValueError("At least one performance artifact is required")
    performance = pd.concat(performance_parts, ignore_index=True)
    environment = _environment()
    associations, differences = descriptor_associations(performance, descriptor_table, attributes,
                                                        reference_classifier=reference_classifier, metric=metric,
                                                        seed=seed, bootstrap_replicates=bootstrap_replicates)
    for record, directory in zip(inputs, directories):
        if _bundle_hashes(directory) != record["files"]:
            raise ValueError("An input task bundle changed during association analysis; results were not saved")
    if _environment()["source_sha256"] != environment["source_sha256"]:
        raise ValueError("Program source changed during association analysis; results were not saved")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".descriptor-associations-", dir=output_dir.parent) as temporary:
        stage = Path(temporary) / output_dir.name
        stage.mkdir()
        associations.to_parquet(stage / "descriptor_associations.parquet", index=False)
        differences.to_parquet(stage / "task_performance_differences.parquet", index=False)
        write_json(stage / "metadata.json", {
            "schema_version": 1, "stage": 4, "artifact": "descriptor_performance_associations",
            "metric": metric, "reference_classifier": reference_classifier, "seed": seed,
            "bootstrap_replicates": bootstrap_replicates, "inputs": inputs,
            "descriptor_source": descriptor_source, "performance_sources": performance_sources,
            "created_utc": datetime.now(timezone.utc).isoformat(), **environment,
            "configuration": {"task_score": "mean inner-CV score", "contrast": "candidate minus reference",
                              "adjustment": "rank-based residualization for target family and predictor count",
                              "uncertainty": "95% percentile interval from complete source-group bootstrap resamples"},
            "files": {path.name: sha256(path) for path in sorted(stage.glob("*.parquet"))},
            "limitations": ["Associations are descriptive, not causal estimates.",
                            "Source-group bootstrapping preserves within-release task dependence but cannot remove all confounding."],
        })
        stage.replace(output_dir)
    return json.loads((output_dir / "metadata.json").read_text(encoding="utf-8"))
