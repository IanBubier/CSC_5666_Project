"""Auditable task-level, source-group-held-out selector evaluation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from importlib.metadata import distributions, version
from pathlib import Path
import platform
import subprocess
import tempfile

import pandas as pd

from survey_ml.classification import load_task
from survey_ml.ingestion.io import sha256, write_json
from survey_ml.metafeatures import calculate
from survey_ml.meta_selection import FEATURE_SETS, SELECTION_METRICS, build_task_examples, evaluate_by_source_group


def _bundle_hashes(directory: Path) -> dict[str, str]:
    names = ["metadata.json", "X.parquet", "y.parquet", "splits.parquet",
             "observations.parquet", "audit.parquet", "missingness.parquet"]
    if (directory / "groups.parquet").exists():
        names.append("groups.parquet")
    return {name: sha256(directory / name) for name in names}


def _environment() -> dict:
    package = Path(__file__).resolve().parents[1]
    project = package.parent.parent
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=project,
                              capture_output=True, text=True, check=False)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=project,
                            capture_output=True, text=True, check=False)
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "git_revision": revision.stdout.strip() if revision.returncode == 0 else None,
        "git_dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
        "dependencies": {name: version(name) for name in
                         ("survey-ml", "pandas", "numpy", "scipy", "scikit-learn", "pyarrow")},
        "installed_distributions": sorted(
            [{"name": d.metadata["Name"], "version": d.version} for d in distributions()],
            key=lambda item: (item["name"] or "", item["version"])),
        "source_sha256": {str(path.relative_to(package)).replace("\\", "/"): sha256(path)
                          for path in sorted(package.rglob("*.py"))},
    }


def discover_task_directories(collection_dir) -> list[Path]:
    """Find task bundles in the release-workflow collection layout."""
    collection_dir = Path(collection_dir).resolve()
    paths = sorted(path.parent for path in collection_dir.glob("*/classification/*/metadata.json"))
    if not paths:
        raise ValueError(f"No task bundles found under: {collection_dir}")
    return paths


def run_grouped_evaluation(task_collection_dir, prototype_dir, output_dir, *, selection_metric: str,
                           feature_set: str = "all", classifiers: tuple[str, ...] = ("random_forest", "gaussian_nb"),
                           additional_performance_dir=None, additional_performance_dirs=None,
                           descriptor_artifact_dir=None):
    """Evaluate a selector on held-out source groups without refitting base models."""
    if selection_metric not in SELECTION_METRICS:
        raise ValueError(f"Unknown selection metric: {selection_metric}")
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown meta-feature set: {feature_set}")
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise ValueError(f"Grouped selector output already exists: {output_dir}; choose a new directory")
    prototype_dir = Path(prototype_dir).resolve()
    source_metadata_path = prototype_dir / "metadata.json"
    try:
        source_metadata = json.loads(source_metadata_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read Stage 4 metadata: {source_metadata_path}") from exc
    required = ("fold_performance.parquet", "test_performance.parquet")
    source_hashes = {"metadata.json": sha256(source_metadata_path)}
    for name in required:
        path = prototype_dir / name
        if source_metadata.get("files", {}).get(name) != sha256(path):
            raise ValueError(f"Stage 4 input checksum mismatch: {name}")
        source_hashes[name] = sha256(path)
    directories = discover_task_directories(task_collection_dir)
    inputs = [{"path": str(path), "files": _bundle_hashes(path)} for path in directories]
    tasks = [load_task(path) for path in directories]
    if len({task.dataset_id for task in tasks}) != len(tasks):
        raise ValueError("Each task directory must identify a different task")
    performance = pd.read_parquet(prototype_dir / "fold_performance.parquet")
    test_performance = pd.read_parquet(prototype_dir / "test_performance.parquet")
    if additional_performance_dir is not None and additional_performance_dirs is not None:
        raise ValueError("Use either additional_performance_dir or additional_performance_dirs, not both")
    additional_dirs = ([additional_performance_dir] if additional_performance_dir is not None else additional_performance_dirs or [])
    additional_dirs = [Path(path).resolve() for path in additional_dirs]
    additional_inputs = []
    for directory in additional_dirs:
        metadata_path = directory / "metadata.json"
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Cannot read additional classifier metadata: {metadata_path}") from exc
        files = {"metadata.json": sha256(metadata_path)}
        for name in required:
            path = directory / name
            if metadata.get("files", {}).get(name) != sha256(path):
                raise ValueError(f"Additional classifier input checksum mismatch: {path}")
            files[name] = sha256(path)
        additional_inputs.append({"path": str(directory), "files": files})
        performance = pd.concat([performance, pd.read_parquet(directory / "fold_performance.parquet")], ignore_index=True)
        test_performance = pd.concat([test_performance, pd.read_parquet(directory / "test_performance.parquet")], ignore_index=True)
    expected_ids = {task.dataset_id for task in tasks}
    if set(performance.dataset_id) != expected_ids or set(test_performance.dataset_id) != expected_ids:
        raise ValueError("Stage 4 source artifacts do not match the requested task collection")
    task_performance = performance.groupby(["dataset_id", "source_group_id", "classifier"], as_index=False)[selection_metric].mean()
    descriptor_source = {"mode": "calculated_from_task_training_partitions"}
    if descriptor_artifact_dir is None:
        descriptors = []
        for task in tasks:
            X_train, y_train = task.partition("train")
            descriptors.append({"dataset_id": task.dataset_id, "source_group_id": task.metadata["source_group_id"],
                                "training_rows": len(X_train), **calculate(X_train, y_train, task.feature_types)})
        task_descriptors = pd.DataFrame(descriptors)
    else:
        descriptor_artifact_dir = Path(descriptor_artifact_dir).resolve()
        descriptor_metadata_path = descriptor_artifact_dir / "metadata.json"
        descriptor_table_path = descriptor_artifact_dir / "task_metafeatures.parquet"
        try:
            descriptor_metadata = json.loads(descriptor_metadata_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Cannot read descriptor artifact metadata: {descriptor_metadata_path}") from exc
        if descriptor_metadata.get("files", {}).get("task_metafeatures.parquet") != sha256(descriptor_table_path):
            raise ValueError("Descriptor artifact checksum mismatch: task_metafeatures.parquet")
        cached_inputs = {record.get("dataset_id"): record.get("files") for record in descriptor_metadata.get("inputs", [])}
        current_inputs = {task.dataset_id: record["files"] for task, record in zip(tasks, inputs)}
        if cached_inputs != current_inputs:
            raise ValueError("Descriptor artifact task inputs do not match the requested task collection")
        task_descriptors = pd.read_parquet(descriptor_table_path)
        expected_groups = {task.dataset_id: task.metadata["source_group_id"] for task in tasks}
        received_groups = dict(zip(task_descriptors.dataset_id, task_descriptors.source_group_id))
        if received_groups != expected_groups or task_descriptors.dataset_id.duplicated().any():
            raise ValueError("Descriptor artifact task IDs or source groups do not match the requested task collection")
        descriptor_source = {"mode": "checksum_verified_cached_task_descriptors",
                             "path": str(descriptor_artifact_dir),
                             "files": {"metadata.json": sha256(descriptor_metadata_path),
                                       "task_metafeatures.parquet": sha256(descriptor_table_path)}}
    examples = build_task_examples(task_performance, task_descriptors, selection_metric=selection_metric, classifiers=classifiers)
    environment = _environment()
    predictions, summary, coefficients = evaluate_by_source_group(
        examples, feature_columns=FEATURE_SETS[feature_set], classifiers=classifiers,
        return_coefficients=True,
    )
    coefficient_summary = (coefficients.groupby(["candidate_classifier", "meta_feature"], as_index=False)
                            .agg(mean_standardized_coefficient=("standardized_coefficient", "mean"),
                                 median_standardized_coefficient=("standardized_coefficient", "median"),
                                 standard_deviation=("standardized_coefficient", "std"),
                                 positive_fit_fraction=("standardized_coefficient", lambda values: float((values > 0).mean())),
                                 outer_fits=("held_out_source_group_id", "nunique")))
    selected = test_performance.merge(predictions[["dataset_id", "source_group_id", "winner", "selector_prediction"]],
                                      on="dataset_id", validate="many_to_one")
    selected = selected.loc[selected.classifier.eq(selected.selector_prediction)].copy()
    if len(selected) != len(predictions):
        raise ValueError("Each selector prediction must match exactly one saved base-model test result")
    for record, task, path in zip(inputs, tasks, directories):
        if _bundle_hashes(path) != record["files"]:
            raise ValueError("An input task bundle changed during grouped evaluation; results were not saved")
        record.update(dataset_id=task.dataset_id, source_group_id=task.metadata["source_group_id"])
    for name, digest in source_hashes.items():
        if sha256(prototype_dir / name) != digest:
            raise ValueError("Stage 4 source artifact changed during grouped evaluation; results were not saved")
    for record in additional_inputs:
        directory = Path(record["path"])
        if any(sha256(directory / name) != digest for name, digest in record["files"].items()):
            raise ValueError("Additional classifier artifact changed during grouped evaluation; results were not saved")
    if descriptor_artifact_dir is not None:
        if any(sha256(descriptor_artifact_dir / name) != digest for name, digest in descriptor_source["files"].items()):
            raise ValueError("Descriptor artifact changed during grouped evaluation; results were not saved")
    if _environment()["source_sha256"] != environment["source_sha256"]:
        raise ValueError("Program source changed during grouped evaluation; results were not saved")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".grouped-selector-", dir=output_dir.parent) as temporary:
        stage = Path(temporary) / output_dir.name
        stage.mkdir()
        task_performance.to_parquet(stage / "task_inner_cv_performance.parquet", index=False)
        task_descriptors.to_parquet(stage / "task_metafeatures.parquet", index=False)
        examples.to_parquet(stage / "task_meta_examples.parquet", index=False)
        predictions.to_parquet(stage / "grouped_selector_predictions.parquet", index=False)
        coefficients.to_parquet(stage / "selector_outer_fold_coefficients.parquet", index=False)
        coefficient_summary.to_parquet(stage / "selector_coefficient_summary.parquet", index=False)
        coefficient_summary.to_csv(stage / "selector_coefficient_summary.csv", index=False)
        selected.to_parquet(stage / "selected_test_performance.parquet", index=False)
        write_json(stage / "metadata.json", {
            "schema_version": 1, "stage": 4, "artifact": "grouped_selector_evaluation",
            "selection_metric": selection_metric, "feature_set": feature_set, "candidate_classifiers": list(classifiers),
            "source_prototype_dir": str(prototype_dir), "additional_performance_dir": str(additional_performance_dir) if additional_performance_dir else None,
            "additional_performance_dirs": [str(path) for path in additional_dirs],
            "source_inputs": source_hashes, "additional_source_inputs": additional_inputs,
            "descriptor_source": descriptor_source, "inputs": inputs, "created_utc": datetime.now(timezone.utc).isoformat(),
            "summary": {**summary, "selected_test_metric_mean": float(selected[selection_metric].mean())},
            "configuration": {"task_label": "mean inner-CV metric on each task training partition",
                              "task_metafeatures": "calculated from each full task training partition",
                              "outer_evaluation": "leave one source_group_id out",
                              "selector": {"model": "LogisticRegression", "scaler": "StandardScaler",
                                           "random_state": 42, "max_iter": 1000, "class_weight": "balanced",
                                           "C": 1.0, "solver": "lbfgs"}},
            **environment,
            "files": {path.name: sha256(path)
                      for path in sorted([*stage.glob("*.parquet"), *stage.glob("*.csv")])},
            "limitations": ["The saved test partitions evaluate the classifier selected by the outer selector.",
                            "Inner-CV winner labels and full-training meta-features never use saved test observations.",
                            "Release groups remain few; uncertainty should be reported when interpreting estimates.",
                            "Selector coefficients summarize overlapping outer-training fits; they are descriptive model weights, not independent association estimates or causal effects."],
        })
        stage.replace(output_dir)
    return json.loads((output_dir / "metadata.json").read_text(encoding="utf-8"))
