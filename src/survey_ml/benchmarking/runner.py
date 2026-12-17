"""Run one additional base classifier across an auditable task collection."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
import tempfile

import pandas as pd

from survey_ml.benchmarking.core import _estimator, benchmark_task, evaluate_test, evaluate_test_calibration, thresholded_balanced_accuracy
from survey_ml.classification import load_task
from survey_ml.ingestion.io import sha256, write_json
from survey_ml.prototype import _bundle_hashes, _environment


def discover_task_directories(collection_dir) -> list[Path]:
    collection_dir = Path(collection_dir).resolve()
    paths = sorted(path.parent for path in collection_dir.glob("*/classification/*/metadata.json"))
    if not paths:
        raise ValueError(f"No task bundles found under: {collection_dir}")
    return paths


def run_classifier_collection(task_collection_dir, output_dir, *, classifier: str, folds: int = 5, seed: int = 42):
    """Benchmark one classifier without modifying earlier multi-classifier artifacts."""
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise ValueError(f"Classifier benchmark output already exists: {output_dir}; choose a new directory")
    directories = discover_task_directories(task_collection_dir)
    inputs = [{"path": str(path), "files": _bundle_hashes(path)} for path in directories]
    tasks = [load_task(path) for path in directories]
    if len({task.dataset_id for task in tasks}) != len(tasks):
        raise ValueError("Each task directory must identify a different task")
    # Fail before producing any output if the requested classifier is unknown.
    _estimator(classifier, tasks[0].X, tasks[0].feature_types, seed)
    environment = _environment()
    performances, assignments, tests = [], [], []
    for task in tasks:
        scores, _, fold_assignment = benchmark_task(task, folds=folds, seed=seed,
                                                     classifiers=(classifier,), calculate_metafeatures=False,
                                                     return_assignments=True)
        performances.append(scores)
        assignments.append(fold_assignment)
        tests.append(evaluate_test(task, classifier, seed=seed))
    performance = pd.concat(performances, ignore_index=True)
    fold_assignments = pd.concat(assignments, ignore_index=True)
    test_performance = pd.DataFrame(tests)
    for record, task, path in zip(inputs, tasks, directories):
        if _bundle_hashes(path) != record["files"]:
            raise ValueError("An input task bundle changed during classifier benchmarking; results were not saved")
        record.update(dataset_id=task.dataset_id, source_group_id=task.metadata["source_group_id"])
    if _environment()["source_sha256"] != environment["source_sha256"]:
        raise ValueError("Program source changed during classifier benchmarking; results were not saved")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".classifier-benchmark-", dir=output_dir.parent) as temporary:
        stage = Path(temporary) / output_dir.name
        stage.mkdir()
        performance.to_parquet(stage / "fold_performance.parquet", index=False)
        fold_assignments.to_parquet(stage / "fold_assignments.parquet", index=False)
        test_performance.to_parquet(stage / "test_performance.parquet", index=False)
        write_json(stage / "metadata.json", {
            "schema_version": 1, "stage": 4, "artifact": "additional_classifier_benchmark",
            "classifier": classifier, "folds": folds, "seed": seed, "inputs": inputs,
            "created_utc": datetime.now(timezone.utc).isoformat(), **environment,
            "configuration": {"fold_estimator_seed": "seed + fold (1-based)",
                              "test_estimator_seed": seed,
                              "preprocessing": "fold-local median/mode imputation, one-hot encoding, and numeric scaling"},
            "files": {path.name: sha256(path) for path in sorted(stage.glob("*.parquet"))},
            "limitations": ["This artifact benchmarks one additional base classifier.",
                            "It does not retrain or alter prior RF/GaussianNB artifacts."],
        })
        stage.replace(output_dir)
    return json.loads((output_dir / "metadata.json").read_text(encoding="utf-8"))


def run_calibration_collection(task_collection_dir, output_dir, *, classifiers: tuple[str, ...], seed: int = 42):
    """Evaluate pre-specified classifiers' probability quality without saving records."""
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise ValueError(f"Calibration output already exists: {output_dir}; choose a new directory")
    if not classifiers or len(set(classifiers)) != len(classifiers):
        raise ValueError("Specify one or more distinct classifiers for calibration evaluation")
    directories = discover_task_directories(task_collection_dir)
    inputs = [{"path": str(path), "files": _bundle_hashes(path)} for path in directories]
    tasks = [load_task(path) for path in directories]
    _estimator(classifiers[0], tasks[0].X, tasks[0].feature_types, seed)
    environment = _environment()
    records = []
    for task in tasks:
        for classifier in classifiers:
            records.append(evaluate_test_calibration(task, classifier, seed=seed))
    calibration = pd.DataFrame(records)
    for record, task, path in zip(inputs, tasks, directories):
        if _bundle_hashes(path) != record["files"]:
            raise ValueError("An input task bundle changed during calibration evaluation; results were not saved")
        record.update(dataset_id=task.dataset_id, source_group_id=task.metadata["source_group_id"])
    if _environment()["source_sha256"] != environment["source_sha256"]:
        raise ValueError("Program source changed during calibration evaluation; results were not saved")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".calibration-evaluation-", dir=output_dir.parent) as temporary:
        stage = Path(temporary) / output_dir.name
        stage.mkdir()
        calibration.to_parquet(stage / "test_calibration.parquet", index=False)
        write_json(stage / "metadata.json", {
            "schema_version": 1, "stage": 4, "artifact": "test_calibration_evaluation",
            "classifiers": list(classifiers), "seed": seed, "inputs": inputs,
            "created_utc": datetime.now(timezone.utc).isoformat(), **environment,
            "configuration": {"fit": "one model fit on each task's saved training partition",
                              "evaluation": "one score on each untouched saved test partition"},
            "files": {"test_calibration.parquet": sha256(stage / "test_calibration.parquet")},
            "limitations": ["Brier score and log loss summarize probability quality but do not identify a causal source of miscalibration.",
                            "Individual respondent probabilities are intentionally not persisted."],
        })
        stage.replace(output_dir)
    return json.loads((output_dir / "metadata.json").read_text(encoding="utf-8"))


def run_threshold_collection(task_collection_dir, output_dir, *, classifier: str, folds: int = 5, seed: int = 42):
    """Evaluate cross-fitted balanced-accuracy threshold selection across tasks."""
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise ValueError(f"Threshold benchmark output already exists: {output_dir}; choose a new directory")
    directories = discover_task_directories(task_collection_dir)
    inputs = [{"path": str(path), "files": _bundle_hashes(path)} for path in directories]
    tasks = [load_task(path) for path in directories]
    if len({task.dataset_id for task in tasks}) != len(tasks):
        raise ValueError("Each task directory must identify a different task")
    _estimator(classifier, tasks[0].X, tasks[0].feature_types, seed)
    environment = _environment()
    folds_out, tests = [], []
    for task in tasks:
        fold_scores, test_score = thresholded_balanced_accuracy(task, classifier, folds=folds, seed=seed)
        folds_out.append(fold_scores)
        tests.append(test_score)
    fold_performance = pd.concat(folds_out, ignore_index=True)
    test_performance = pd.DataFrame(tests)
    for record, task, path in zip(inputs, tasks, directories):
        if _bundle_hashes(path) != record["files"]:
            raise ValueError("An input task bundle changed during threshold benchmarking; results were not saved")
        record.update(dataset_id=task.dataset_id, source_group_id=task.metadata["source_group_id"])
    if _environment()["source_sha256"] != environment["source_sha256"]:
        raise ValueError("Program source changed during threshold benchmarking; results were not saved")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".threshold-benchmark-", dir=output_dir.parent) as temporary:
        stage = Path(temporary) / output_dir.name
        stage.mkdir()
        fold_performance.to_parquet(stage / "fold_threshold_performance.parquet", index=False)
        test_performance.to_parquet(stage / "test_threshold_performance.parquet", index=False)
        write_json(stage / "metadata.json", {
            "schema_version": 1, "stage": 4, "artifact": "threshold_benchmark",
            "classifier": classifier, "folds": folds, "seed": seed, "inputs": inputs,
            "created_utc": datetime.now(timezone.utc).isoformat(), **environment,
            "configuration": {"threshold_selection": "maximize balanced accuracy on other out-of-fold training probabilities",
                              "fold_evaluation": "threshold selected without that fold's labels",
                              "test_evaluation": "threshold selected from all training out-of-fold probabilities",
                              "fold_estimator_seed": "seed + fold (1-based)", "test_estimator_seed": seed},
            "files": {path.name: sha256(path) for path in sorted(stage.glob("*.parquet"))},
            "limitations": ["The saved test score evaluates a threshold selected without saved test labels.",
                            "Probability predictions are not persisted because they are respondent-level records."],
        })
        stage.replace(output_dir)
    return json.loads((output_dir / "metadata.json").read_text(encoding="utf-8"))
