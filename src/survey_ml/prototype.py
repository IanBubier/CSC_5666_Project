"""End-to-end Stage 4 prototype runner."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from importlib.metadata import distributions, version
from pathlib import Path
import platform
import subprocess
import tempfile

import pandas as pd

from survey_ml.benchmarking import benchmark_task, evaluate_test
from survey_ml.benchmarking.core import _estimator, NUMERIC_TYPES
from survey_ml.classification import load_task
from survey_ml.ingestion.io import sha256, write_json
from survey_ml.meta_selection import SELECTION_METRICS, build_examples, fit_logistic_selector
from survey_ml.meta_selection.core import SelectorUnavailable


def _bundle_hashes(directory):
    names = ["metadata.json", "X.parquet", "y.parquet", "splits.parquet",
             "observations.parquet", "audit.parquet", "missingness.parquet"]
    if (directory / "groups.parquet").exists():
        names.append("groups.parquet")
    return {name: sha256(directory / name) for name in names}


def _environment():
    """Capture installed versions and actual source bytes, including uncommitted edits."""
    package = Path(__file__).resolve().parent
    project = package.parent.parent
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=project,
                                  capture_output=True, text=True, check=False)
        status = subprocess.run(["git", "status", "--porcelain"], cwd=project,
                                capture_output=True, text=True, check=False)
        git_revision = revision.stdout.strip() if revision.returncode == 0 else None
        git_dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
    except OSError:
        git_revision, git_dirty = None, None
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "git_revision": git_revision, "git_dirty": git_dirty,
        "dependencies": {name: version(name) for name in
                         ("survey-ml", "pandas", "numpy", "scipy", "scikit-learn", "pyarrow")},
        "installed_distributions": sorted(
            [{"name": d.metadata["Name"], "version": d.version} for d in distributions()],
            key=lambda item: (item["name"] or "", item["version"])),
        "source_sha256": {str(path.relative_to(package)).replace("\\", "/"): sha256(path)
                          for path in sorted(package.rglob("*.py"))},
    }


def _settings(task, seed):
    numeric = [name for name in task.X if task.feature_types[name] in NUMERIC_TYPES]
    return {
        "numeric_columns": numeric,
        "positive_label": sorted(task.y.unique().tolist())[-1],
        "categorical_columns": [name for name in task.X if name not in numeric],
        "numeric_imputation": "median", "categorical_imputation": "most_frequent",
        "categorical_encoding": {"method": "one_hot", "handle_unknown": "ignore", "sparse_output": False},
        "scaled_numeric_classifiers": ["gaussian_nb"],
        "estimators": {name: _estimator(name, task.X, task.feature_types, seed).named_steps["model"].get_params()
                       for name in ("random_forest", "gaussian_nb")},
    }


def run(task_directories, output_dir, *, folds: int = 5, seed: int = 42, selection_metric: str = "roc_auc"):
    """Write an immutable RF/GaussianNB/meta-logistic prototype report.

    The logistic selector is fitted only when fold-level examples contain both
    winners. This avoids inventing a class just to force a demonstrator to run.
    """
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise ValueError(f"Prototype output already exists: {output_dir}; choose a new directory")
    if selection_metric not in SELECTION_METRICS:
        raise ValueError(f"Unknown selection metric: {selection_metric}")
    directories = [Path(path).resolve() for path in task_directories]
    if not directories:
        raise ValueError("At least one classification task directory is required")
    inputs = [{"path": str(path), "files": _bundle_hashes(path)} for path in directories]
    tasks = [load_task(path) for path in directories]
    if len({task.dataset_id for task in tasks}) != len(tasks):
        raise ValueError("Each task directory must identify a different task")
    environment = _environment()
    performances, descriptors, test_results, fold_assignments = [], [], [], []
    for task in tasks:
        scores, features, assignments = benchmark_task(task, folds=folds, seed=seed, return_assignments=True)
        fold_assignments.append(assignments)
        performances.append(scores)
        descriptors.append(features)
        test_results.extend(evaluate_test(task, name, seed=seed) for name in ("random_forest", "gaussian_nb"))
    performance = pd.concat(performances, ignore_index=True)
    feature_rows = pd.concat(descriptors, ignore_index=True)
    selector_status = {"status": "not_fitted", "reason": None}
    examples = None
    selector_rows = None
    try:
        examples = build_examples(performance, feature_rows, selection_metric=selection_metric)
        _, selector_rows = fit_logistic_selector(examples)
        selector_status["status"] = "fitted_in_sample_prototype_only"
        selector_status["reason"] = "Fold-level rows within a task are correlated; this is not a generalization estimate."
    except SelectorUnavailable as exc:
        selector_status["reason"] = str(exc)
    for task, path, record in zip(tasks, directories, inputs):
        if _bundle_hashes(path) != record["files"]:
            raise ValueError("An input task bundle changed during the prototype run; results were not saved")
        record.update(dataset_id=task.dataset_id, source_group_id=task.metadata["source_group_id"])
    if _environment()["source_sha256"] != environment["source_sha256"]:
        raise ValueError("Program source changed during the prototype run; results were not saved")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prototype-", dir=output_dir.parent) as temporary:
        stage = Path(temporary) / output_dir.name
        stage.mkdir()
        performance.to_parquet(stage / "fold_performance.parquet", index=False)
        feature_rows.to_parquet(stage / "fold_metafeatures.parquet", index=False)
        pd.concat(fold_assignments, ignore_index=True).to_parquet(stage / "fold_assignments.parquet", index=False)
        if examples is not None:
            examples.to_parquet(stage / "meta_examples.parquet", index=False)
        pd.DataFrame(test_results).to_parquet(stage / "test_performance.parquet", index=False)
        if selector_rows is not None:
            selector_rows.to_parquet(stage / "selector_in_sample.parquet", index=False)
        write_json(stage / "metadata.json", {"schema_version": 3, "stage": 4, "prototype": True, "folds": folds, "seed": seed,
            "base_classifiers": ["random_forest", "gaussian_nb"], "selection_metric": selection_metric,
            "selector": selector_status, "task_ids": [task.dataset_id for task in tasks],
            **environment, "created_utc": datetime.now(timezone.utc).isoformat(), "inputs": inputs,
            "configuration": {
                "folds": folds, "seed": seed, "fold_estimator_seed": "seed + fold (1-based)",
                "test_estimator_seed": seed, "selection_metric": selection_metric,
                "positive_class_policy": "Larger encoded label (classifier.classes_[1]); both probability metrics use its binary indicator",
                "split_policy": "StratifiedGroupKFold for repeated groups, otherwise StratifiedKFold; shuffle=True",
                "metafeatures": {"implementation": "observed_quantiles_v2", "continuous_bins": 10,
                                 "duplicate_boundaries": "drop", "missingness": "separate_category",
                                 "units": "bits", "minimum_predictors": 2, "target_classes": 2},
                "tasks": {task.dataset_id: _settings(task, seed) for task in tasks},
                "selector": {"model": "LogisticRegression", "scaler": "StandardScaler",
                             "random_state": 42, "max_iter": 1000, "class_weight": "balanced",
                             "C": 1.0, "solver": "lbfgs", "evaluation": "in_sample_only"}},
            "files": {path.name: sha256(path) for path in sorted(stage.glob("*.parquet"))},
            "limitations": ["Meta-features and base-model validation use only each task's saved training partition.",
                            "Saved test scores are descriptive base-model results; they do not evaluate the selector.",
                            "Selector predictions are in-sample; generalization requires evaluation on held-out source groups."]})
        stage.replace(output_dir)
    return json.loads((output_dir / "metadata.json").read_text(encoding="utf-8"))


def rerun_selector(prototype_dir, output_dir, *, selection_metric: str = "roc_auc"):
    """Fit a selector from immutable Stage 4 benchmark artifacts without refitting base models."""
    if selection_metric not in SELECTION_METRICS:
        raise ValueError(f"Unknown selection metric: {selection_metric}")
    prototype_dir, output_dir = Path(prototype_dir).resolve(), Path(output_dir)
    if output_dir.exists():
        raise ValueError(f"Selector output already exists: {output_dir}; choose a new directory")
    source_metadata_path = prototype_dir / "metadata.json"
    try:
        source_metadata = json.loads(source_metadata_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read Stage 4 metadata: {source_metadata_path}") from exc
    if source_metadata.get("stage") != 4:
        raise ValueError("Selector rerun requires Stage 4 prototype artifacts")
    required = ("fold_performance.parquet", "fold_metafeatures.parquet")
    expected = source_metadata.get("files", {})
    input_hashes = {"metadata.json": sha256(source_metadata_path)}
    for name in required:
        path = prototype_dir / name
        if not path.exists() or expected.get(name) != sha256(path):
            raise ValueError(f"Stage 4 input checksum mismatch: {name}")
        input_hashes[name] = sha256(path)
    performance = pd.read_parquet(prototype_dir / "fold_performance.parquet")
    descriptors = pd.read_parquet(prototype_dir / "fold_metafeatures.parquet")
    environment = _environment()
    selector_status = {"status": "not_fitted", "reason": None}
    examples = build_examples(performance, descriptors, selection_metric=selection_metric)
    selector_rows = None
    try:
        _, selector_rows = fit_logistic_selector(examples)
        selector_status["status"] = "fitted_in_sample_prototype_only"
        selector_status["reason"] = "Fold-level rows within a task are correlated; this is not a generalization estimate."
    except SelectorUnavailable as exc:
        selector_status["reason"] = str(exc)
    for name, digest in input_hashes.items():
        if sha256(prototype_dir / name) != digest:
            raise ValueError("Stage 4 input changed during selector rerun; results were not saved")
    if _environment()["source_sha256"] != environment["source_sha256"]:
        raise ValueError("Program source changed during selector rerun; results were not saved")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".selector-", dir=output_dir.parent) as temporary:
        stage = Path(temporary) / output_dir.name
        stage.mkdir()
        examples.to_parquet(stage / "meta_examples.parquet", index=False)
        if selector_rows is not None:
            selector_rows.to_parquet(stage / "selector_in_sample.parquet", index=False)
        write_json(stage / "metadata.json", {
            "schema_version": 1,
            "stage": 4,
            "artifact": "selector_rerun",
            "prototype": True,
            "selection_metric": selection_metric,
            "selector": selector_status,
            "source_prototype_dir": str(prototype_dir),
            "source_inputs": input_hashes,
            "source_task_ids": source_metadata.get("task_ids"),
            "created_utc": datetime.now(timezone.utc).isoformat(),
            **environment,
            "configuration": {"selector": {"model": "LogisticRegression", "scaler": "StandardScaler",
                                               "random_state": 42, "max_iter": 1000, "class_weight": "balanced",
                                               "C": 1.0, "solver": "lbfgs", "evaluation": "in_sample_only"}},
            "files": {path.name: sha256(path) for path in sorted(stage.glob("*.parquet"))},
            "limitations": ["Base-model scores and meta-features were reused from the referenced Stage 4 run.",
                            "Selector predictions are in-sample; generalization requires evaluation on held-out source groups."],
        })
        stage.replace(output_dir)
    return json.loads((output_dir / "metadata.json").read_text(encoding="utf-8"))
