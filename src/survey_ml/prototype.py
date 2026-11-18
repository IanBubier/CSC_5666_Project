"""End-to-end Stage 4 prototype runner."""

from __future__ import annotations

import json
from pathlib import Path
import platform
import subprocess
import tempfile

import pandas as pd

from survey_ml.benchmarking import benchmark_task, evaluate_test
from survey_ml.classification import load_task
from survey_ml.ingestion.io import write_json
from survey_ml.meta_selection import MetaSelectionError, build_examples, fit_logistic_selector


def run(task_directories, output_dir, *, folds: int = 5, seed: int = 42):
    """Write an immutable RF/GaussianNB/meta-logistic prototype report.

    The logistic selector is fitted only when fold-level examples contain both
    winners. This avoids inventing a class just to force a demonstrator to run.
    """
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise ValueError(f"Prototype output already exists: {output_dir}; choose a new directory")
    tasks = [load_task(path) for path in task_directories]
    if len({task.dataset_id for task in tasks}) != len(tasks):
        raise ValueError("Each task directory must identify a different task")
    performances, descriptors, test_results = [], [], []
    for task in tasks:
        scores, features = benchmark_task(task, folds=folds, seed=seed)
        performances.append(scores)
        descriptors.append(features)
        test_results.extend(evaluate_test(task, name, seed=seed) for name in ("random_forest", "gaussian_nb"))
    performance = pd.concat(performances, ignore_index=True)
    feature_rows = pd.concat(descriptors, ignore_index=True)
    selector_status = {"status": "not_fitted", "reason": None}
    examples = None
    selector_rows = None
    try:
        examples = build_examples(performance, feature_rows)
        _, selector_rows = fit_logistic_selector(examples)
        selector_status["status"] = "fitted_in_sample_prototype_only"
        selector_status["reason"] = "Fold-level rows within a task are correlated; this is not a generalization estimate."
    except MetaSelectionError as exc:
        selector_status["reason"] = str(exc)
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip() or None
    except OSError:
        revision = None
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prototype-", dir=output_dir.parent) as temporary:
        stage = Path(temporary) / output_dir.name
        stage.mkdir()
        performance.to_parquet(stage / "fold_performance.parquet", index=False)
        feature_rows.to_parquet(stage / "fold_metafeatures.parquet", index=False)
        if examples is not None:
            examples.to_parquet(stage / "meta_examples.parquet", index=False)
        pd.DataFrame(test_results).to_parquet(stage / "test_performance.parquet", index=False)
        if selector_rows is not None:
            selector_rows.to_parquet(stage / "selector_in_sample.parquet", index=False)
        write_json(stage / "metadata.json", {"stage": 4, "prototype": True, "folds": folds, "seed": seed,
            "base_classifiers": ["random_forest", "gaussian_nb"], "selection_metric": "roc_auc",
            "selector": selector_status, "task_ids": [task.dataset_id for task in tasks],
            "python": platform.python_version(), "git_revision": revision,
            "limitations": ["Meta-features and base-model validation use only each task's saved training partition.",
                            "Saved test scores are descriptive base-model results; they do not evaluate the selector.",
                            "Two source groups cannot establish meta-selector generalization."]})
        stage.replace(output_dir)
    return json.loads((output_dir / "metadata.json").read_text(encoding="utf-8"))
