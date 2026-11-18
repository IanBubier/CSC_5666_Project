import numpy as np
import pandas as pd

from survey_ml.benchmarking import benchmark_task
from survey_ml.classification.build import build_task
from survey_ml.meta_selection import META_FEATURE_COLUMNS, build_examples, fit_logistic_selector
from survey_ml.metafeatures import calculate


def _task():
    n = 80
    frame = pd.DataFrame({
        "id": [f"{i:03d}" for i in range(n)], "age": [30] * n,
        "target": ["1"] * 40 + ["2"] * 40,
        "measure": np.r_[np.linspace(1, 5, 40), np.linspace(4, 8, 40)],
        "category": pd.Categorical((["a", "b"] * 20) + (["b", "c"] * 20)),
    })
    types = {"id": "identifier", "age": "discrete", "target": "binary", "measure": "continuous", "category": "nominal"}
    dictionary = {"variables": {name: {"semantic_type": kind, "documentation_status": "verified",
                                        "value_labels": ({"1": "yes", "2": "no"} if name == "target" else {}),
                                        "missing_codes": {}, "component": "test"} for name, kind in types.items()}}
    config = {"task": {"dataset_id": "stage4_synthetic", "version": "1", "population": "test", "relationship": "test", "survey_design": "test"},
              "source": {"name": "test", "release": "1", "source_group_id": "test_group", "identifier": "id"},
              "target": {"variable": "target", "meaning": "test", "label_kind": "test", "documentation_url": "https://example.test",
                         "mapping": {"1": 1, "2": 0}, "excluded_codes": {}, "missing_policy": "exclude", "unmapped_policy": "error"},
              "features": {"include": ["measure", "category"], "rationale": "test", "default_exclusion": "test", "leakage_review": "test"},
              "eligibility": [{"column": "age", "operator": "ge", "value": 20, "reason": "young"}],
              "split": {"method": "stratified", "seed": 2, "test_size": 0.2}}
    return build_task(frame, dictionary, config)


def test_requested_metafeatures_and_fold_benchmarks_use_training_partition():
    task = _task()
    X, y = task.partition("train")
    values = calculate(X, y, task.feature_types)
    assert set(values) == set(META_FEATURE_COLUMNS)
    assert all(np.isfinite(list(values.values())))
    scores, features = benchmark_task(task, folds=4, seed=7)
    assert len(scores) == 8
    assert len(features) == 4
    assert set(scores.classifier) == {"random_forest", "gaussian_nb"}
    assert scores.roc_auc.between(0, 1).all()
    assert set(features) >= set(META_FEATURE_COLUMNS)


def test_logistic_selector_wires_valid_binary_examples():
    descriptors = pd.DataFrame([{"dataset_id": "a", "source_group_id": "a", "fold": 1, **{name: float(i) for i, name in enumerate(META_FEATURE_COLUMNS)}},
                                {"dataset_id": "b", "source_group_id": "b", "fold": 1, **{name: float(i + 1) for i, name in enumerate(META_FEATURE_COLUMNS)}}])
    performance = pd.DataFrame([
        {"dataset_id": "a", "fold": 1, "classifier": "random_forest", "roc_auc": .8},
        {"dataset_id": "a", "fold": 1, "classifier": "gaussian_nb", "roc_auc": .7},
        {"dataset_id": "b", "fold": 1, "classifier": "random_forest", "roc_auc": .6},
        {"dataset_id": "b", "fold": 1, "classifier": "gaussian_nb", "roc_auc": .7},
    ])
    examples = build_examples(performance, descriptors)
    _, result = fit_logistic_selector(examples)
    assert set(result.selector_prediction_in_sample) <= {"random_forest", "gaussian_nb"}
