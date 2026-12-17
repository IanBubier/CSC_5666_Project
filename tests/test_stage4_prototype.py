import numpy as np
import pandas as pd
import pytest

from survey_ml.benchmarking import benchmark_task
from survey_ml.classification.build import build_task
from survey_ml.meta_selection import META_FEATURE_COLUMNS, build_examples, build_task_examples, evaluate_by_source_group, fit_logistic_selector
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
    logistic_scores, _ = benchmark_task(task, folds=4, seed=7, classifiers=("logistic_regression",))
    assert set(logistic_scores.classifier) == {"logistic_regression"}
    assert logistic_scores.roc_auc.between(0, 1).all()


def test_threshold_selection_is_fold_safe_and_uses_no_saved_test_labels():
    from survey_ml.benchmarking.core import thresholded_balanced_accuracy

    folds, test = thresholded_balanced_accuracy(_task(), "xgboost_shallow", folds=4, seed=7)
    assert len(folds) == 4
    assert folds.threshold.between(0, 1).all()
    assert folds.balanced_accuracy.between(0, 1).all()
    assert test["threshold"] >= 0 and test["threshold"] <= 1
    assert test["balanced_accuracy"] >= 0 and test["balanced_accuracy"] <= 1
    assert test["test_rows"] == len(_task().partition("test")[0])


def test_saved_test_calibration_returns_probability_quality_metrics():
    from survey_ml.benchmarking.core import evaluate_test_calibration

    result = evaluate_test_calibration(_task(), "gaussian_nb", seed=7)
    assert result["test_rows"] == len(_task().partition("test")[0])
    assert 0 <= result["positive_prevalence"] <= 1
    assert result["brier_score"] >= 0
    assert result["log_loss"] >= 0
    assert 0 <= result["extreme_probability_rate"] <= 1


@pytest.mark.parametrize("classifier", [
    "gaussian_nb_smoothed",
    "logistic_regression_weak_l2",
    "logistic_regression_strong_l2",
    "logistic_regression_very_strong_l2",
    "logistic_regression_pairwise_interactions",
    "random_forest_shallow",
    "random_forest_depth6",
    "random_forest_leaf5",
    "xgboost_shallow",
])
def test_candidate_configurations_fit_synthetic_task(classifier):
    """Each documented candidate must work through the fold-safe benchmark path."""
    scores, _ = benchmark_task(_task(), folds=4, seed=7, classifiers=(classifier,))
    assert set(scores.classifier) == {classifier}
    assert scores.roc_auc.between(0, 1).all()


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


def test_balanced_accuracy_can_define_selector_winners():
    descriptors = pd.DataFrame([{"dataset_id": "a", "source_group_id": "a", "fold": 1,
                                 **{name: float(i) for i, name in enumerate(META_FEATURE_COLUMNS)}},
                                {"dataset_id": "b", "source_group_id": "b", "fold": 1,
                                 **{name: float(i + 1) for i, name in enumerate(META_FEATURE_COLUMNS)}}])
    performance = pd.DataFrame([
        {"dataset_id": "a", "fold": 1, "classifier": "random_forest", "roc_auc": .8, "balanced_accuracy": .6},
        {"dataset_id": "a", "fold": 1, "classifier": "gaussian_nb", "roc_auc": .7, "balanced_accuracy": .7},
        {"dataset_id": "b", "fold": 1, "classifier": "random_forest", "roc_auc": .6, "balanced_accuracy": .8},
        {"dataset_id": "b", "fold": 1, "classifier": "gaussian_nb", "roc_auc": .7, "balanced_accuracy": .7},
    ])
    examples = build_examples(performance, descriptors, selection_metric="balanced_accuracy")
    assert examples.set_index("dataset_id").winner.to_dict() == {"a": "gaussian_nb", "b": "random_forest"}
    assert set(examples.selection_metric) == {"balanced_accuracy"}


def test_task_examples_and_source_group_evaluation_hold_out_complete_groups():
    rows, descriptors = [], []
    for group, winners in {"release_a": ("random_forest", "gaussian_nb"),
                           "release_b": ("random_forest", "gaussian_nb"),
                           "release_c": ("random_forest", "gaussian_nb")}.items():
        for index, winner in enumerate(winners):
            dataset_id = f"{group}_{index}"
            descriptors.append({"dataset_id": dataset_id, "source_group_id": group,
                                **{name: float(index) for name in META_FEATURE_COLUMNS}})
            for classifier in ("random_forest", "gaussian_nb"):
                rows.append({"dataset_id": dataset_id, "source_group_id": group, "classifier": classifier,
                             "balanced_accuracy": .8 if classifier == winner else .6})
    examples = build_task_examples(pd.DataFrame(rows), pd.DataFrame(descriptors), selection_metric="balanced_accuracy")
    predictions, summary = evaluate_by_source_group(examples)
    assert len(predictions) == len(examples) == 6
    assert set(predictions.held_out_source_group_id) == {"release_a", "release_b", "release_c"}
    assert summary["source_groups"] == 3 and summary["tasks"] == 6


def test_grouped_evaluation_reports_one_class_training_as_infeasible():
    rows = []
    for group, winner in (("release_a", "random_forest"), ("release_b", "gaussian_nb"), ("release_c", "gaussian_nb")):
        rows.append({"dataset_id": group, "source_group_id": group, "winner": winner,
                     **{name: .1 for name in META_FEATURE_COLUMNS}})
    from survey_ml.meta_selection.core import SelectorUnavailable
    with pytest.raises(SelectorUnavailable, match="lacks all candidate winner classes"):
        evaluate_by_source_group(pd.DataFrame(rows))


def test_task_examples_and_grouped_evaluation_support_three_candidates():
    rows, descriptors = [], []
    classifiers = ("logistic_regression", "random_forest_shallow", "xgboost_shallow")
    for group, winners in {"release_a": classifiers, "release_b": classifiers, "release_c": classifiers}.items():
        for index, winner in enumerate(winners):
            dataset_id = f"{group}_{index}"
            descriptors.append({"dataset_id": dataset_id, "source_group_id": group,
                                **{name: float(index) for name in META_FEATURE_COLUMNS}})
            for classifier in classifiers:
                rows.append({"dataset_id": dataset_id, "source_group_id": group, "classifier": classifier,
                             "roc_auc": .8 if classifier == winner else .6})
    examples = build_task_examples(pd.DataFrame(rows), pd.DataFrame(descriptors), classifiers=classifiers)
    predictions, summary = evaluate_by_source_group(examples, classifiers=classifiers)
    assert len(predictions) == len(examples) == 9
    assert set(predictions.selector_prediction).issubset(classifiers)
    assert set(summary["candidate_classifiers"]) == set(classifiers)
    for classifier in classifiers:
        assert f"selector_probability_{classifier}" in predictions


def test_task_examples_and_grouped_evaluation_support_four_candidates():
    rows, descriptors = [], []
    classifiers = ("gaussian_nb", "logistic_regression", "random_forest_shallow", "xgboost_shallow")
    for group, winners in {"release_a": classifiers, "release_b": classifiers, "release_c": classifiers}.items():
        for index, winner in enumerate(winners):
            dataset_id = f"{group}_{index}"
            descriptors.append({"dataset_id": dataset_id, "source_group_id": group,
                                **{name: float(index) for name in META_FEATURE_COLUMNS}})
            for classifier in classifiers:
                rows.append({"dataset_id": dataset_id, "source_group_id": group, "classifier": classifier,
                             "roc_auc": .8 if classifier == winner else .6})
    examples = build_task_examples(pd.DataFrame(rows), pd.DataFrame(descriptors), classifiers=classifiers)
    predictions, summary = evaluate_by_source_group(examples, classifiers=classifiers)
    assert len(predictions) == len(examples) == 12
    assert set(predictions.selector_prediction).issubset(classifiers)
    assert set(summary["candidate_classifiers"]) == set(classifiers)


def test_grouped_evaluation_can_return_standardized_selector_coefficients():
    rows, descriptors = [], []
    classifiers = ("gaussian_nb", "logistic_regression", "random_forest_shallow", "xgboost_shallow")
    for group, winners in {"release_a": classifiers, "release_b": classifiers, "release_c": classifiers}.items():
        for index, winner in enumerate(winners):
            dataset_id = f"{group}_{index}"
            descriptors.append({"dataset_id": dataset_id, "source_group_id": group,
                                **{name: float(index) for name in META_FEATURE_COLUMNS}})
            for classifier in classifiers:
                rows.append({"dataset_id": dataset_id, "source_group_id": group, "classifier": classifier,
                             "roc_auc": .8 if classifier == winner else .6})
    examples = build_task_examples(pd.DataFrame(rows), pd.DataFrame(descriptors), classifiers=classifiers)
    _, _, coefficients = evaluate_by_source_group(examples, classifiers=classifiers, return_coefficients=True)
    assert len(coefficients) == 3 * len(classifiers) * len(META_FEATURE_COLUMNS)
    assert set(coefficients.candidate_classifier) == set(classifiers)
    assert coefficients.standardized_coefficient.notna().all()


def test_descriptor_associations_return_group_aware_contrasts():
    from survey_ml.meta_selection.analysis import descriptor_associations

    descriptors, performance, attributes = [], [], []
    for group_index, group in enumerate(("release_a", "release_b", "release_c")):
        for index in range(2):
            dataset_id = f"{group}_{index}"
            descriptors.append({"dataset_id": dataset_id, "source_group_id": group,
                                **{name: float(index + 1 + group_index / 10 + group_index * index / 100)
                                   for name in META_FEATURE_COLUMNS}})
            attributes.append({"dataset_id": dataset_id,
                               "target_family": "asthma" if index == 0 else "diabetes",
                               "predictor_count": 6 if index == 0 else 10})
            performance.extend([
                {"dataset_id": dataset_id, "source_group_id": group, "classifier": "logistic_regression", "roc_auc": .6},
                {"dataset_id": dataset_id, "source_group_id": group, "classifier": "random_forest_shallow",
                 "roc_auc": .5 + .06 * index + .01 * group_index + .005 * group_index * index},
            ])
    associations, differences = descriptor_associations(pd.DataFrame(performance), pd.DataFrame(descriptors),
                                                         pd.DataFrame(attributes), reference_classifier="logistic_regression",
                                                         bootstrap_replicates=100)
    assert len(associations) == len(META_FEATURE_COLUMNS)
    assert len(differences) == 6
    assert set(associations.candidate_classifier) == {"random_forest_shallow"}
    assert associations.source_groups.eq(3).all()


def test_quantile_ties_and_descriptors_are_invariant_to_row_order():
    from survey_ml.metafeatures.core import _discretize

    X = pd.DataFrame({"x": [1.] * 16 + [2.] * 4,
                      "z": [None, 3., 3., 4.] * 5})
    y = pd.Series([0] * 8 + [1] * 8 + [0, 1, 0, 1])
    types = {"x": "continuous", "z": "continuous"}
    shuffled = X.sample(frac=1, random_state=19)
    codes = _discretize(X.x, "continuous", 10)
    assert codes[X.x == 1].nunique() == 1
    pd.testing.assert_series_equal(codes, _discretize(shuffled.x, "continuous", 10).reindex(X.index))
    assert calculate(X, y, types) == pytest.approx(calculate(shuffled, y.loc[shuffled.index], types))


@pytest.mark.parametrize("values, expected_categories", [([7., None, 7.], 2), ([None, None], 1), ([7., 7.], 1)])
def test_constant_continuous_missingness_is_preserved(values, expected_categories):
    from survey_ml.metafeatures.core import _discretize

    values = pd.Series(values, dtype="Float64")
    encoded = _discretize(values, "continuous", 10)
    assert encoded.nunique() == expected_categories
    assert encoded.eq("__MISSING__").equals(values.isna().astype("boolean"))


def test_missing_category_does_not_collide_with_literal_value():
    from survey_ml.metafeatures.core import _discretize

    encoded = _discretize(pd.Series(["__MISSING__", None]), "nominal", 10)
    assert encoded.nunique() == 2


def _grouped_task():
    task = _task()
    task.groups = pd.Series(index=task.X.index, dtype="string", name="group_id")
    # Pair observations only within their existing split and target class.
    for partition in ("train", "test"):
        for label in (0, 1):
            ids = task.X.index[(task.splits == partition) & (task.y == label)]
            task.groups.loc[ids] = [f"{partition}-{label}-{i // 2}" for i in range(len(ids))]
    return task.validate()


def test_benchmark_preserves_groups_and_records_exact_training_folds():
    task = _grouped_task()
    scores, features, assignments = benchmark_task(task, folds=3, seed=7, return_assignments=True)
    assert set(assignments.splitter) == {"StratifiedGroupKFold"}
    assert assignments.groupby("group_id").validation_fold.nunique().max() == 1
    assert set(assignments.observation_id) == set(task.X.index[task.splits == "train"])
    assert not set(assignments.observation_id) & set(task.X.index[task.splits == "test"])
    assert len(assignments) == assignments.observation_id.nunique()
    for fold in (1, 2, 3):
        validation_ids = assignments.loc[assignments.validation_fold == fold, "observation_id"]
        assert set(task.y.loc[validation_ids]) == {0, 1}
        assert features.loc[features.fold == fold, "validation_rows"].item() == len(validation_ids)
        assert set(scores.loc[scores.fold == fold, "validation_rows"]) == {len(validation_ids)}
    # Reproducibility without fitting a second set of models.
    from survey_ml.benchmarking.core import _fold_plan
    X, y = task.partition("train")
    _, repeated = _fold_plan(task, X, y, 3, 7)
    pd.testing.assert_frame_equal(assignments, repeated)


def test_infeasible_groups_fail_before_fitting(monkeypatch):
    from survey_ml.benchmarking import BenchmarkError
    import survey_ml.benchmarking.core as core

    task = _grouped_task()
    train_ids = task.X.index[task.splits == "train"]
    task.groups.loc[train_ids] = task.y.loc[train_ids].map({0: "class0", 1: "class1"})
    monkeypatch.setattr(core, "_estimator", lambda *args: pytest.fail("Must validate folds before fitting"))
    with pytest.raises(BenchmarkError, match="distinct training groups"):
        benchmark_task(task, folds=3)


def _meta_tables():
    descriptors = pd.DataFrame([{"dataset_id": "a", "source_group_id": "a", "fold": fold,
                                 **{name: 0.1 for name in META_FEATURE_COLUMNS}} for fold in (1, 2)])
    performance = pd.DataFrame([{"dataset_id": "a", "source_group_id": "a", "fold": fold,
                                "classifier": name, "roc_auc": score}
                               for fold in (1, 2)
                               for name, score in (("random_forest", .8), ("gaussian_nb", .7))])
    return performance, descriptors


@pytest.mark.parametrize("problem", ["missing_scores", "missing_descriptors", "duplicate_score", "duplicate_descriptor",
                                    "missing_key", "missing_classifier", "nan_score", "infinite_score", "out_of_range",
                                    "infinite_feature", "source_group"])
def test_meta_examples_reject_incomplete_or_invalid_records(problem):
    from survey_ml.meta_selection import MetaSelectionError

    p, d = _meta_tables()
    if problem == "missing_scores":
        p = p[p.fold == 1]
    elif problem == "missing_descriptors":
        d = d[d.fold == 1]
    elif problem == "duplicate_score":
        p = pd.concat([p, p.iloc[:1]])
    elif problem == "duplicate_descriptor":
        d = pd.concat([d, d.iloc[:1]])
    elif problem == "missing_key":
        d.loc[0, "dataset_id"] = None
    elif problem == "missing_classifier":
        p = p.iloc[1:]
    elif problem in ("nan_score", "infinite_score", "out_of_range"):
        p.loc[0, "roc_auc"] = {"nan_score": np.nan, "infinite_score": np.inf, "out_of_range": 1.5}[problem]
    elif problem == "infinite_feature":
        d.loc[0, META_FEATURE_COLUMNS[0]] = np.inf
    else:
        p.loc[0, "source_group_id"] = "other"
    with pytest.raises(MetaSelectionError):
        build_examples(p, d)


def test_ties_and_single_winner_are_explicit_selector_limitations():
    from survey_ml.meta_selection.core import SelectorUnavailable

    p, d = _meta_tables()
    examples = build_examples(p, d)
    assert len(examples) == len(d)
    with pytest.raises(SelectorUnavailable, match="each base classifier"):
        fit_logistic_selector(examples)
    p.loc[0, "roc_auc"] = .7
    with pytest.raises(SelectorUnavailable, match="tie"):
        build_examples(p, d)


def test_prototype_cli_and_api_preserve_inputs_and_record_reproducibility(tmp_path):
    import json
    import subprocess
    import sys
    from survey_ml.classification.storage import save_task
    from survey_ml.ingestion.io import sha256
    from survey_ml.prototype import rerun_selector, run

    task = _grouped_task()
    bundle = save_task(task, tmp_path / task.dataset_id)
    before = {path.name: sha256(path) for path in bundle.iterdir()}
    first = tmp_path / "run_a"
    report = run([bundle], first, folds=3, seed=7)
    second = tmp_path / "run_b"
    process = subprocess.run([sys.executable, "-m", "survey_ml", "run-prototype", "--task-dir", str(bundle),
                              "--output-dir", str(second), "--folds", "3", "--seed", "7"],
                             cwd=tmp_path, capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    assert report["schema_version"] == 3
    assert report["configuration"]["tasks"][task.dataset_id]["positive_label"] == 1
    assert report["inputs"][0]["files"] == before
    assert report["inputs"][0]["source_group_id"] == task.metadata["source_group_id"]
    assert {path.name: sha256(path) for path in bundle.iterdir()} == before
    assert set(report["dependencies"]) >= {"pandas", "numpy", "scikit-learn", "pyarrow"}
    assert report["installed_distributions"] and report["source_sha256"]
    assert isinstance(report["git_dirty"], bool)
    assert report["configuration"]["metafeatures"]["implementation"] == "observed_quantiles_v2"
    assert report["configuration"]["tasks"][task.dataset_id]["estimators"]["random_forest"]["n_estimators"] == 200
    for name in report["files"]:
        assert sha256(first / name) == report["files"][name]
        pd.testing.assert_frame_equal(pd.read_parquet(first / name), pd.read_parquet(second / name))
    assert json.loads((second / "metadata.json").read_text())["git_revision"] == report["git_revision"]
    selector = tmp_path / "balanced_selector"
    selector_report = rerun_selector(first, selector, selection_metric="balanced_accuracy")
    assert selector_report["artifact"] == "selector_rerun"
    assert selector_report["selection_metric"] == "balanced_accuracy"
    assert selector_report["source_inputs"]["fold_performance.parquet"] == report["files"]["fold_performance.parquet"]
    assert len(pd.read_parquet(selector / "meta_examples.parquet")) == 3
    with pytest.raises(ValueError, match="already exists"):
        run([bundle], first, folds=3)


def test_prototype_does_not_hide_invalid_meta_records(tmp_path, monkeypatch):
    import survey_ml.prototype as prototype
    from survey_ml.classification.storage import save_task
    from survey_ml.meta_selection import MetaSelectionError

    bundle = save_task(_task(), tmp_path / "task")
    p, d = _meta_tables()
    monkeypatch.setattr(prototype, "benchmark_task", lambda *a, **kw: (p[p.fold == 1], d, pd.DataFrame()))
    monkeypatch.setattr(prototype, "evaluate_test", lambda *a, **kw: {})
    with pytest.raises(MetaSelectionError, match="match exactly"):
        prototype.run([bundle], tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("labels", [(0, 1), (1, 2), (-7, 4)])
def test_probability_metrics_follow_encoded_positive_class_in_both_paths(labels):
    from copy import deepcopy
    from sklearn.metrics import average_precision_score, roc_auc_score
    from survey_ml.benchmarking import evaluate_test
    from survey_ml.benchmarking.core import _estimator

    task = _task()
    relabelled = deepcopy(task)
    relabelled.y = task.y.map({0: labels[0], 1: labels[1]})
    relabelled.metadata["definition"]["target"]["mapping"] = {"1": labels[1], "2": labels[0]}
    relabelled.validate()
    scores, _, assignments = benchmark_task(relabelled, folds=2, seed=7, return_assignments=True)
    assert set(scores.positive_label) == {labels[1]}
    for name in ("random_forest", "gaussian_nb"):
        # Independent check against an equivalent task encoded 0/1.
        train_X, train_y = task.partition("train")
        test_X, test_y = task.partition("test")
        model = _estimator(name, train_X, task.feature_types, 7).fit(train_X, train_y)
        probabilities = model.predict_proba(test_X)[:, list(model.classes_).index(1)]
        actual = evaluate_test(relabelled, name, seed=7)
        assert actual["positive_label"] == labels[1]
        assert actual["average_precision"] == pytest.approx(average_precision_score(test_y, probabilities))
        assert actual["roc_auc"] == pytest.approx(roc_auc_score(test_y, probabilities))
        for fold in (1, 2):
            fit_ids = assignments.loc[assignments.validation_fold != fold, "observation_id"]
            validation_ids = assignments.loc[assignments.validation_fold == fold, "observation_id"]
            model = _estimator(name, train_X, task.feature_types, 7 + fold).fit(task.X.loc[fit_ids], task.y.loc[fit_ids])
            probabilities = model.predict_proba(task.X.loc[validation_ids])[:, list(model.classes_).index(1)]
            row = scores[(scores.classifier == name) & (scores.fold == fold)].iloc[0]
            assert row.average_precision == pytest.approx(average_precision_score(task.y.loc[validation_ids], probabilities))
            assert row.roc_auc == pytest.approx(roc_auc_score(task.y.loc[validation_ids], probabilities))


@pytest.mark.parametrize("kind", ["continous", "unknown", "identifier", "survey_weight", "temporal", None, []])
def test_invalid_feature_types_fail_in_descriptors_and_benchmarking(kind):
    from survey_ml.metafeatures import MetaFeatureError
    from survey_ml.benchmarking import evaluate_test

    task = _task()
    task.feature_types["measure"] = kind
    with pytest.raises(MetaFeatureError, match="Unsupported or unresolved"):
        calculate(task.X, task.y, task.feature_types)
    # Test the shared preprocessing guard directly, without task validation
    # masking the same defect in a lower-level entry point.
    from survey_ml.benchmarking.core import _preprocessor
    with pytest.raises(MetaFeatureError, match="Unsupported or unresolved"):
        _preprocessor(task.X, task.feature_types, scale=False)


@pytest.mark.parametrize("dtype", ["string", "string[pyarrow]", "category"])
def test_matching_source_groups_accept_equivalent_string_storage(dtype):
    p, d = _meta_tables()
    expected = build_examples(p, d)
    d["source_group_id"] = d.source_group_id.astype(dtype)
    actual = build_examples(p, d)
    pd.testing.assert_series_equal(actual.winner, expected.winner)
    assert len(actual) == len(d)
    # Reversing the storage asymmetry must also work.
    p["source_group_id"] = p.source_group_id.astype(dtype)
    d["source_group_id"] = d.source_group_id.astype(object)
    assert len(build_examples(p, d)) == len(d)


@pytest.mark.parametrize("value", [None, "other", 1])
def test_source_group_normalization_still_rejects_missing_or_different_values(value):
    from survey_ml.meta_selection import MetaSelectionError

    p, d = _meta_tables()
    d["source_group_id"] = d.source_group_id.astype("string")
    p.loc[0, "source_group_id"] = value
    with pytest.raises(MetaSelectionError, match="source groups disagree"):
        build_examples(p, d)
