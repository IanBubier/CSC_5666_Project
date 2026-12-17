"""Leakage-safe baseline benchmarking for ClassificationTask objects."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, brier_score_loss, log_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

from survey_ml.metafeatures import calculate
from survey_ml.metafeatures.core import validate_feature_types


class BenchmarkError(ValueError):
    """The requested benchmark cannot be run safely."""


NUMERIC_TYPES = {"continuous", "discrete", "ordinal"}


def _preprocessor(X: pd.DataFrame, feature_types: dict[str, str], *, scale: bool):
    validate_feature_types(X, feature_types)
    numeric = [name for name in X if feature_types[name] in NUMERIC_TYPES]
    categorical = [name for name in X if name not in numeric]
    transformers = []
    if numeric:
        numeric_steps = [("impute", SimpleImputer(strategy="median"))]
        if scale:
            numeric_steps.append(("scale", StandardScaler()))
        transformers.append(("numeric", Pipeline(numeric_steps), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical))
    return ColumnTransformer(transformers, sparse_threshold=0.0)


def _interaction_preprocessor(X: pd.DataFrame, feature_types: dict[str, str]):
    """Fold-local preprocessing that keeps encoded features sparse for interactions."""
    validate_feature_types(X, feature_types)
    numeric = [name for name in X if feature_types[name] in NUMERIC_TYPES]
    categorical = [name for name in X if name not in numeric]
    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]), categorical))
    return ColumnTransformer(transformers, sparse_threshold=1.0)


def _estimator(name: str, X: pd.DataFrame, feature_types: dict[str, str], seed: int):
    if name == "random_forest":
        return Pipeline([
            ("preprocess", _preprocessor(X, feature_types, scale=False)),
            ("model", RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=seed, n_jobs=1)),
        ])
    if name == "gaussian_nb":
        return Pipeline([
            ("preprocess", _preprocessor(X, feature_types, scale=True)),
            ("model", GaussianNB()),
        ])
    if name == "gaussian_nb_smoothed":
        return Pipeline([
            ("preprocess", _preprocessor(X, feature_types, scale=True)),
            ("model", GaussianNB(var_smoothing=1e-7)),
        ])
    if name == "logistic_regression":
        return Pipeline([
            ("preprocess", _preprocessor(X, feature_types, scale=True)),
            ("model", LogisticRegression(random_state=seed, max_iter=1000, class_weight="balanced")),
        ])
    if name == "logistic_regression_strong_l2":
        return Pipeline([
            ("preprocess", _preprocessor(X, feature_types, scale=True)),
            ("model", LogisticRegression(C=0.1, random_state=seed, max_iter=1000, class_weight="balanced")),
        ])
    if name == "logistic_regression_weak_l2":
        return Pipeline([
            ("preprocess", _preprocessor(X, feature_types, scale=True)),
            ("model", LogisticRegression(C=10.0, random_state=seed, max_iter=1000, class_weight="balanced")),
        ])
    if name == "logistic_regression_very_strong_l2":
        return Pipeline([
            ("preprocess", _preprocessor(X, feature_types, scale=True)),
            ("model", LogisticRegression(C=0.01, random_state=seed, max_iter=1000, class_weight="balanced")),
        ])
    if name == "logistic_regression_pairwise_interactions":
        return Pipeline([
            ("preprocess", _interaction_preprocessor(X, feature_types)),
            ("interactions", PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
            ("model", LogisticRegression(random_state=seed, max_iter=1000, class_weight="balanced")),
        ])
    if name == "random_forest_shallow":
        return Pipeline([
            ("preprocess", _preprocessor(X, feature_types, scale=False)),
            ("model", RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=5,
                                               class_weight="balanced", random_state=seed, n_jobs=1)),
        ])
    if name == "random_forest_depth6":
        return Pipeline([
            ("preprocess", _preprocessor(X, feature_types, scale=False)),
            ("model", RandomForestClassifier(n_estimators=200, max_depth=6,
                                               class_weight="balanced", random_state=seed, n_jobs=1)),
        ])
    if name == "random_forest_leaf5":
        return Pipeline([
            ("preprocess", _preprocessor(X, feature_types, scale=False)),
            ("model", RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                               class_weight="balanced", random_state=seed, n_jobs=1)),
        ])
    if name == "xgboost_shallow":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise BenchmarkError("xgboost_shallow requires the optional models dependency") from exc
        return Pipeline([
            ("preprocess", _preprocessor(X, feature_types, scale=False)),
            ("model", XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                     subsample=0.8, colsample_bytree=0.8, objective="binary:logistic",
                                     eval_metric="logloss", random_state=seed, n_jobs=1)),
        ])
    raise BenchmarkError(f"Unknown classifier: {name}")


def _require_binary(y):
    if y.isna().any() or y.nunique() != 2:
        raise BenchmarkError("Prototype benchmarking requires exactly two nonmissing target classes")


def _binary_metrics(estimator, X, y):
    """Use the larger encoded class consistently for probability-based metrics."""
    _require_binary(y)
    classes = estimator.classes_
    if len(classes) != 2 or set(classes) != set(y.unique()):
        raise BenchmarkError("Evaluation target classes differ from fitted classifier classes")
    positive = classes[1]
    probabilities = estimator.predict_proba(X)[:, 1]
    binary_target = y.eq(positive)
    return {
        "positive_label": positive.item() if isinstance(positive, np.generic) else positive,
        "roc_auc": roc_auc_score(binary_target, probabilities),
        "average_precision": average_precision_score(binary_target, probabilities),
        "balanced_accuracy": balanced_accuracy_score(y, estimator.predict(X)),
    }


def _fold_plan(task, X, y, folds, seed):
    """Validate all folds before fitting; retain one validation-fold ID per row."""
    if type(folds) is not int or folds < 2 or y.value_counts().min() < folds:
        raise BenchmarkError("Each training class needs at least the requested number of folds")
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1 - folds:
        raise BenchmarkError("Seed must be an integer allowing valid seed + fold values")
    groups = task.groups.loc[X.index] if task.groups is not None else None
    grouped = groups is not None and groups.duplicated().any()
    if grouped:
        if any(groups.loc[y == label].nunique() < folds for label in y.unique()):
            raise BenchmarkError("Each class needs at least folds distinct training groups; reduce folds or revise the task")
        splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
        plan = list(splitter.split(X, y, groups))
    else:
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        plan = list(splitter.split(X, y))
    validation_fold = np.zeros(len(X), dtype=int)
    classes = set(y.unique())
    for fold, (fit, validation) in enumerate(plan, start=1):
        if set(y.iloc[fit]) != classes or set(y.iloc[validation]) != classes:
            raise BenchmarkError("A cross-validation fold lacks a class; reduce folds or revise grouping (no ungrouped fallback)")
        if np.intersect1d(fit, validation).size or validation_fold[validation].any():
            raise BenchmarkError("Cross-validation observations overlap")
        if groups is not None and set(groups.iloc[fit]) & set(groups.iloc[validation]):
            raise BenchmarkError("A respondent group crosses cross-validation partitions")
        validation_fold[validation] = fold
    if not validation_fold.all():
        raise BenchmarkError("Cross-validation does not cover all training observations")
    assignments = pd.DataFrame({
        "dataset_id": task.dataset_id,
        "source_group_id": task.metadata["source_group_id"],
        "observation_id": X.index,
        "validation_fold": validation_fold,
        "splitter": type(splitter).__name__,
    })
    if groups is not None:
        assignments["group_id"] = groups.to_numpy()
    return plan, assignments


def benchmark_task(task, *, folds: int = 5, seed: int = 42,
                   classifiers: tuple[str, ...] = ("random_forest", "gaussian_nb"),
                   calculate_metafeatures: bool = True, return_assignments: bool = False):
    """Cross-validate RF and GaussianNB inside a task's saved training partition.

    Returns performance and descriptor DataFrames. With return_assignments=True,
    returns a third DataFrame recording each training observation's validation
    fold; its complement is the fitting set. Repeated groups stay together.
    No saved test observations are used in fitting, scoring or descriptors.
    """
    X, y = task.partition("train")
    _require_binary(y)
    validate_feature_types(X, task.feature_types)
    plan, assignments = _fold_plan(task, X, y, folds, seed)
    if not classifiers or len(set(classifiers)) != len(classifiers):
        raise BenchmarkError("Specify one or more distinct classifiers")
    performances, descriptors = [], []
    for fold, (fit_positions, validation_positions) in enumerate(plan, start=1):
        X_fit, X_validation = X.iloc[fit_positions], X.iloc[validation_positions]
        y_fit, y_validation = y.iloc[fit_positions], y.iloc[validation_positions]
        if calculate_metafeatures:
            meta = calculate(X_fit, y_fit, task.feature_types)
            descriptors.append({"dataset_id": task.dataset_id, "source_group_id": task.metadata["definition"]["source"]["source_group_id"],
                                "fold": fold, "training_rows": len(X_fit), "validation_rows": len(X_validation), **meta})
        for name in classifiers:
            estimator = _estimator(name, X_fit, task.feature_types, seed + fold)
            estimator.fit(X_fit, y_fit)
            performances.append({"dataset_id": task.dataset_id, "source_group_id": task.metadata["definition"]["source"]["source_group_id"],
                                 "fold": fold, "classifier": name, **_binary_metrics(estimator, X_validation, y_validation),
                                 "validation_rows": len(X_validation)})
    result = (pd.DataFrame(performances), pd.DataFrame(descriptors))
    return (*result, assignments) if return_assignments else result


def evaluate_test(task, classifier: str, *, seed: int = 42) -> dict:
    """Fit once on all saved training data and evaluate one pre-specified classifier."""
    X_train, y_train = task.partition("train")
    X_test, y_test = task.partition("test")
    _require_binary(y_train)
    _require_binary(y_test)
    estimator = _estimator(classifier, X_train, task.feature_types, seed)
    estimator.fit(X_train, y_train)
    return {"dataset_id": task.dataset_id, "classifier": classifier, "test_rows": len(X_test),
            **_binary_metrics(estimator, X_test, y_test)}


def evaluate_test_calibration(task, classifier: str, *, seed: int = 42) -> dict:
    """Evaluate probability quality on the untouched saved test partition.

    Individual respondent probabilities are intentionally not returned or saved.
    Brier score and log loss are proper scoring rules; lower values are better.
    """
    X_train, y_train = task.partition("train")
    X_test, y_test = task.partition("test")
    _require_binary(y_train)
    _require_binary(y_test)
    estimator = _estimator(classifier, X_train, task.feature_types, seed)
    estimator.fit(X_train, y_train)
    probabilities = estimator.predict_proba(X_test)[:, 1]
    positive = estimator.classes_[1]
    binary_target = y_test.eq(positive).to_numpy(dtype=int)
    return {
        "dataset_id": task.dataset_id,
        "classifier": classifier,
        "test_rows": len(X_test),
        "positive_prevalence": float(binary_target.mean()),
        "brier_score": brier_score_loss(binary_target, probabilities),
        "log_loss": log_loss(binary_target, probabilities, labels=[0, 1]),
        "extreme_probability_rate": float(((probabilities <= 0.01) | (probabilities >= 0.99)).mean()),
    }


def _balanced_accuracy_threshold(y, probabilities, positive_label):
    """Choose a finite probability threshold maximizing balanced accuracy.

    The scores must come from observations separate from those on which the
    resulting threshold is evaluated. Ties favor a threshold nearest 0.5 so the
    choice is deterministic without looking at later validation or test data.
    """
    target = y.eq(positive_label).to_numpy()
    if target.min() == target.max():
        raise BenchmarkError("Threshold selection needs both target classes")
    false_positive_rate, true_positive_rate, thresholds = roc_curve(target, probabilities)
    finite = np.isfinite(thresholds)
    values = true_positive_rate[finite] - false_positive_rate[finite]
    candidates = thresholds[finite]
    best = values.max()
    tied = candidates[np.isclose(values, best)]
    return float(tied[np.argmin(np.abs(tied - 0.5))])


def thresholded_balanced_accuracy(task, classifier: str, *, folds: int = 5, seed: int = 42):
    """Cross-fit a balanced-accuracy threshold and evaluate it on saved test data.

    Each validation-fold threshold is selected from out-of-fold probabilities in
    the *other* folds. The final saved-test threshold uses all training OOF
    probabilities; its test score is descriptive and never feeds threshold
    selection. Returned individual probabilities are intentionally not persisted.
    """
    X_train, y_train = task.partition("train")
    X_test, y_test = task.partition("test")
    _require_binary(y_train)
    _require_binary(y_test)
    validate_feature_types(X_train, task.feature_types)
    plan, _ = _fold_plan(task, X_train, y_train, folds, seed)
    records = []
    for fold, (fit_positions, validation_positions) in enumerate(plan, start=1):
        X_fit, X_validation = X_train.iloc[fit_positions], X_train.iloc[validation_positions]
        y_fit, y_validation = y_train.iloc[fit_positions], y_train.iloc[validation_positions]
        estimator = _estimator(classifier, X_fit, task.feature_types, seed + fold)
        estimator.fit(X_fit, y_fit)
        positive_label = estimator.classes_[1]
        if set(estimator.classes_) != set(y_train.unique()):
            raise BenchmarkError("Cross-validation target classes differ from fitted classifier classes")
        for observation_id, label, probability in zip(X_validation.index, y_validation, estimator.predict_proba(X_validation)[:, 1]):
            records.append({"observation_id": observation_id, "fold": fold, "label": label,
                            "positive_label": positive_label, "probability": probability})
    oof = pd.DataFrame(records).set_index("observation_id").loc[X_train.index]
    if oof.index.duplicated().any() or len(oof) != len(X_train):
        raise BenchmarkError("Cross-validation did not produce exactly one probability per training observation")
    if oof.positive_label.nunique() != 1:
        raise BenchmarkError("Cross-validation folds disagree about the positive label")
    positive_label = oof.positive_label.iloc[0]
    negative_label = next(label for label in y_train.unique() if label != positive_label)
    fold_rows = []
    for fold in range(1, folds + 1):
        validation = oof.loc[oof.fold.eq(fold)]
        fitting = oof.loc[~oof.fold.eq(fold)]
        threshold = _balanced_accuracy_threshold(fitting.label, fitting.probability, positive_label)
        prediction = pd.Series(np.where(validation.probability >= threshold, positive_label, negative_label),
                               index=validation.index)
        default_prediction = pd.Series(np.where(validation.probability >= 0.5, positive_label, negative_label),
                                       index=validation.index)
        fold_rows.append({"dataset_id": task.dataset_id, "source_group_id": task.metadata["source_group_id"],
                          "classifier": classifier, "fold": fold, "threshold": threshold,
                          "validation_rows": len(validation),
                          "balanced_accuracy": balanced_accuracy_score(validation.label, prediction),
                          "default_threshold_balanced_accuracy": balanced_accuracy_score(validation.label, default_prediction)})
    final_threshold = _balanced_accuracy_threshold(oof.label, oof.probability, positive_label)
    final_model = _estimator(classifier, X_train, task.feature_types, seed)
    final_model.fit(X_train, y_train)
    probabilities = final_model.predict_proba(X_test)[:, 1]
    prediction = pd.Series(np.where(probabilities >= final_threshold, positive_label, negative_label), index=y_test.index)
    default_prediction = pd.Series(np.where(probabilities >= 0.5, positive_label, negative_label), index=y_test.index)
    result = _binary_metrics(final_model, X_test, y_test)
    result.update({"dataset_id": task.dataset_id, "classifier": classifier, "test_rows": len(X_test),
                   "threshold": final_threshold,
                   "default_threshold_balanced_accuracy": result["balanced_accuracy"],
                   "balanced_accuracy": balanced_accuracy_score(y_test, prediction),
                   "default_threshold_recomputed_balanced_accuracy": balanced_accuracy_score(y_test, default_prediction)})
    return pd.DataFrame(fold_rows), result
