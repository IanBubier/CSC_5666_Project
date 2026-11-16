"""Leakage-safe baseline benchmarking for ClassificationTask objects."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from survey_ml.metafeatures import calculate


class BenchmarkError(ValueError):
    """The requested benchmark cannot be run safely."""


NUMERIC_TYPES = {"continuous", "discrete", "ordinal"}


def _preprocessor(X: pd.DataFrame, feature_types: dict[str, str], *, scale: bool):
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
    raise BenchmarkError(f"Unknown classifier: {name}")


def benchmark_task(task, *, folds: int = 5, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cross-validate RF and GaussianNB inside a task's saved training partition.

    Returns one fold-level row per classifier plus one descriptor row per fold.
    No saved test observations are accessed.
    """
    X, y = task.partition("train")
    if type(folds) is not int or folds < 2 or y.value_counts().min() < folds:
        raise BenchmarkError("Each training class needs at least the requested number of folds")
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    performances, descriptors = [], []
    for fold, (fit_positions, validation_positions) in enumerate(splitter.split(X, y), start=1):
        X_fit, X_validation = X.iloc[fit_positions], X.iloc[validation_positions]
        y_fit, y_validation = y.iloc[fit_positions], y.iloc[validation_positions]
        meta = calculate(X_fit, y_fit, task.feature_types)
        descriptors.append({"dataset_id": task.dataset_id, "source_group_id": task.metadata["definition"]["source"]["source_group_id"],
                            "fold": fold, "training_rows": len(X_fit), "validation_rows": len(X_validation), **meta})
        for name in ("random_forest", "gaussian_nb"):
            estimator = _estimator(name, X_fit, task.feature_types, seed + fold)
            estimator.fit(X_fit, y_fit)
            probabilities = estimator.predict_proba(X_validation)[:, 1]
            predictions = estimator.predict(X_validation)
            performances.append({"dataset_id": task.dataset_id, "source_group_id": task.metadata["definition"]["source"]["source_group_id"],
                                 "fold": fold, "classifier": name, "roc_auc": roc_auc_score(y_validation, probabilities),
                                 "average_precision": average_precision_score(y_validation, probabilities),
                                 "balanced_accuracy": balanced_accuracy_score(y_validation, predictions),
                                 "validation_rows": len(X_validation)})
    return pd.DataFrame(performances), pd.DataFrame(descriptors)


def evaluate_test(task, classifier: str, *, seed: int = 42) -> dict:
    """Fit once on all saved training data and evaluate one pre-specified classifier."""
    X_train, y_train = task.partition("train")
    X_test, y_test = task.partition("test")
    estimator = _estimator(classifier, X_train, task.feature_types, seed)
    estimator.fit(X_train, y_train)
    probabilities = estimator.predict_proba(X_test)[:, 1]
    predictions = estimator.predict(X_test)
    return {"dataset_id": task.dataset_id, "classifier": classifier, "test_rows": len(X_test),
            "roc_auc": roc_auc_score(y_test, probabilities), "average_precision": average_precision_score(y_test, probabilities),
            "balanced_accuracy": balanced_accuracy_score(y_test, predictions)}
