"""Leakage-safe baseline benchmarking for ClassificationTask objects."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.utils.validation import check_is_fitted

from survey_ml.metafeatures import calculate
from survey_ml.metafeatures.core import validate_feature_types


class BenchmarkError(ValueError):
    """The requested benchmark cannot be run safely."""


NUMERIC_TYPES = {"continuous", "discrete", "ordinal"}
CLASSIFIERS = ("random_forest", "gaussian_nb", "xgboost", "svm", "svm_l1", "svm_l2")
SCALED_CLASSIFIERS = ("gaussian_nb", "svm", "svm_l1", "svm_l2")


def validate_classifiers(classifiers):
    """Require an explicit, nonempty candidate set without duplicates."""
    if isinstance(classifiers, str):
        raise BenchmarkError("Classifiers must be a sequence of classifier names")
    names = tuple(classifiers)
    if not names or any(name not in CLASSIFIERS for name in names) or len(set(names)) != len(names):
        raise BenchmarkError(f"Choose distinct classifiers from: {', '.join(CLASSIFIERS)}")
    return names


class _LabelEncodedClassifier(ClassifierMixin, BaseEstimator):
    """Adapt XGBoost's contiguous labels while preserving task label semantics."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        self.encoder_ = LabelEncoder().fit(y)
        self.classes_ = self.encoder_.classes_
        self.estimator_ = clone(self.estimator).fit(X, self.encoder_.transform(y))
        return self

    def predict(self, X):
        check_is_fitted(self, "estimator_")
        return self.encoder_.inverse_transform(self.estimator_.predict(X).astype(int))

    def predict_proba(self, X):
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict_proba(X)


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
    if name == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise BenchmarkError("XGBoost is unavailable; install project dependencies with pip install -e '.[dev]'") from exc
        model = _LabelEncodedClassifier(XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            objective="binary:logistic", eval_metric="logloss", tree_method="hist",
            reg_alpha=0.0, reg_lambda=1.0, random_state=seed, n_jobs=1,
        ))
    elif name == "svm":
        model = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", random_state=seed)
    elif name in ("svm_l1", "svm_l2"):
        model = LinearSVC(penalty="l1" if name == "svm_l1" else "l2", C=1.0,
                          loss="squared_hinge", dual=False, class_weight="balanced",
                          max_iter=10000, random_state=seed)
    else:
        raise BenchmarkError(f"Unknown classifier: {name}")
    return Pipeline([
        ("preprocess", _preprocessor(X, feature_types, scale=name in SCALED_CLASSIFIERS)),
        ("model", model),
    ])


def _require_binary(y):
    if y.isna().any() or y.nunique() != 2:
        raise BenchmarkError("Prototype benchmarking requires exactly two nonmissing target classes")


def _binary_metrics(estimator, X, y):
    """Use the larger encoded class for probabilities or SVM decision scores."""
    _require_binary(y)
    classes = estimator.classes_
    if len(classes) != 2 or set(classes) != set(y.unique()):
        raise BenchmarkError("Evaluation target classes differ from fitted classifier classes")
    positive = classes[1]
    scores = (estimator.predict_proba(X)[:, 1] if hasattr(estimator, "predict_proba")
              else estimator.decision_function(X))
    binary_target = y.eq(positive)
    return {
        "positive_label": positive.item() if isinstance(positive, np.generic) else positive,
        "roc_auc": roc_auc_score(binary_target, scores),
        "average_precision": average_precision_score(binary_target, scores),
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


def benchmark_task(task, *, folds: int = 5, seed: int = 42, return_assignments: bool = False,
                   classifiers=CLASSIFIERS):
    """Cross-validate the configured classifiers inside the saved training partition.

    Returns performance and descriptor DataFrames. With return_assignments=True,
    returns a third DataFrame recording each training observation's validation
    fold; its complement is the fitting set. Repeated groups stay together.
    No saved test observations are used in fitting, scoring or descriptors.
    """
    classifiers = validate_classifiers(classifiers)
    X, y = task.partition("train")
    _require_binary(y)
    validate_feature_types(X, task.feature_types)
    plan, assignments = _fold_plan(task, X, y, folds, seed)
    performances, descriptors = [], []
    for fold, (fit_positions, validation_positions) in enumerate(plan, start=1):
        X_fit, X_validation = X.iloc[fit_positions], X.iloc[validation_positions]
        y_fit, y_validation = y.iloc[fit_positions], y.iloc[validation_positions]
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
