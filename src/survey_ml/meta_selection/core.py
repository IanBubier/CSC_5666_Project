"""Prototype logistic selector over benchmark/meta-feature records."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class MetaSelectionError(ValueError):
    """Meta-selection records cannot support the requested prototype."""


META_FEATURE_COLUMNS = (
    "mean_feature_target_mi_bits", "max_feature_target_mi_bits",
    "mean_pairwise_feature_mi_bits", "mean_conditional_feature_mi_given_target_bits",
    "mean_conditional_feature_target_mi_bits", "target_entropy_bits",
    "mean_feature_entropy_bits", "mean_class_conditional_js_divergence_bits",
)


def build_examples(performance: pd.DataFrame, descriptors: pd.DataFrame) -> pd.DataFrame:
    """Label each task/fold with the ROC-AUC-winning base classifier.

    Exact ties are rejected: assigning a winner would fabricate a training label.
    """
    required = {"dataset_id", "fold", "classifier", "roc_auc"}
    if not required.issubset(performance):
        raise MetaSelectionError("Performance rows lack a classifier ROC-AUC result")
    expected = {"random_forest", "gaussian_nb"}
    rows = []
    for (dataset_id, fold), group in performance.groupby(["dataset_id", "fold"], sort=True):
        values = group.set_index("classifier")["roc_auc"]
        if set(values.index) != expected:
            raise MetaSelectionError("Every task/fold requires exactly Random Forest and GaussianNB")
        if values["random_forest"] == values["gaussian_nb"]:
            raise MetaSelectionError(f"ROC-AUC tie for {dataset_id} fold {fold}; no winner label is defined")
        rows.append({"dataset_id": dataset_id, "fold": fold,
                     "winner": "random_forest" if values["random_forest"] > values["gaussian_nb"] else "gaussian_nb",
                     "roc_auc_difference_random_forest_minus_gaussian_nb": values["random_forest"] - values["gaussian_nb"]})
    examples = descriptors.merge(pd.DataFrame(rows), on=["dataset_id", "fold"], validate="one_to_one")
    if examples[list(META_FEATURE_COLUMNS)].isna().any().any():
        raise MetaSelectionError("Meta-feature rows contain undefined values")
    return examples


def fit_logistic_selector(examples: pd.DataFrame) -> tuple[Pipeline, pd.DataFrame]:
    """Fit the requested regularized logistic prototype and annotate in-sample output.

    Fold-level records from the same source are correlated. Predictions returned
    here demonstrate wiring only and are explicitly not a generalization estimate.
    """
    if not set(META_FEATURE_COLUMNS).issubset(examples) or "winner" not in examples:
        raise MetaSelectionError("Examples lack required meta-features or winner labels")
    if examples["winner"].nunique() != 2:
        raise MetaSelectionError("Logistic selector needs examples where each base classifier wins at least once")
    model = Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(random_state=42, max_iter=1000, class_weight="balanced")),
    ])
    X = examples.loc[:, META_FEATURE_COLUMNS]
    model.fit(X, examples["winner"])
    output = examples.copy()
    output["selector_prediction_in_sample"] = model.predict(X)
    output["selector_probability_random_forest_in_sample"] = model.predict_proba(X)[:, list(model.classes_).index("random_forest")]
    return model, output
