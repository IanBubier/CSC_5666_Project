"""Prototype logistic selector over benchmark/meta-feature records."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class MetaSelectionError(ValueError):
    """Meta-selection records cannot support the requested prototype."""


class SelectorUnavailable(MetaSelectionError):
    """Valid records cannot provide the two winner classes needed by the selector."""


META_FEATURE_COLUMNS = (
    "mean_feature_target_mi_bits", "max_feature_target_mi_bits",
    "mean_pairwise_feature_mi_bits", "mean_conditional_feature_mi_given_target_bits",
    "mean_conditional_feature_target_mi_bits", "target_entropy_bits",
    "mean_feature_entropy_bits", "mean_class_conditional_js_divergence_bits",
)
SELECTION_METRICS = ("roc_auc", "balanced_accuracy")


def build_examples(performance: pd.DataFrame, descriptors: pd.DataFrame, *, selection_metric: str = "roc_auc") -> pd.DataFrame:
    """Label each task/fold with the selected-metric-winning base classifier.

    Exact ties are rejected: assigning a winner would fabricate a training label.
    """
    if selection_metric not in SELECTION_METRICS:
        raise MetaSelectionError(f"Unknown selection metric: {selection_metric}")
    keys = ["dataset_id", "fold"]
    required = {*keys, "classifier", selection_metric}
    if performance.empty or not required.issubset(performance):
        raise MetaSelectionError(f"Performance rows lack a classifier {selection_metric} result")
    if descriptors.empty or not {*keys, *META_FEATURE_COLUMNS}.issubset(descriptors):
        raise MetaSelectionError("Descriptor rows lack task/fold keys or required meta-features")
    if performance[keys + ["classifier"]].isna().any().any() or descriptors[keys].isna().any().any():
        raise MetaSelectionError("Task/fold/classifier keys must not be missing")
    if performance.duplicated(keys + ["classifier"]).any() or descriptors.duplicated(keys).any():
        raise MetaSelectionError("Duplicate performance or descriptor keys")
    performance_keys = pd.MultiIndex.from_frame(performance[keys].drop_duplicates())
    descriptor_keys = pd.MultiIndex.from_frame(descriptors[keys])
    if len(performance_keys.difference(descriptor_keys)) or len(descriptor_keys.difference(performance_keys)):
        raise MetaSelectionError("Performance and descriptor task/fold keys must match exactly; unmatched rows cannot be discarded")
    try:
        scores = performance[selection_metric].to_numpy(dtype=float)
        features = descriptors[list(META_FEATURE_COLUMNS)].to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise MetaSelectionError("Scores and meta-features must be numeric and finite") from exc
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise MetaSelectionError("ROC-AUC results must be finite and within [0, 1]")
    if not np.isfinite(features).all():
        raise MetaSelectionError("Meta-feature rows contain undefined or infinite values")
    performance = performance.copy()
    performance[selection_metric] = scores
    if "source_group_id" in performance:
        if "source_group_id" not in descriptors:
            raise MetaSelectionError("Descriptors lack source_group_id for provenance matching")
        joined = performance.merge(descriptors[keys + ["source_group_id"]], on=keys,
                                   validate="many_to_one", suffixes=("_score", "_descriptor"))
        if (joined[["source_group_id_score", "source_group_id_descriptor"]].isna().any().any()
                or not joined["source_group_id_score"].astype(object).eq(
                    joined["source_group_id_descriptor"].astype(object)).all()):
            raise MetaSelectionError("Performance and descriptor source groups disagree")
    expected = {"random_forest", "gaussian_nb"}
    # Validate every group before treating a tie as an expected selector limitation.
    if any(set(group["classifier"]) != expected for _, group in performance.groupby(keys)):
        raise MetaSelectionError("Every task/fold requires exactly Random Forest and GaussianNB")
    rows = []
    for (dataset_id, fold), group in performance.groupby(["dataset_id", "fold"], sort=True):
        values = group.set_index("classifier")[selection_metric]
        if set(values.index) != expected:
            raise MetaSelectionError("Every task/fold requires exactly Random Forest and GaussianNB")
        if values["random_forest"] == values["gaussian_nb"]:
            raise SelectorUnavailable(f"{selection_metric} tie for {dataset_id} fold {fold}; no winner label is defined")
        rows.append({"dataset_id": dataset_id, "fold": fold,
                     "winner": "random_forest" if values["random_forest"] > values["gaussian_nb"] else "gaussian_nb",
                     "selection_metric": selection_metric,
                     "selection_score_difference_random_forest_minus_gaussian_nb": values["random_forest"] - values["gaussian_nb"]})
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
    if examples["winner"].isna().any() or not set(examples["winner"]).issubset({"random_forest", "gaussian_nb"}):
        raise MetaSelectionError("Unexpected or missing winner label")
    if not np.isfinite(examples.loc[:, META_FEATURE_COLUMNS].to_numpy(dtype=float)).all():
        raise MetaSelectionError("Meta-feature rows contain undefined or infinite values")
    if examples.empty or examples["winner"].nunique() != 2:
        raise SelectorUnavailable("Logistic selector needs examples where each base classifier wins at least once")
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
