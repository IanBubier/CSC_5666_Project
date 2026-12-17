"""Prototype logistic selector over benchmark/meta-feature records."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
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
HYPOTHESIS_FEATURE_COLUMNS = (
    "mean_feature_target_mi_bits",
    "mean_conditional_feature_target_mi_bits",
    "target_entropy_bits",
    "mean_class_conditional_js_divergence_bits",
)
FEATURE_SETS = {"all": META_FEATURE_COLUMNS, "hypothesis_core": HYPOTHESIS_FEATURE_COLUMNS}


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


def build_task_examples(performance: pd.DataFrame, descriptors: pd.DataFrame, *, selection_metric: str = "roc_auc",
                        classifiers: tuple[str, ...] = ("random_forest", "gaussian_nb")) -> pd.DataFrame:
    """Create one meta-example per task from inner-CV mean base-model scores."""
    if selection_metric not in SELECTION_METRICS:
        raise MetaSelectionError(f"Unknown selection metric: {selection_metric}")
    required_scores = {"dataset_id", "source_group_id", "classifier", selection_metric}
    required_descriptors = {"dataset_id", "source_group_id", *META_FEATURE_COLUMNS}
    if performance.empty or not required_scores.issubset(performance):
        raise MetaSelectionError(f"Task performance rows lack {selection_metric} or provenance fields")
    if descriptors.empty or not required_descriptors.issubset(descriptors):
        raise MetaSelectionError("Task descriptors lack required meta-features or provenance fields")
    if performance.duplicated(["dataset_id", "classifier"]).any() or descriptors.duplicated(["dataset_id"]).any():
        raise MetaSelectionError("Task performance and descriptor rows must be unique")
    if set(performance.dataset_id) != set(descriptors.dataset_id):
        raise MetaSelectionError("Task performance and descriptor dataset IDs must match exactly")
    if len(classifiers) < 2 or len(set(classifiers)) != len(classifiers):
        raise MetaSelectionError("Task selector requires at least two distinct candidate classifiers")
    expected = set(classifiers)
    performance = performance.loc[performance.classifier.isin(expected)].copy()
    if any(set(group.classifier) != expected for _, group in performance.groupby("dataset_id")):
        raise MetaSelectionError("Every task requires exactly the requested candidate classifiers")
    joined = performance.merge(descriptors[["dataset_id", "source_group_id"]], on="dataset_id",
                               validate="many_to_one", suffixes=("_score", "_descriptor"))
    if (joined[["source_group_id_score", "source_group_id_descriptor"]].isna().any().any()
            or not joined.source_group_id_score.astype(object).eq(joined.source_group_id_descriptor.astype(object)).all()):
        raise MetaSelectionError("Task performance and descriptor source groups disagree")
    scores = performance[selection_metric].to_numpy(dtype=float)
    features = descriptors.loc[:, META_FEATURE_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any() or not np.isfinite(features).all():
        raise MetaSelectionError("Task scores and meta-features must be finite values in range")
    rows = []
    for dataset_id, group in performance.groupby("dataset_id", sort=True):
        values = group.set_index("classifier")[selection_metric]
        best = values.max()
        if values.eq(best).sum() != 1:
            raise SelectorUnavailable(f"{selection_metric} tie for task {dataset_id}; no winner label is defined")
        rows.append({"dataset_id": dataset_id,
                     "winner": values.idxmax(),
                     "selection_metric": selection_metric,
                     "selection_score_difference": values.max() - values.min()})
    return descriptors.merge(pd.DataFrame(rows), on="dataset_id", validate="one_to_one")


def evaluate_by_source_group(examples: pd.DataFrame, *, feature_columns=META_FEATURE_COLUMNS,
                             classifiers: tuple[str, ...] = ("random_forest", "gaussian_nb"),
                             return_coefficients: bool = False):
    """Leave one complete source group out when evaluating the selector.

    When requested, also return standardized logistic-regression coefficients from
    each outer fit.  These are descriptive model weights, not independent
    association estimates or causal effects.
    """
    required = {"dataset_id", "source_group_id", "winner", *META_FEATURE_COLUMNS}
    if examples.empty or not required.issubset(examples) or examples.duplicated("dataset_id").any():
        raise MetaSelectionError("Task meta-examples must be nonempty, unique, and complete")
    if len(classifiers) < 2 or len(set(classifiers)) != len(classifiers):
        raise MetaSelectionError("Grouped selector requires at least two distinct candidate classifiers")
    if examples.winner.isna().any() or not set(examples.winner).issubset(set(classifiers)):
        raise MetaSelectionError("Task winner labels are invalid")
    if examples.source_group_id.isna().any() or examples.source_group_id.nunique() < 2:
        raise MetaSelectionError("Grouped selector evaluation needs at least two source groups")
    feature_columns = tuple(feature_columns)
    if not feature_columns or not set(feature_columns).issubset(META_FEATURE_COLUMNS):
        raise MetaSelectionError("Grouped selector feature columns must be a nonempty subset of meta-features")
    groups = sorted(examples.source_group_id.astype(str).unique())
    infeasible = [group for group in groups
                  if set(examples.loc[examples.source_group_id.astype(str) != group, "winner"]) != set(classifiers)]
    if infeasible:
        raise SelectorUnavailable("Grouped selector training lacks all candidate winner classes when holding out: " + ", ".join(infeasible))
    rows, coefficient_rows = [], []
    for group in groups:
        test_mask = examples.source_group_id.astype(str).eq(group)
        train, test = examples.loc[~test_mask], examples.loc[test_mask]
        model = Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(random_state=42, max_iter=1000, class_weight="balanced")),
        ])
        model.fit(train.loc[:, feature_columns], train.winner)
        if return_coefficients:
            fitted_model = model.named_steps["model"]
            coefficient_matrix = fitted_model.coef_
            if len(fitted_model.classes_) == 2:
                coefficient_matrix = np.vstack([-coefficient_matrix[0], coefficient_matrix[0]])
            for class_index, classifier in enumerate(fitted_model.classes_):
                for feature_index, feature in enumerate(feature_columns):
                    coefficient_rows.append({
                        "held_out_source_group_id": group,
                        "candidate_classifier": classifier,
                        "meta_feature": feature,
                        "standardized_coefficient": float(coefficient_matrix[class_index, feature_index]),
                        "training_tasks": int(len(train)),
                        "training_source_groups": int(train.source_group_id.nunique()),
                    })
        output = test.copy()
        output["held_out_source_group_id"] = group
        output["selector_prediction"] = model.predict(test.loc[:, feature_columns])
        probabilities = model.predict_proba(test.loc[:, feature_columns])
        for index, classifier in enumerate(model.classes_):
            output[f"selector_probability_{classifier}"] = probabilities[:, index]
        rows.append(output)
    predictions = pd.concat(rows, ignore_index=True)
    summary = {
        "source_groups": len(groups),
        "tasks": len(predictions),
        "feature_columns": list(feature_columns),
        "candidate_classifiers": list(classifiers),
        "selection_accuracy": float((predictions.winner == predictions.selector_prediction).mean()),
        "selection_balanced_accuracy": float(balanced_accuracy_score(predictions.winner, predictions.selector_prediction)),
    }
    if return_coefficients:
        return predictions, summary, pd.DataFrame(coefficient_rows)
    return predictions, summary
