"""Group-aware descriptive associations between task descriptors and model differences."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from survey_ml.meta_selection.core import META_FEATURE_COLUMNS, MetaSelectionError


def _residual(values: np.ndarray, controls: np.ndarray) -> np.ndarray:
    """Remove additive control effects, retaining an intercept."""
    design = np.column_stack([np.ones(len(values)), controls])
    coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
    return values - design @ coefficients


def _correlation(x: np.ndarray, y: np.ndarray, controls: np.ndarray | None = None) -> float:
    """Spearman association, optionally after rank-based control adjustment."""
    x_ranked, y_ranked = rankdata(x), rankdata(y)
    if controls is not None and controls.shape[1]:
        x_ranked = _residual(x_ranked, controls)
        y_ranked = _residual(y_ranked, controls)
    if np.isclose(np.std(x_ranked), 0) or np.isclose(np.std(y_ranked), 0):
        return float("nan")
    return float(np.corrcoef(x_ranked, y_ranked)[0, 1])


def _group_bootstrap_interval(x, y, controls, groups, *, seed: int, replicates: int) -> tuple[float, float]:
    if type(replicates) is not int or replicates < 100:
        raise MetaSelectionError("Bootstrap replicates must be an integer of at least 100")
    unique_groups = pd.unique(groups)
    if len(unique_groups) < 2:
        raise MetaSelectionError("Group bootstrap needs at least two source groups")
    group_rows = [np.flatnonzero(groups == group) for group in unique_groups]
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(replicates):
        chosen = rng.integers(len(unique_groups), size=len(unique_groups))
        indices = np.concatenate([group_rows[index] for index in chosen])
        values.append(_correlation(x[indices], y[indices], controls[indices]))
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        raise MetaSelectionError("No finite group-bootstrap associations could be calculated")
    return tuple(float(value) for value in np.quantile(values, [0.025, 0.975]))


def descriptor_associations(performance: pd.DataFrame, descriptors: pd.DataFrame, attributes: pd.DataFrame, *,
                            reference_classifier: str, metric: str = "roc_auc", seed: int = 42,
                            bootstrap_replicates: int = 1000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Associate task descriptors with inner-CV candidate-minus-reference scores.

    Associations are descriptive. Target family and predictor-set size are
    rank-adjusted controls; group bootstrapping resamples complete source groups
    so tasks from a survey release are never treated as independent draws.
    """
    required_scores = {"dataset_id", "source_group_id", "classifier", metric}
    required_descriptors = {"dataset_id", "source_group_id", *META_FEATURE_COLUMNS}
    required_attributes = {"dataset_id", "target_family", "predictor_count"}
    if not required_scores.issubset(performance) or not required_descriptors.issubset(descriptors):
        raise MetaSelectionError("Performance or descriptor records lack required fields")
    if not required_attributes.issubset(attributes):
        raise MetaSelectionError("Task attributes lack target family or predictor count")
    if descriptors.duplicated("dataset_id").any() or attributes.duplicated("dataset_id").any():
        raise MetaSelectionError("Descriptors and attributes must have one row per task")
    scores = performance.groupby(["dataset_id", "source_group_id", "classifier"], as_index=False)[metric].mean()
    if scores.duplicated(["dataset_id", "classifier"]).any():
        raise MetaSelectionError("Task performance aggregation did not produce one score per classifier")
    wide = scores.pivot(index="dataset_id", columns="classifier", values=metric)
    if reference_classifier not in wide:
        raise MetaSelectionError("Reference classifier has no task scores")
    shared_ids = set(wide.index) & set(descriptors.dataset_id) & set(attributes.dataset_id)
    if shared_ids != set(wide.index) or shared_ids != set(descriptors.dataset_id) or shared_ids != set(attributes.dataset_id):
        raise MetaSelectionError("Performance, descriptors, and attributes must cover identical task IDs")
    merged = descriptors.set_index("dataset_id").join(attributes.set_index("dataset_id"), validate="one_to_one")
    merged = merged.loc[wide.index]
    if not wide.index.equals(merged.index):
        raise MetaSelectionError("Task records could not be aligned")
    if not np.isfinite(merged.loc[:, META_FEATURE_COLUMNS].to_numpy(dtype=float)).all():
        raise MetaSelectionError("Meta-features must be finite")
    groups = merged.source_group_id.astype(str).to_numpy()
    if len(pd.unique(groups)) < 2:
        raise MetaSelectionError("At least two source groups are required")
    controls = pd.get_dummies(merged[["target_family", "predictor_count"]].astype(str), drop_first=True, dtype=float).to_numpy()
    association_rows, difference_rows = [], []
    for classifier in sorted(set(wide.columns) - {reference_classifier}):
        difference = (wide[classifier] - wide[reference_classifier]).to_numpy(dtype=float)
        difference_rows.extend({"dataset_id": dataset_id, "source_group_id": merged.loc[dataset_id, "source_group_id"],
                                "metric": metric, "candidate_classifier": classifier,
                                "reference_classifier": reference_classifier,
                                "candidate_minus_reference": value}
                               for dataset_id, value in zip(wide.index, difference))
        for offset, feature in enumerate(META_FEATURE_COLUMNS):
            values = merged[feature].to_numpy(dtype=float)
            low, high = _group_bootstrap_interval(values, difference, controls, groups,
                                                  seed=seed + offset, replicates=bootstrap_replicates)
            association_rows.append({
                "metric": metric, "candidate_classifier": classifier,
                "reference_classifier": reference_classifier, "meta_feature": feature,
                "mean_candidate_minus_reference": float(difference.mean()),
                "candidate_task_wins": int((difference > 0).sum()), "tasks": len(difference),
                "raw_spearman": _correlation(values, difference),
                "adjusted_rank_correlation": _correlation(values, difference, controls),
                "group_bootstrap_adjusted_rank_correlation_2_5": low,
                "group_bootstrap_adjusted_rank_correlation_97_5": high,
                "controls": "target_family,predictor_count",
                "source_groups": len(pd.unique(groups)),
            })
    return pd.DataFrame(association_rows), pd.DataFrame(difference_rows)
