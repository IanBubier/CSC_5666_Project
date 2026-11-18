"""Discrete information-theoretic descriptors for training partitions."""

from __future__ import annotations

from itertools import combinations, permutations

import numpy as np
import pandas as pd
from sklearn.metrics import mutual_info_score


class MetaFeatureError(ValueError):
    """A descriptor cannot be defined from the supplied data."""


SUPPORTED_TYPES = frozenset({"continuous", "discrete", "binary", "nominal", "ordinal"})


def validate_feature_types(X, feature_types):
    """Require reviewed predictor types; never guess from an unknown type name."""
    if not isinstance(feature_types, dict) or set(X.columns) != set(feature_types):
        raise MetaFeatureError("Feature metadata must cover X columns exactly")
    if any(not isinstance(kind, str) or kind not in SUPPORTED_TYPES for kind in feature_types.values()):
        raise MetaFeatureError("Unsupported or unresolved feature type; use continuous, discrete, binary, nominal or ordinal")


def _entropy(values):
    probabilities = values.value_counts(dropna=False, normalize=True)
    return float(-(probabilities * np.log2(probabilities)).sum())


def _conditional_mi(left, right, given):
    """Empirical I(left; right | given), in bits."""
    total = len(given)
    groups = pd.DataFrame({"given": given}).groupby("given", dropna=False)
    return float(sum(len(part) / total * mutual_info_score(left.loc[part.index], right.loc[part.index]) / np.log(2)
                     for _, part in groups))


def _discretize(series, semantic_type, bins):
    """Bin by observed-value quantiles, preserving ties and missingness."""
    if semantic_type == "continuous":
        observed = pd.to_numeric(series, errors="raise")
        distinct = observed.dropna().nunique()
        if distinct > 1:
            encoded = pd.qcut(observed, q=min(bins, distinct), labels=False,
                              duplicates="drop").astype("Int64")
        else:
            encoded = pd.Series(pd.NA, index=series.index, dtype="Int64")
            encoded.loc[observed.notna()] = 0
    else:
        encoded = series.astype("string")
    # Prefix observed categories so a literal '__MISSING__' value remains distinct.
    return ("value:" + encoded.astype("string")).fillna("__MISSING__")


def calculate(X: pd.DataFrame, y: pd.Series, feature_types: dict[str, str], *, continuous_bins: int = 10) -> dict[str, float]:
    """Calculate requested descriptors in bits from one training partition.

    Missingness is an explicit category. Continuous variables use observed-value
    quantile bins defined only on this input; duplicate boundaries are dropped,
    so ties can yield fewer bins and unequal frequencies. Pairwise descriptors use unordered feature
    pairs; conditional feature-target MI averages I(X_i; y | X_j) over ordered
    feature pairs.
    """
    if (not X.index.equals(y.index) or not X.index.is_unique or not X.columns.is_unique
            or X.empty or len(X.columns) < 2):
        raise MetaFeatureError("Meta-features require aligned nonempty X with at least two predictors")
    if y.isna().any() or y.nunique() != 2:
        raise MetaFeatureError("Prototype meta-features require a binary, nonmissing target")
    validate_feature_types(X, feature_types)
    if type(continuous_bins) is not int or continuous_bins < 2:
        raise MetaFeatureError("Invalid feature metadata or continuous_bins")
    discrete = {name: _discretize(X[name], feature_types[name], continuous_bins) for name in X}
    target = y.astype("string")
    ft_mi = [mutual_info_score(value, target) / np.log(2) for value in discrete.values()]
    pairs = list(combinations(X.columns, 2))
    pair_mi = [mutual_info_score(discrete[left], discrete[right]) / np.log(2) for left, right in pairs]
    conditional_pair_mi = [_conditional_mi(discrete[left], discrete[right], target) for left, right in pairs]
    conditional_target_mi = [_conditional_mi(discrete[left], target, discrete[right]) for left, right in permutations(X.columns, 2)]
    divergences = []
    labels = list(pd.unique(target))
    for value in discrete.values():
        p = value[target == labels[0]].value_counts(normalize=True)
        q = value[target == labels[1]].value_counts(normalize=True)
        index = p.index.union(q.index)
        p, q = p.reindex(index, fill_value=0.0), q.reindex(index, fill_value=0.0)
        midpoint = (p + q) / 2
        kl_p = (p[p > 0] * np.log2(p[p > 0] / midpoint[p > 0])).sum()
        kl_q = (q[q > 0] * np.log2(q[q > 0] / midpoint[q > 0])).sum()
        divergences.append(float((kl_p + kl_q) / 2))
    return {
        "mean_feature_target_mi_bits": float(np.mean(ft_mi)),
        "max_feature_target_mi_bits": float(np.max(ft_mi)),
        "mean_pairwise_feature_mi_bits": float(np.mean(pair_mi)),
        "mean_conditional_feature_mi_given_target_bits": float(np.mean(conditional_pair_mi)),
        "mean_conditional_feature_target_mi_bits": float(np.mean(conditional_target_mi)),
        "target_entropy_bits": _entropy(target),
        "mean_feature_entropy_bits": float(np.mean([_entropy(value) for value in discrete.values()])),
        "mean_class_conditional_js_divergence_bits": float(np.mean(divergences)),
    }
