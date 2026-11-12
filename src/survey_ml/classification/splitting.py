"""Deterministic observation partitions, with conservative duplicate grouping."""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from survey_ml.classification.model import TaskError


def make_groups(X, observations, columns):
    """Union explicit related-record groups and exactly equal predictor profiles.

    Equal profiles are conservative groups, not assertions of duplicate people.
    No records are removed. Hash collisions are checked by exact equality.
    """
    n = len(X)
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def merge(indices):
        first = indices[0]
        for i in indices[1:]:
            parent[root(i)] = root(first)

    if columns:
        if observations[columns].isna().any().any():
            raise TaskError("Grouping fields contain missing values; define explicit grouping policy")
        for indices in observations.reset_index(drop=True).groupby(columns, observed=True, sort=False).indices.values():
            merge(list(indices))
    hashes = pd.util.hash_pandas_object(X, index=False)
    duplicates = 0
    for indices in hashes.groupby(hashes, sort=False).indices.values():
        if len(indices) > 1:
            first = X.iloc[indices[0]]
            if not all(first.equals(X.iloc[i]) for i in indices[1:]):
                raise TaskError("Predictor-profile hash collision; review duplicate grouping")
            merge(list(indices))
            duplicates += len(indices) - 1
    labels = [root(i) for i in range(n)]
    # Group IDs are the lowest stable observation ID in the connected component.
    minima = {}
    for i, label in enumerate(labels):
        minima[label] = min(minima.get(label, X.index[i]), X.index[i])
    groups = pd.Series([minima[label] for label in labels], index=X.index, name="group_id")
    return groups, duplicates


def make_splits(y, groups, settings):
    if y.value_counts().min() < 2:
        raise TaskError("Each class needs at least two observations for train/test; no unstratified fallback")
    position = np.arange(len(y))
    grouped = groups.nunique() < len(groups) or settings["method"] == "group_stratified"
    try:
        if not grouped:
            train, test = train_test_split(position, test_size=settings["test_size"], random_state=settings["seed"], stratify=y)
            method = "stratified_shuffle"
        else:
            best = None
            proportions = y.value_counts(normalize=True)
            generator = GroupShuffleSplit(n_splits=256, test_size=settings["test_size"], random_state=settings["seed"])
            for train_candidate, test_candidate in generator.split(position, y, groups):
                if set(y.iloc[train_candidate]) != set(y) or set(y.iloc[test_candidate]) != set(y):
                    continue
                score = abs(len(test_candidate) / len(y) - settings["test_size"])
                for indices in (train_candidate, test_candidate):
                    score += float((y.iloc[indices].value_counts(normalize=True).reindex(proportions.index) - proportions).abs().sum())
                if best is None or score < best[0]:
                    best = (score, train_candidate, test_candidate)
            if best is None:
                raise TaskError("No feasible group split found in 256 seeded candidates with every class in both partitions; revise groups or split")
            _, train, test = best
            method = "group_shuffle_256_minimum_class_and_size_deviation"
    except ValueError as exc:
        raise TaskError(f"Cannot create requested train/test partitions: {exc}") from exc
    splits = pd.Series("train", index=y.index, name="partition")
    splits.iloc[test] = "test"
    return splits, {"actual_method": method, "parameters": settings, "train_size": len(train), "test_size": len(test),
                    "class_counts": {p: {str(k): int(v) for k, v in y[splits == p].value_counts().items()} for p in ("train", "test")}}
