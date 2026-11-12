"""Source-neutral, minimally processed classification task contract."""

from dataclasses import dataclass
import re

import pandas as pd

from survey_ml.harmonization.metadata import PROTECTED, TYPES


class TaskError(ValueError):
    """An invalid task definition, input, or saved artifact."""


@dataclass
class ClassificationTask:
    dataset_id: str
    X: pd.DataFrame
    y: pd.Series
    feature_types: dict[str, str]
    metadata: dict
    groups: pd.Series | None
    splits: pd.Series
    observations: pd.DataFrame
    audit: pd.DataFrame
    missingness: pd.DataFrame

    @property
    def provenance(self):
        return self.metadata["provenance"]

    def validate(self):
        if not re.fullmatch(r"[a-z0-9][a-z0-9_]*", self.dataset_id):
            raise TaskError("dataset_id must be a stable lowercase alphanumeric/underscore identifier")
        idx = self.X.index
        if self.X.empty or not idx.is_unique or idx.hasnans or idx.name != "observation_id":
            raise TaskError("X requires nonempty features and unique, nonmissing observation_id indices")
        if not self.X.columns.is_unique or set(self.feature_types) != set(self.X):
            raise TaskError("Feature metadata must cover unique X columns exactly")
        if any(t not in TYPES or t in PROTECTED for t in self.feature_types.values()):
            raise TaskError("Predictors have invalid/protected semantic types")
        for value in (self.y, self.splits, self.observations, self.missingness, self.groups):
            if value is not None and not idx.equals(value.index):
                raise TaskError("X, y, observations, missingness, groups, and splits must have identical indices")
        if self.y.isna().any() or self.y.nunique() < 2:
            raise TaskError("Target must contain at least two classes and no missing labels")
        if set(self.splits) != {"train", "test"} or self.splits.isna().any():
            raise TaskError("Exactly one train/test assignment is required per observation")
        for partition in ("train", "test"):
            if set(self.y[self.splits == partition]) != set(self.y):
                raise TaskError("Every class must occur in both partitions; revise task/split size")
        if self.groups is not None:
            if self.groups.isna().any() or self.splits.groupby(self.groups).nunique().max() != 1:
                raise TaskError("Missing groups or groups shared between partitions")
        if list(self.missingness) != list(self.X):
            raise TaskError("Missingness metadata must match X columns")
        if not self.audit.index.is_unique or not idx.isin(self.audit.index).all():
            raise TaskError("Audit must uniquely cover source observations")
        retained = self.audit.index[self.audit["exclusion_reason"] == "included"]
        if set(retained) != set(idx):
            raise TaskError("Audit inclusion decisions disagree with X")
        if self.metadata.get("dataset_id") != self.dataset_id:
            raise TaskError("Task identity differs from metadata")
        target_columns = self.metadata["definition"]["target"].get("dependencies", [])
        target_columns = [*target_columns, self.metadata["definition"]["target"]["variable"]]
        if set(target_columns) & set(self.X):
            raise TaskError("Target or target dependency leaked into X")
        return self

    def partition(self, name="train"):
        """Return aligned X/y only; no fitted preprocessing and no held-out access."""
        if name not in {"train", "test"}:
            raise TaskError("Partition must be train or test")
        self.validate()
        selected = self.splits == name
        return self.X.loc[selected].copy(), self.y.loc[selected].copy()
