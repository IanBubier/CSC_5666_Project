"""Small source-neutral ingestion contracts and legacy classification protocol."""

from dataclasses import dataclass, field
from typing import Protocol

import pandas as pd


@dataclass
class SourceDataset:
    """Intermediate source records, without predictors or targets."""

    frame: pd.DataFrame
    dataset_id: str
    identifier: str | None
    column_sources: dict[str, dict]
    operations: list[dict] = field(default_factory=list)
    excluded: list[dict] = field(default_factory=list)


class SourceAdapter(Protocol):
    """A future non-survey adapter may return identifier=None."""

    identifier: str | None

    def validate_component(self, component: dict, settings: dict) -> None: ...

    def validate_table(self, name: str, frame: pd.DataFrame, settings: dict) -> None: ...

    def assemble(self, tables: dict[str, pd.DataFrame], settings: dict) -> SourceDataset: ...


class ClassificationDataset(Protocol):
    """Backward-compatible protocol; concrete tasks live in classification.model."""

    X: pd.DataFrame
    y: pd.Series
    feature_types: dict[str, str]
    dataset_id: str
    provenance: dict
    groups: pd.Series | None
    metadata: dict
    splits: pd.Series
