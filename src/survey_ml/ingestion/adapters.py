"""Source rules are isolated from generic file, join, and storage operations."""

import numpy as np
from pandas.api.types import is_numeric_dtype

from survey_ml.ingestion.contracts import SourceDataset
from survey_ml.ingestion.errors import IngestionError
from survey_ml.ingestion.validation import left_join, validate_frame


class NHANESAdapter:
    identifier = "SEQN"

    @staticmethod
    def _validate_base(settings):
        base = settings["base_component"]
        if not (base.startswith("DEMO_") or (base == "DEMO" and settings.get("release") == "1999-2000")):
            raise IngestionError("NHANES base_component must be a demographics component (DEMO_* or DEMO for 1999-2000)")

    def validate_component(self, component, settings):
        self._validate_base(settings)

    def validate_table(self, name, frame, settings):
        validate_frame(frame, self.identifier)
        values = frame[self.identifier]
        if not is_numeric_dtype(values) or not np.isfinite(values).all() or not (values > 0).all() or not (values % 1 == 0).all():
            raise IngestionError(f"{name}.SEQN must contain finite positive integral numeric identifiers")

    def assemble(self, tables, settings):
        base_id = settings["base_component"]
        self._validate_base(settings)
        for name, table in tables.items():
            self.validate_table(name, table, settings)
        frame = tables[base_id].copy()
        columns = {c: {"component": base_id, "original_name": c} for c in frame}
        operations = []
        for name, table in tables.items():
            if name == base_id:
                continue
            frame, operation = left_join(frame, table, self.identifier, name, settings["collision_policy"])
            operations.append(operation)
            inverse = {new: old for old, new in operation["renamed_columns"].items()}
            columns.update({c: {"component": name, "original_name": inverse.get(c, c)} for c in operation["added_columns"]})
        return SourceDataset(frame, settings["dataset_id"], self.identifier, columns, operations)


class NHISAdapter:
    identifier = "HHX"

    def validate_component(self, component, settings):
        if component["id"] != "adult" or settings["base_component"] != "adult":
            raise IngestionError("NHIS supplementary ingestion is disabled; only the 'adult' component is supported")

    def validate_table(self, name, frame, settings):
        validate_frame(frame, self.identifier)
        if not frame[self.identifier].astype("string").str.fullmatch(r"[A-Za-z0-9]{7}").all():
            raise IngestionError("NHIS HHX must be a seven-character household identifier")
        for column, expected in (("SRVY_YR", settings["release"]), ("RECTYPE", "10")):
            if column not in frame or not frame[column].astype("string").eq(expected).fillna(False).all():
                raise IngestionError(f"NHIS Sample Adult requires {column}={expected} on every record")

    def assemble(self, tables, settings):
        if len(tables) != 1 or settings["base_component"] not in tables:
            raise IngestionError("NHIS Stage 1 permits Sample Adult only; supplementary joins are disabled")
        name, frame = next(iter(tables.items()))
        if name != "adult" or not settings["base_component"] == "adult":
            raise IngestionError("NHIS base component must be 'adult'")
        self.validate_table(name, frame, settings)
        return SourceDataset(frame, settings["dataset_id"], self.identifier,
                             {c: {"component": name, "original_name": c} for c in frame})


class SingleCSVAdapter:
    """Local single-file source; no survey key, joins, or weight assumptions."""

    identifier = None

    def validate_component(self, component, settings):
        if len(settings["components"]) != 1 or component["format"] != "csv" or component["structure"] != "respondent":
            raise IngestionError("tabular_csv requires exactly one respondent-level CSV")

    def validate_table(self, name, frame, settings):
        validate_frame(frame)

    def assemble(self, tables, settings):
        if len(tables) != 1 or settings["base_component"] not in tables:
            raise IngestionError("tabular_csv does not support component joins")
        name, frame = next(iter(tables.items()))
        self.validate_table(name, frame, settings)
        return SourceDataset(frame, settings["dataset_id"], None,
                             {c: {"component": name, "original_name": c} for c in frame})


def get_adapter(source):
    adapters = {"nhanes": NHANESAdapter, "nhis": NHISAdapter, "tabular_csv": SingleCSVAdapter}
    try:
        return adapters[source]()
    except KeyError as exc:
        raise IngestionError(f"Unsupported source adapter: {source}") from exc
