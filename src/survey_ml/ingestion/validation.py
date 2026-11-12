"""Source-independent validation and strictly one-to-one left joins."""

import pandas as pd
from pandas.api.types import is_dtype_equal

from survey_ml.ingestion.errors import IngestionError


def frame_report(frame, key=None):
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise IngestionError("Dataset must be a nonempty Pandas DataFrame")
    if not frame.columns.is_unique or any(not isinstance(c, str) or not c.strip() for c in frame.columns):
        raise IngestionError("Column names must be unique nonempty strings")
    report = {"rows": len(frame), "columns": len(frame.columns),
              "dtypes": {c: str(t) for c, t in frame.dtypes.items()},
              "missing": {c: {"count": int(frame[c].isna().sum()),
                              "percent": float(frame[c].isna().mean() * 100)} for c in frame},
              "identifier": key, "unique_identifiers": None,
              "missing_identifiers": None, "duplicate_identifier_rows": None}
    if key is not None:
        if key not in frame:
            raise IngestionError(f"Missing join key column: {key}")
        values = frame[key]
        empty = values.astype("string").str.strip().eq("").fillna(False)
        report.update(unique_identifiers=int(values.nunique()),
                      missing_identifiers=int((values.isna() | empty).sum()),
                      duplicate_identifier_rows=int(values.duplicated(keep=False).sum()))
    return report


def validate_frame(frame, key=None, unique=True):
    report = frame_report(frame, key)
    if key is not None:
        if report["missing_identifiers"]:
            raise IngestionError(f"Missing identifiers in {key}: {report['missing_identifiers']} rows")
        if unique and report["duplicate_identifier_rows"]:
            raise IngestionError(f"Duplicate identifiers in {key}: {report['duplicate_identifier_rows']} rows; repeated records cannot be directly merged")
    return report


def left_join(base, component, key, component_id, collision_policy="error"):
    validate_frame(base, key)
    validate_frame(component, key)
    if not is_dtype_equal(base[key].dtype, component[key].dtype):
        raise IngestionError(f"Identifier types differ for {component_id}.{key}; explicit source-level correction is required")
    if collision_policy not in ("error", "prefix"):
        raise IngestionError("Unknown column collision policy")
    collisions = sorted((set(base.columns) & set(component.columns)) - {key})
    renames = {}
    if collisions:
        if collision_policy == "error":
            raise IngestionError(f"Column-name collisions in {component_id}: {', '.join(collisions)}")
        renames = {col: f"{component_id}__{col}" for col in collisions}
        component = component.rename(columns=renames)
        if not component.columns.is_unique or (set(base.columns) & set(component.columns)) - {key}:
            raise IngestionError(f"Prefixing does not resolve column collisions in {component_id}")
    matched = int(base[key].isin(component[key]).sum())
    operation = {"component": component_id, "how": "left", "validate": "one_to_one",
                 "base_rows": len(base), "component_rows": len(component), "matched_base_rows": matched,
                 "unmatched_base_rows": len(base) - matched,
                 "component_rows_outside_base": int((~component[key].isin(base[key])).sum()),
                 "base_coverage_percent": matched / len(base) * 100,
                 "added_columns": [c for c in component if c != key],
                 "collisions": collisions, "renamed_columns": renames}
    merged = base.merge(component, how="left", on=key, validate="one_to_one", sort=False)
    validate_frame(merged, key)
    if len(merged) != len(base) or not merged[key].equals(base[key].reset_index(drop=True)):
        raise IngestionError("Left join changed base respondent count, order, or identifiers")
    operation["added_variable_count"] = len(operation["added_columns"])
    operation["result_rows"] = len(merged)
    return merged, operation
