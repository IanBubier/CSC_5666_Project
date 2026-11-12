"""Conservative, auditable representation changes; no model preprocessing."""

from collections import Counter
from decimal import Decimal, InvalidOperation

import numpy as np
import pandas as pd

from survey_ml.harmonization.metadata import HarmonizationError, PROTECTED, code_key, coverage


def numeric_conversion(series, discrete=False):
    """Reject the whole conversion if any nonmissing value cannot be represented safely."""
    try:
        numeric = pd.to_numeric(series, errors="raise")
        for original, converted in zip(series.dropna(), numeric[series.notna()]):
            if not np.isfinite(converted) or Decimal(str(original)) != Decimal(str(converted)):
                raise HarmonizationError("Numeric conversion would change a value or precision")
            if discrete and converted % 1 != 0:
                raise HarmonizationError("Discrete quantity contains nonintegral values")
        if discrete:
            if any(abs(Decimal(str(v))) > 2**63 - 1 for v in series.dropna()):
                raise HarmonizationError("Discrete value exceeds nullable Int64 range")
            return numeric.astype("Int64")
        # Integers above exact binary64 range must not silently become floats.
        if any(abs(Decimal(str(v))) > 2**53 for v in series.dropna()):
            raise HarmonizationError("Magnitude exceeds exact Float64 integer range")
        result = numeric.astype("Float64")
        if any(Decimal(str(a)) != Decimal(str(b)) for a, b in zip(series.dropna(), result[series.notna()])):
            raise HarmonizationError("Float64 conversion would lose decimal precision")
        return result
    except (ValueError, TypeError, OverflowError, InvalidOperation) as exc:
        raise HarmonizationError("Unsafe numeric conversion; original nonmissing values preserved") from exc


def observed_domain(series, meta):
    """Return per-row undocumented-value mask; unknown domains are not claimed valid."""
    keys = series.map(lambda x: code_key(x) if pd.notna(x) else None)
    labels = meta.get("value_labels", {})
    ranges = meta.get("response_ranges", [])
    if not meta.get("value_table_complete"):
        return keys, pd.Series(False, index=series.index), False
    allowed = keys.isin(labels)
    numbers = pd.to_numeric(series, errors="coerce")
    for interval in ranges:
        allowed |= numbers.between(float(interval["minimum"]), float(interval["maximum"])).fillna(False)
    return keys, series.notna() & ~allowed, True


def standardize(frame, dictionary):
    if frame.empty:
        raise HarmonizationError("Cannot standardize an empty dataset")
    if not frame.columns.is_unique or set(frame.columns) != set(dictionary["variables"]):
        raise HarmonizationError("Dictionary must describe every input column exactly once")
    output, reason_columns = frame.copy(deep=True), {}
    reports, operations = {}, []
    for column in frame:
        meta = dictionary["variables"][column]
        original = frame[column]
        series = original.copy()
        semantic = meta["semantic_type"]
        rule = meta.get("transformation_rule", {})
        why = pd.Series("observed", index=frame.index, dtype="string")
        why.loc[original.isna()] = "unresolved"
        keys, unrecognized, domain_known = observed_domain(original, meta)
        why.loc[unrecognized] = "unrecognized"
        warnings = list(meta.get("unresolved", []))
        if unrecognized.any():
            warnings.append("Undocumented response values; no categorical dtype conversion applied")
        if pd.api.types.is_numeric_dtype(original):
            tiny = original.notna() & original.ne(0) & original.abs().lt(1e-70)
            if tiny.any():
                warnings.append("Extremely small source values may reflect XPT decoding artifacts; preserved pending source verification")
        before = int(original.isna().sum())
        applied = []
        if semantic not in PROTECTED:
            if meta.get("documentation_issues"):
                warnings.append("Conflicting documentation: missing-code recoding withheld")
            else:
                for code, reason in meta.get("missing_codes", {}).items():
                    mask = original.notna() & keys.eq(code)
                    if mask.any():
                        series.loc[mask] = pd.NA
                        why.loc[mask] = reason
                        applied.append({"operation": "documented_missing_code", "code": code, "reason": reason, "count": int(mask.sum())})
            condition = rule.get("structural_missing_when")
            if condition:
                other = condition["column"]
                if other not in frame:
                    raise HarmonizationError(f"Structural condition references absent column: {other}")
                mask = original.isna() & frame[other].notna() & frame[other].map(code_key).eq(code_key(condition["equals"]))
                why.loc[mask] = "structural"
                applied.append({"operation": "annotate_existing_structural_null", "condition": condition, "count": int(mask.sum())})
            if meta.get("documentation_issues"):
                warnings.append("Representation conversion withheld because documentation conflicts")
            elif semantic in {"continuous", "discrete"}:
                try:
                    converted = numeric_conversion(series, discrete=semantic == "discrete")
                    unit = rule.get("unit_conversion")
                    if unit:
                        if meta.get("units") != unit["from"]:
                            raise HarmonizationError("Unit conversion source unit does not match dictionary")
                        shifted = converted * unit["factor"] + unit["offset"]
                        restored = (shifted - unit["offset"]) / unit["factor"]
                        if not np.allclose(converted.dropna().astype(float), restored.dropna().astype(float), rtol=1e-12, atol=1e-12):
                            raise HarmonizationError("Unit conversion fails inverse-value validation")
                        if not np.isfinite(shifted.dropna().astype(float)).all():
                            raise HarmonizationError("Unit conversion overflows")
                        converted = shifted
                        applied.append({"operation": "unit_conversion", **unit})
                    series = converted
                    applied.append({"operation": "numeric_dtype", "dtype": str(series.dtype)})
                except HarmonizationError as exc:
                    warnings.append(str(exc))
            elif semantic in {"binary", "nominal", "ordinal"} and not unrecognized.any() and domain_known:
                valid = [k for k in meta["value_labels"] if k not in meta.get("missing_codes", {})]
                order = rule.get("category_order")
                mapping = rule.get("category_map")
                if semantic == "binary" and len(valid) != 2:
                    warnings.append("Binary definition does not have exactly two valid categories")
                elif semantic == "ordinal" and (not order or set(order) != set(valid) or len(order) != len(valid)):
                    warnings.append("Ordinal ordering is incomplete; original values retained")
                elif mapping and (set(mapping) != set(valid) or len(set(mapping.values())) != len(mapping)):
                    warnings.append("Category mapping is incomplete or merges distinctions; original values retained")
                else:
                    values = series.map(lambda v: code_key(v) if pd.notna(v) else None)
                    categories = order if semantic == "ordinal" else valid
                    if mapping:
                        values = values.map(mapping)
                        categories = [mapping[k] for k in categories]
                    series = pd.Series(pd.Categorical(values, categories=categories, ordered=semantic == "ordinal"), index=frame.index, name=column)
                    applied.append({"operation": "categorical_dtype", "ordered": semantic == "ordinal",
                                    "categories": categories, "code_mapping": mapping or {k: k for k in valid}})
        if series.isna().sum() - before != sum(x.get("count", 0) for x in applied if x["operation"] == "documented_missing_code"):
            raise HarmonizationError(f"Unexpected data loss during transformation: {column}")
        if semantic in PROTECTED and not series.equals(original):
            raise HarmonizationError(f"Protected variable changed: {column}")
        if series.notna().sum() == 0:
            warnings.append("Entirely missing variable retained")
        elif series.nunique(dropna=True) == 1:
            warnings.append("Constant variable retained")
        output[column], reason_columns[column] = series, why
        counts = {str(k): int(v) for k, v in why.value_counts().items()}
        reports[column] = {"semantic_type": semantic, "before_missing": before,
                           "documented_nonresponse": sum(x.get("count", 0) for x in applied if x["operation"] == "documented_missing_code" and x["reason"] != "structural"),
                           "structural_missing": counts.get("structural", 0), "after_missing": int(series.isna().sum()),
                           "missing_percent": float(series.isna().mean() * 100), "reason_counts": counts,
                           "unrecognized_codes": int(unrecognized.sum()), "domain_verified": domain_known,
                           "original_dtype": str(original.dtype), "output_dtype": str(series.dtype),
                           "source_units": meta.get("units"),
                           "output_units": next((op["to"] for op in applied if op["operation"] == "unit_conversion"), meta.get("units")),
                           "warnings": warnings, "operations": applied}
        if applied:
            operations.append({"variable": column, "justification": meta["semantic_type_basis"], "steps": applied})
    if not output.index.equals(frame.index) or list(output.columns) != list(frame.columns):
        raise HarmonizationError("Stage 2 changed population order or variable schema")
    summary = {"rows": len(frame), "columns": len(frame.columns), "coverage": coverage(dictionary),
               "semantic_types": dict(Counter(m["semantic_type"] for m in dictionary["variables"].values())),
               "variables_requiring_review": [c for c, report in reports.items() if report["warnings"]],
               "unresolved_types": [c for c, m in dictionary["variables"].items() if m["semantic_type"] == "unknown"],
               "representation_unresolved": [c for c, r in reports.items() if r["semantic_type"] == "unknown" or
                    (r["semantic_type"] in {"continuous", "discrete", "binary", "nominal", "ordinal"} and
                     not any(op["operation"] in {"numeric_dtype", "categorical_dtype"} for op in r["operations"]))],
               "transformed_variables": len(operations), "variables": reports, "operations": operations}
    return output, pd.DataFrame(reason_columns, index=frame.index), summary
