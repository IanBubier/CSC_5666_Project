"""Source-neutral variable metadata, code matching, and conservative semantic typing."""

from decimal import Decimal, InvalidOperation
import re

TYPES = {"continuous", "discrete", "binary", "nominal", "ordinal", "temporal",
         "identifier", "survey_weight", "survey_design", "administrative", "unknown"}
PROTECTED = {"identifier", "survey_weight", "survey_design", "administrative", "temporal"}
REASONS = {"refused", "unknown", "not_ascertained", "structural", "measurement_missing", "unresolved"}


class HarmonizationError(ValueError):
    """A metadata or transformation contract failed."""


def code_key(value):
    """Canonical comparison key only; never used to rewrite arbitrary source text."""
    text = str(value).strip()
    try:
        number = Decimal(text)
        if number.is_finite():
            return format(number.normalize(), "f")
    except InvalidOperation:
        pass
    return text


def missing_reason(label):
    """Classify explicit nonresponse labels, never the magnitude of a response code."""
    label = " ".join(label.lower().replace("’", "'").split()).rstrip(".")
    return {"refused": "refused", "don't know": "unknown", "dont know": "unknown",
            "unknown": "unknown", "not ascertained": "not_ascertained",
            "not in universe": "structural", "not applicable": "structural",
            "inapplicable": "structural", "missing": "unresolved",
            "not available": "unresolved"}.get(label)


def response_metadata(rows):
    values, ranges, missing, unresolved = {}, [], {}, []
    for row in rows:
        raw, label = row["code"].strip().strip("'\""), row["label"].strip()
        reason = missing_reason(label)
        match = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*(?:to|-)\s*(-?\d+(?:\.\d+)?)", raw)
        if match:
            ranges.append({"minimum": match[1], "maximum": match[2], "label": label})
        elif raw:
            key = code_key(raw)
            if key in values and values[key] != label:
                unresolved.append(f"Conflicting documented labels for code {key}")
            values[key] = label
            if reason:
                missing[key] = reason
    return values, ranges, missing, unresolved


def infer_type(meta):
    """Only infer categorical types from an exhaustive explicit value table.

    Quantities/ranges and category ordering require reviewed overrides. Storage
    dtype and observed cardinality never determine semantic measurement type.
    """
    if meta.get("response_ranges"):
        return "unknown", "Documented range requires review for measurement, censoring, or special codes"
    values = {k: v for k, v in meta.get("value_labels", {}).items() if k not in meta.get("missing_codes", {})}
    if values and meta.get("value_table_complete"):
        return ("binary" if len(values) == 2 else "nominal"), "Explicit documented response categories; no ordering inferred"
    return "unknown", "Insufficient verified semantic type evidence"


def coverage(dictionary):
    records = dictionary["variables"]
    documented = sum(v["documentation_status"] != "absent" for v in records.values())
    complete = sum(v["documentation_status"] == "verified" for v in records.values())
    return {"total": len(records), "verified": complete, "incomplete": documented - complete,
            "absent": len(records) - documented,
            "documented_percent": documented / len(records) * 100 if records else 0,
            "verified_percent": complete / len(records) * 100 if records else 0}
