"""Auditable construction from standardized frames; no learned preprocessing."""

from collections import Counter
from copy import deepcopy
import pandas as pd
from survey_ml.classification.model import ClassificationTask, TaskError
from survey_ml.classification.settings import validate_definition
from survey_ml.classification.splitting import make_groups, make_splits
from survey_ml.harmonization.metadata import PROTECTED, code_key


def keys(series):
    return series.astype(object).map(lambda v: None if pd.isna(v) else code_key(v))


def build_task(frame, dictionary, config, *, reasons=None, original_target=None, provenance=None):
    """Build any documented categorical target; predictor values remain unchanged."""
    validate_definition(config)
    if frame.empty or not frame.index.is_unique or not frame.columns.is_unique:
        raise TaskError("Source requires nonempty rows and unique columns/index")
    variables = dictionary["variables"]
    if set(variables) != set(frame):
        raise TaskError("Dictionary must cover the complete source schema")
    target = config["target"]
    features = config["features"]["include"]
    identifier = config["source"].get("identifier")
    group_columns = config["split"].get("group_columns", [])
    required = set(features + [target["variable"]] + group_columns + target.get("dependencies", []))
    required.update(r["column"] for r in config.get("eligibility", []))
    required.update(config["features"].get("exclude", {}))
    if identifier:
        required.add(identifier)
    if required - set(frame):
        raise TaskError(f"Configured columns absent from source: {sorted(required - set(frame))}")
    blocked = {c for c, meta in variables.items() if meta["semantic_type"] in PROTECTED}
    blocked.update(group_columns)
    if identifier:
        blocked.add(identifier)
    if blocked.intersection(features):
        raise TaskError("Identifiers, groups, and protected metadata cannot be predictors")
    for c in features:
        if variables[c].get("documentation_status") != "verified":
            raise TaskError(f"Predictor {c} requires verified documentation")
    meta = variables[target["variable"]]
    if meta.get("documentation_status") != "verified":
        raise TaskError("Target requires verified documentation")
    mapping = {code_key(k): v for k, v in target["mapping"].items()}
    excluded = {code_key(k): v for k, v in target.get("excluded_codes", {}).items()}
    if set(mapping) - set(meta.get("value_labels", {})):
        raise TaskError("Mapped target codes are not documented")
    if set(mapping) & set(meta.get("missing_codes", {})):
        raise TaskError("Documented missing target codes cannot become classes")
    if reasons is None:
        reasons = frame.isna().replace({True: "unresolved", False: "observed"})
    if not frame.index.equals(reasons.index) or list(frame) != list(reasons):
        raise TaskError("Source missingness matrix is not aligned")
    if original_target is None:
        original_target = frame[target["variable"]].copy()
    if not original_target.index.equals(frame.index):
        raise TaskError("Original target audit is not aligned with source")
    if identifier:
        ids = keys(frame[identifier])
        if pd.api.types.is_string_dtype(frame[identifier].dtype):
            ids = frame[identifier].astype("string")
        if ids.isna().any() or ids.duplicated().any():
            raise TaskError("Respondent identifiers must be unique and nonmissing")
    else:
        digest = (provenance or {}).get("input_sha256")
        if not digest:
            raise TaskError("Sources without identifiers require input_sha256 for stable row IDs")
        ids = pd.Series([f"{digest}:row:{i}" for i in range(len(frame))], index=frame.index)
    index = pd.Index(config["source"]["source_group_id"] + ":" + ids.astype(str), name="observation_id")
    frame, reasons = frame.copy(), reasons.copy()
    frame.index = reasons.index = index
    original_target = original_target.copy()
    original_target.index = index
    audit = pd.DataFrame({"source_position": range(len(frame)), "original_target": original_target,
                          "standardized_target": frame[target["variable"]], "target_missingness_reason": reasons[target["variable"]],
                          "exclusion_reason": "included"}, index=index)
    if identifier:
        audit["source_identifier"] = frame[identifier]
    for rule in config.get("eligibility", []):
        values = frame[rule["column"]]
        if rule["operator"] == "in":
            eligible = keys(values).isin([code_key(v) for v in rule["value"]])
        else:
            try:
                numeric = pd.to_numeric(values, errors="raise")
            except (ValueError, TypeError) as exc:
                raise TaskError(f"Eligibility field {rule['column']} is not numeric") from exc
            eligible = numeric.ge(rule["value"]) if rule["operator"] == "ge" else numeric.le(rule["value"])
        audit.loc[(audit.exclusion_reason == "included") & ~eligible.fillna(False), "exclusion_reason"] = rule["reason"]
    target_keys = keys(frame[target["variable"]])
    eligible = audit.exclusion_reason == "included"
    unmapped = eligible & target_keys.notna() & ~target_keys.isin(set(mapping) | set(excluded))
    if unmapped.any():
        raise TaskError(f"{int(unmapped.sum())} eligible targets have unreviewed response codes; update explicit exclusions")
    for code, reason in excluded.items():
        audit.loc[eligible & target_keys.eq(code), "exclusion_reason"] = "target:" + reason
    for reason in reasons.loc[eligible & target_keys.isna(), target["variable"]].unique():
        audit.loc[eligible & target_keys.isna() & reasons[target["variable"]].eq(reason), "exclusion_reason"] = "target_missing:" + str(reason)
    kept = audit.exclusion_reason == "included"
    X = frame.loc[kept, features].copy().sort_index()
    y = target_keys.loc[X.index].map(mapping).astype("int64").rename("target")
    if y.nunique() < 2:
        raise TaskError("Eligible valid targets do not contain at least two classes")
    # Exact copies are a direct identity check, not association-based selection.
    for c in X:
        candidate = keys(X[c])
        if candidate.equals(target_keys.loc[X.index]) or candidate.equals(keys(y)):
            raise TaskError(f"Predictor {c} exactly restates the target; exclude it explicitly")
    for c in X:
        if config["features"].get("reject_tiny_numeric", False) and pd.api.types.is_numeric_dtype(X[c]):
            if X[c].abs().between(0, 1e-70, inclusive="neither").any():
                raise TaskError(f"Predictor {c} contains unresolved tiny source values; review upstream decoder")
    observations = frame.loc[X.index, [c for c in frame if c in blocked]].copy()
    observations["source_position"] = audit.loc[X.index, "source_position"]
    # A paired predictor extension uses the same conservative grouping as its baseline.
    profile = config["split"].get("profile_columns", features)
    groups, duplicates = make_groups(X[profile], observations, group_columns)
    splits, split_report = make_splits(y, groups, config["split"])
    duplicate_columns = []
    comparable = {c: keys(X[c]) for c in X}
    for i, left in enumerate(X):
        for right in X.columns[i + 1:]:
            if comparable[left].equals(comparable[right]):
                duplicate_columns.append([left, right])
    decisions = {}
    for c in frame:
        if c in features:
            reason, status = config["features"]["rationale"], "selected"
        elif c in [target["variable"], *target.get("dependencies", [])]:
            reason, status = "Target or direct target-construction dependency", "documented_leakage"
        elif c in blocked:
            reason, status = "Identifier, grouping, survey design/weight or administrative metadata", "nonpredictive"
        else:
            reason = config["features"].get("exclude", {}).get(c, config["features"]["default_exclusion"])
            status = "excluded_by_review"
        evidence = config["features"].get("risk_evidence", {}).get(c, "not_asserted")
        decisions[c] = {"decision": status, "reason": reason, "risk_evidence": evidence, "source": variables[c].get("component"),
                        "semantic_type": variables[c]["semantic_type"]}
    metadata = {"schema_version": 1, "dataset_id": config["task"]["dataset_id"], "definition": deepcopy(config),
                "source_group_id": config["source"]["source_group_id"], "provenance": provenance or {},
                "target_dictionary": meta, "feature_dictionary": {c: variables[c] for c in features},
                "feature_decisions": decisions, "input_rows": len(frame), "retained_rows": len(X),
                "exclusion_counts": {str(k): int(v) for k, v in audit.exclusion_reason.value_counts().items()},
                "split": split_report, "identical_predictor_profile_excess_rows": (
                    duplicates if profile == features else int(X.duplicated().sum())),
                "exact_equivalent_predictor_pairs": duplicate_columns,
                "transformations": ["Configured eligibility and explicit target mapping only; predictor values unchanged"],
                "id_policy": "Source-group namespace plus respondent ID; otherwise checksummed source row position"}
    return ClassificationTask(config["task"]["dataset_id"], X, y,
                              {c: variables[c]["semantic_type"] for c in features}, metadata, groups,
                              splits, observations, audit, reasons.loc[X.index, features].copy()).validate()


def summarize(task):
    task.validate()
    counts = task.y.value_counts().sort_index()
    return {"dataset_id": task.dataset_id, "source": task.metadata["definition"]["source"]["name"],
            "release": task.metadata["definition"]["source"]["release"],
            "target": task.metadata["definition"]["target"]["variable"],
            "source_group_id": task.metadata["source_group_id"], "observations": len(task.X),
            "predictors": len(task.X.columns), "classes": len(counts),
            "class_counts": {str(k): int(v) for k, v in counts.items()},
            "class_proportions": {str(k): float(v / len(task.y)) for k, v in counts.items()},
            "missing_feature_values": int(task.X.isna().sum().sum()),
            "missing_by_feature": {c: int(v) for c, v in task.X.isna().sum().items()},
            "feature_types": dict(Counter(task.feature_types.values())),
            "train": int(task.splits.eq("train").sum()), "test": int(task.splits.eq("test").sum())}
