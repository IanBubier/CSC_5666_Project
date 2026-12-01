"""TOML task definitions; paths resolve relative to the configuration file."""

from pathlib import Path
import re
import tomllib

from survey_ml.classification.model import TaskError
from survey_ml.harmonization.metadata import code_key


def validate_definition(config):
    for section in ("task", "source", "target", "features", "split"):
        if not isinstance(config.get(section), dict):
            raise TaskError(f"Missing [{section}] task configuration")
    for field in ("dataset_id", "version", "population", "relationship", "survey_design"):
        if not isinstance(config["task"].get(field), str) or not config["task"][field].strip():
            raise TaskError(f"task.{field} must be nonempty text")
    if not re.fullmatch(r"[a-z0-9][a-z0-9_]*", config["task"]["dataset_id"]):
        raise TaskError("Invalid dataset_id")
    for field in ("name", "release", "source_group_id"):
        if not isinstance(config["source"].get(field), str) or not config["source"][field]:
            raise TaskError(f"source.{field} is required")
    target = config["target"]
    for field in ("variable", "meaning", "label_kind", "documentation_url"):
        if not isinstance(target.get(field), str) or not target[field]:
            raise TaskError(f"target.{field} is required")
    mapping = target.get("mapping", {})
    if not isinstance(mapping, dict) or not mapping or any(type(v) is not int for v in mapping.values()) or len(set(mapping.values())) < 2:
        raise TaskError("Target mapping must specify at least two integer classes")
    if len({code_key(k) for k in mapping}) != len(mapping):
        raise TaskError("Target mapping contains equivalent source codes")
    excluded = target.get("excluded_codes", {})
    if not isinstance(excluded, dict):
        raise TaskError("target.excluded_codes must map source codes to exclusion reasons")
    if set(map(code_key, excluded)) & set(map(code_key, mapping)):
        raise TaskError("Target mapped and excluded codes overlap")
    if any(not isinstance(v, str) or not v for v in excluded.values()):
        raise TaskError("Each excluded target code needs a reason")
    if target.get("missing_policy") != "exclude" or target.get("unmapped_policy") != "error":
        raise TaskError("Explicit missing_policy=exclude and unmapped_policy=error are required")
    features = config["features"]
    if type(features.get("reject_tiny_numeric", False)) is not bool:
        raise TaskError("features.reject_tiny_numeric must be boolean; use only for a reviewed source-quality restriction")
    for field in ("dependencies",):
        if not isinstance(target.get(field, []), list) or any(not isinstance(v, str) for v in target.get(field, [])):
            raise TaskError(f"target.{field} must be a list of column names")
    if not isinstance(features.get("exclude", {}), dict) or any(not isinstance(v, str) or not v for v in features.get("exclude", {}).values()):
        raise TaskError("features.exclude must give a reason for each excluded column")
    risk_evidence = features.get("risk_evidence", {})
    if not isinstance(risk_evidence, dict) or any(v not in {"documented_leakage", "suspected_leakage", "representation_issue", "redundant_representation"}
                                               for v in risk_evidence.values()):
        raise TaskError("Invalid feature risk_evidence classification")
    include = features.get("include")
    if not isinstance(include, list) or not include or any(not isinstance(c, str) for c in include) or len(set(include)) != len(include):
        raise TaskError("features.include must explicitly list unique predictors")
    blocked = {target["variable"], *target.get("dependencies", []), *features.get("exclude", {})}
    if blocked.intersection(include):
        raise TaskError("Predictor inclusion overlaps target, dependencies, or exclusions")
    for field in ("rationale", "default_exclusion", "leakage_review"):
        if not isinstance(features.get(field), str) or not features[field]:
            raise TaskError(f"features.{field} must document selection decisions")
    split = config["split"]
    profile = split.get("profile_columns", include)
    if (not isinstance(profile, list) or not profile or any(c not in include for c in profile)
            or len(set(profile)) != len(profile)):
        raise TaskError("split.profile_columns must be a nonempty list of unique selected predictors")
    groups = split.get("group_columns", [])
    if not isinstance(groups, list) or any(not isinstance(c, str) for c in groups) or len(set(groups)) != len(groups):
        raise TaskError("split.group_columns must list unique column names")
    if split.get("method") not in {"stratified", "group_stratified"}:
        raise TaskError("split.method must be stratified or group_stratified")
    if type(split.get("seed")) is not int or not 0 <= split["seed"] < 2**32:
        raise TaskError("split.seed must be an integer in [0, 2**32)")
    if type(split.get("test_size")) not in (float, int) or not 0 < split["test_size"] < 1:
        raise TaskError("split.test_size must be between zero and one")
    if split.get("group_columns") and split["method"] != "group_stratified":
        raise TaskError("Configured groups require group_stratified splitting")
    if not isinstance(config.get("eligibility", []), list):
        raise TaskError("eligibility must be an array of rule tables")
    for rule in config.get("eligibility", []):
        if not isinstance(rule, dict) or not rule.get("column") or not rule.get("reason"):
            raise TaskError("Eligibility rules require column and reason")
        if rule.get("operator") not in {"ge", "le", "in"} or "value" not in rule:
            raise TaskError("Eligibility supports ge, le, or in with explicit value")
        if rule["operator"] == "in" and not isinstance(rule["value"], list):
            raise TaskError("Eligibility in requires a list")
        if rule["operator"] != "in" and type(rule["value"]) not in (int, float):
            raise TaskError("Numeric eligibility threshold required")
    return config


def load_definition(path):
    path = Path(path).resolve()
    try:
        with path.open("rb") as stream:
            config = validate_definition(tomllib.load(stream))
    except (OSError, ValueError) as exc:
        raise TaskError(f"Cannot load task definition {path}: {exc}") from exc
    paths = {}
    for key in ("input_path", "dictionary_path", "missingness_path", "manifest_path", "original_path"):
        value = config["source"].get(key)
        if not isinstance(value, str) or not value:
            raise TaskError(f"source.{key} is required for audited file construction")
        paths[key] = (path.parent / value).resolve()
    output = config["task"].get("output_dir")
    if not isinstance(output, str) or not output:
        raise TaskError("task.output_dir is required")
    paths["output_dir"] = (path.parent / output).resolve()
    # No task may write into a source directory or a parent of a source input.
    for key, value in paths.items():
        if key == "output_dir":
            continue
        if paths["output_dir"].is_relative_to(value.parent) or value.is_relative_to(paths["output_dir"]):
            raise TaskError("Task output must be separate from all source input directories")
    return config, paths


def list_definitions(directory):
    result, ids, outputs, sources = [], set(), set(), {}
    for path in sorted(Path(directory).glob("*.toml")):
        config, paths = load_definition(path)
        identity = config["task"]["dataset_id"]
        output = paths["output_dir"] / identity
        if identity in ids or output in outputs:
            raise TaskError("Task configurations must have unique dataset IDs and output paths")
        ids.add(identity)
        outputs.add(output)
        group = config["source"]["source_group_id"]
        source = (config["source"]["name"], config["source"]["release"])
        if group in sources and sources[group] != source:
            raise TaskError("A source_group_id cannot refer to different sources/releases")
        sources[group] = source
        result.append((path, config, paths))
    if not result:
        raise TaskError(f"No task configurations in {directory}")
    return result
