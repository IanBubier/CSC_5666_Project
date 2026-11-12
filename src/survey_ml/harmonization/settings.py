"""Validated TOML rules and paths for Stage 2."""

import math
from pathlib import Path

from survey_ml.config import ConfigurationError
from survey_ml.harmonization.metadata import PROTECTED, REASONS, TYPES


def stage2_settings(config, config_path):
    value = config.get("harmonization")
    if not isinstance(value, dict):
        raise ConfigurationError("Missing [harmonization] settings")
    settings = dict(value)
    for field in ("input_path", "source_manifest", "output_dir", "report_dir", "dictionary_path", "rules_path"):
        if not isinstance(settings.get(field), str) or not settings[field].strip():
            raise ConfigurationError(f"harmonization.{field} must be a nonempty path")
        settings[field] = (Path(config_path).resolve().parent / settings[field]).resolve()
    raw = Path(config["survey"]["raw_dir"]).resolve()
    if settings["dictionary_path"] in {settings["source_manifest"], settings["rules_path"], Path(config_path).resolve()}:
        raise ConfigurationError("Dictionary output must not overwrite configuration or provenance inputs")
    for field in ("output_dir", "report_dir", "dictionary_path"):
        target = settings[field]
        if target.is_relative_to(raw) or target.is_relative_to(settings["input_path"].parent):
            raise ConfigurationError("Stage 2 outputs must be outside raw and Stage 1 directories")
    docs = settings.get("documents", [])
    if not isinstance(docs, list):
        raise ConfigurationError("harmonization.documents must be an array of tables")
    settings["documents"] = []
    for document in docs:
        if not isinstance(document, dict) or any(not isinstance(document.get(k), str) or not document[k] for k in ("component", "path", "format", "url")):
            raise ConfigurationError("Each documentation entry needs component, path, format, and url")
        if document["format"] not in {"nhanes_html", "nhis_sas", "nhis_pdf", "variable_json"}:
            raise ConfigurationError("Unsupported Stage 2 documentation format")
        item = dict(document)
        item["path"] = (Path(config_path).resolve().parent / item["path"]).resolve()
        settings["documents"].append(item)
    return settings


def validate_rules(rules):
    if rules.get("schema_version") != 1 or type(rules.get("schema_version")) is not int:
        raise ConfigurationError("Harmonization rules require schema_version = 1")
    if not isinstance(rules.get("variables", {}), dict):
        raise ConfigurationError("rules.variables must be a table")
    for name, rule in rules.get("variables", {}).items():
        if not isinstance(rule, dict) or not isinstance(rule.get("justification"), str) or not rule["justification"].strip():
            raise ConfigurationError(f"Every override needs a documented justification: {name}")
        allowed = {"justification", "documentation_url", "semantic_type", "units", "category_order", "category_map",
                   "unit_conversion", "structural_missing_when"}
        if set(rule) - allowed:
            raise ConfigurationError(f"Unknown harmonization rule fields for {name}")
        if rule.get("semantic_type", "unknown") not in TYPES:
            raise ConfigurationError(f"Unsupported semantic type for {name}")
        if rule.get("semantic_type") in PROTECTED and set(rule) & {"category_map", "category_order", "unit_conversion", "structural_missing_when"}:
            raise ConfigurationError(f"Identifier/design/administrative variables cannot be transformed: {name}")
        if "category_order" in rule:
            order = rule["category_order"]
            if not isinstance(order, list) or not all(isinstance(x, str) for x in order) or len(order) != len(set(order)):
                raise ConfigurationError(f"category_order must contain unique string codes: {name}")
        if "category_map" in rule:
            mapping = rule["category_map"]
            if not isinstance(mapping, dict) or not all(isinstance(v, str) for v in mapping.values()) or len(set(mapping.values())) != len(mapping):
                raise ConfigurationError(f"category_map must be a one-to-one mapping to string labels: {name}")
        conversion = rule.get("unit_conversion")
        if conversion is not None:
            if not isinstance(conversion, dict) or set(conversion) != {"from", "to", "factor", "offset"}:
                raise ConfigurationError(f"Unit conversion needs from/to/factor/offset: {name}")
            if any(type(conversion[k]) not in (int, float) or not math.isfinite(conversion[k]) for k in ("factor", "offset")) or conversion["factor"] == 0:
                raise ConfigurationError(f"Unit conversion coefficients must be finite with nonzero factor: {name}")
        condition = rule.get("structural_missing_when")
        if condition is not None and (not isinstance(condition, dict) or set(condition) != {"column", "equals"}
                                      or not all(isinstance(v, str) and v for v in condition.values())):
            raise ConfigurationError(f"Structural condition must be explicit column/equals strings: {name}")
    return rules
