"""Stage 1 settings layered onto the Stage 0 TOML contract."""

from copy import deepcopy
from pathlib import Path
import re
from urllib.parse import urlparse

from survey_ml.config import ConfigurationError


def official_url(value):
    parsed = urlparse(value)
    return (parsed.scheme == "https" and parsed.hostname is not None
            and (parsed.hostname == "cdc.gov" or parsed.hostname.endswith(".cdc.gov"))
            and parsed.username is None and parsed.password is None and parsed.port in (None, 443))


def ingestion_settings(config, config_path):
    settings = deepcopy(config.get("ingestion"))
    if not isinstance(settings, dict):
        raise ConfigurationError("Missing [ingestion] configuration")
    for key in ("dataset_id", "base_component", "output_dir", "report_dir", "inventory_path"):
        if not isinstance(settings.get(key), str) or not settings[key].strip():
            raise ConfigurationError(f"ingestion.{key} must be a nonempty string")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", settings["dataset_id"]):
        raise ConfigurationError("ingestion.dataset_id must contain only letters, numbers, underscores, or hyphens")
    for key in ("output_dir", "report_dir", "inventory_path"):
        settings[key] = (Path(config_path).resolve().parent / settings[key]).resolve()
    raw_dir = Path(config["survey"]["raw_dir"]).resolve()
    if settings["output_dir"].is_relative_to(raw_dir) or settings["report_dir"].is_relative_to(raw_dir):
        raise ConfigurationError("Generated output/report directories must be outside the raw source directory")
    if settings.get("collision_policy", "error") not in ("error", "prefix"):
        raise ConfigurationError("ingestion.collision_policy must be error or prefix")
    settings.setdefault("collision_policy", "error")
    components = settings.get("components")
    if not isinstance(components, list) or not components:
        raise ConfigurationError("ingestion.components must be a nonempty array of tables")
    names, filenames = set(), set()
    for component in components:
        if not isinstance(component, dict):
            raise ConfigurationError("Each component must be a table")
        for key in ("id", "filename", "format", "structure", "documentation_url"):
            if not isinstance(component.get(key), str) or not component[key].strip():
                raise ConfigurationError(f"component.{key} must be a nonempty string")
        name, filename = component["id"], component["filename"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in names:
            raise ConfigurationError("Component IDs must be unique simple names")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", filename) or filename in {".", ".."} or filename in filenames:
            raise ConfigurationError("Component filenames must be unique basenames")
        names.add(name)
        filenames.add(filename)
        if component["format"] not in ("xpt", "csv", "csv_zip", "parquet"):
            raise ConfigurationError(f"Unsupported format for {name}")
        if component["structure"] not in ("respondent", "repeated", "candidate", "lookup"):
            raise ConfigurationError(f"Unsupported structure for {name}")
        for field in ("url", "documentation_url"):
            if config["survey"]["name"] == "tabular_csv":
                if field == "url" and component.get(field):
                    raise ConfigurationError("tabular_csv is local-only; remote acquisition is unsupported")
                continue
            if component.get(field) is not None:
                try:
                    valid = official_url(component[field])
                except (ValueError, TypeError):
                    valid = False
                if not valid:
                    raise ConfigurationError(f"{name}.{field} must be an official HTTPS CDC URL")
        if "sha256" in component and not re.fullmatch(r"[a-fA-F0-9]{64}", str(component["sha256"])):
            raise ConfigurationError(f"{name}.sha256 must be 64 hexadecimal characters")
        for field in ("expected_bytes", "expected_rows"):
            if field in component and (type(component[field]) is not int or component[field] <= 0):
                raise ConfigurationError(f"{name}.{field} must be a positive integer")
    if settings["base_component"] not in names:
        raise ConfigurationError("base_component must identify a configured component")
    return settings
