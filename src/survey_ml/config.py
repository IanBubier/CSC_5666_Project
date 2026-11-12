"""Load and validate configuration without reading survey data."""

from pathlib import Path
import tomllib


class ConfigurationError(ValueError):
    """A configuration could not be read or does not meet the schema."""


def load_config(path: Path) -> dict:
    """Validate required fields; resolve data paths against the config directory."""
    path = Path(path).resolve()
    try:
        with path.open("rb") as stream:
            config = tomllib.load(stream)
    except (OSError, ValueError) as exc:
        raise ConfigurationError(f"Cannot read configuration {path}: {exc}") from exc

    if type(config.get("schema_version")) is not int or config["schema_version"] != 1:
        raise ConfigurationError("schema_version must be integer 1")
    for section, keys in {
        "survey": ("name", "release", "raw_dir"),
        "experiment": ("name", "random_seed"),
    }.items():
        values = config.get(section)
        if not isinstance(values, dict):
            raise ConfigurationError(f"Missing [{section}] table")
        for key in keys:
            value = values.get(key)
            if key == "random_seed":
                if type(value) is not int or not 0 <= value <= 2**32 - 1:
                    raise ConfigurationError("experiment.random_seed must be an integer in [0, 2**32 - 1]")
            elif not isinstance(value, str) or not value.strip():
                raise ConfigurationError(f"{section}.{key} must be a nonempty string")
    config["survey"]["raw_dir"] = (path.parent / config["survey"]["raw_dir"]).resolve()
    if "ingestion" in config:
        from survey_ml.ingestion.settings import ingestion_settings

        ingestion_settings(config, path)
    if "harmonization" in config:
        from survey_ml.harmonization.settings import stage2_settings

        stage2_settings(config, path)
    return config
