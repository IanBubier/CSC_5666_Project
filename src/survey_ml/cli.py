"""Survey source ingestion and validation; later research stages remain reserved."""

import argparse
import logging
import json
from pathlib import Path

from survey_ml import __version__
from survey_ml.config import ConfigurationError, load_config

LOGGER = logging.getLogger(__name__)
STAGES = (
    "ingestion", "harmonization", "classification", "metafeatures",
    "benchmarking", "meta-selection",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate-config", help="Validate configuration; does not read data")
    validate.add_argument("--config", type=Path, required=True)
    run = commands.add_parser("run", help="Run a pipeline stage; ingestion is implemented")
    run.add_argument("stage", choices=STAGES)
    run.add_argument("--config", type=Path, required=True)
    for name in ("inspect-config", "list-components", "inventory", "download", "validate-source", "assemble", "export"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path, required=True)
        if name == "inventory":
            command.add_argument("--refresh", action="store_true", help="Refresh the inventory from CDC")
        if name in ("download", "validate-source", "assemble", "export"):
            command.add_argument("--component", action="append", help="Select component ID; repeat as needed; base always included")
            command.add_argument("--download", action="store_true", help="Download missing sources")
            command.add_argument("--refresh", action="store_true", help="Explicitly retrieve again, preserving original bytes")
    run.add_argument("--component", action="append")
    run.add_argument("--download", action="store_true")
    run.add_argument("--refresh", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(name)s: %(message)s")
    try:
        config = load_config(args.config)
    except ConfigurationError as exc:
        LOGGER.error("%s", exc)
        return 2
    if args.command == "validate-config":
        print(f"Configuration valid: {args.config.resolve()}")
        return 0
    if args.command == "run" and args.stage != "ingestion":
        LOGGER.error("Stage '%s' is not implemented. Only ingestion is available.", args.stage)
        return 2
    from survey_ml.ingestion.errors import IngestionError
    from survey_ml.ingestion.inventory import refresh_inventory
    from survey_ml.ingestion.pipeline import run_ingestion
    from survey_ml.ingestion.settings import ingestion_settings

    try:
        settings = ingestion_settings(config, args.config)
        if args.command == "inspect-config":
            print(json.dumps({**config, "ingestion": settings}, indent=2, default=str))
        elif args.command == "list-components":
            print(json.dumps(settings["components"], indent=2))
        elif args.command == "inventory":
            if args.refresh:
                value = refresh_inventory(config["survey"]["name"], config["survey"]["release"], settings["inventory_path"])
            else:
                value = json.loads(settings["inventory_path"].read_text(encoding="utf-8"))
            print(json.dumps(value, indent=2))
        else:
            action = {"run": "export", "validate-source": "validate"}.get(args.command, args.command)
            manifest, path = run_ingestion(config, args.config, action=action,
                                           components=args.component, download=args.download, refresh=args.refresh)
            print(f"{manifest['status']}: {path}")
        return 0
    except (ConfigurationError, IngestionError, OSError, ValueError) as exc:
        LOGGER.error("%s", exc)
        return 2
