"""Command-line interface; pipeline execution is deliberately not implemented."""

import argparse
import logging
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
    run = commands.add_parser("run", help="Reserved stage interface; currently exits with code 2")
    run.add_argument("stage", choices=STAGES)
    run.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(name)s: %(message)s")
    try:
        load_config(args.config)
    except ConfigurationError as exc:
        LOGGER.error("%s", exc)
        return 2
    if args.command == "validate-config":
        print(f"Configuration valid: {args.config.resolve()}")
        return 0
    LOGGER.error("Stage '%s' is not implemented. This release provides project setup only.", args.stage)
    return 2
