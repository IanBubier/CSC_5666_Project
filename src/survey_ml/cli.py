"""Survey ingestion, harmonization, and auditable classification tasks."""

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
    run = commands.add_parser("run", help="Run ingestion, harmonization, or classification")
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
    for name in ("variable-dictionary", "inspect-variable", "validate-types", "missingness-report", "export-standardized"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path, required=True)
        if name == "inspect-variable":
            command.add_argument("--variable", required=True)
    compare = commands.add_parser("compare-schemas", help="Compare metadata only; never combine records")
    compare.add_argument("--left", type=Path, required=True)
    compare.add_argument("--right", type=Path, required=True)
    compare.add_argument("--mappings", type=Path, help="TOML file containing [[mappings]]")
    prototype = commands.add_parser("run-prototype", help="Benchmark Random Forest/GaussianNB and build the prototype selector")
    prototype.add_argument("--task-dir", type=Path, action="append", required=True)
    prototype.add_argument("--output-dir", type=Path, required=True)
    prototype.add_argument("--folds", type=int, default=5)
    prototype.add_argument("--seed", type=int, default=42)
    prototype.add_argument("--selection-metric", choices=("roc_auc", "balanced_accuracy"), default="roc_auc")
    selector = commands.add_parser("rerun-selector", help="Fit a selector from saved Stage 4 benchmark artifacts")
    selector.add_argument("--prototype-dir", type=Path, required=True)
    selector.add_argument("--output-dir", type=Path, required=True)
    selector.add_argument("--selection-metric", choices=("roc_auc", "balanced_accuracy"), required=True)
    grouped_selector = commands.add_parser("evaluate-selector", help="Evaluate a selector on held-out survey-release groups")
    grouped_selector.add_argument("--task-collection-dir", type=Path, required=True)
    grouped_selector.add_argument("--prototype-dir", type=Path, required=True)
    grouped_selector.add_argument("--output-dir", type=Path, required=True)
    grouped_selector.add_argument("--selection-metric", choices=("roc_auc", "balanced_accuracy"), required=True)
    grouped_selector.add_argument("--feature-set", choices=("all", "hypothesis_core"), default="all")
    grouped_selector.add_argument("--classifier-set", choices=("rf_nb", "lr_nb", "lr_shallow_rf_xgboost", "all_four"), default="rf_nb")
    grouped_selector.add_argument("--additional-performance-dir", type=Path, action="append")
    grouped_selector.add_argument("--descriptor-artifact-dir", type=Path,
                                  help="Existing checksum-verified grouped-evaluation artifact whose task descriptors may be reused")
    extra_benchmark = commands.add_parser("benchmark-classifier", help="Benchmark one additional classifier over a task collection")
    extra_benchmark.add_argument("--task-collection-dir", type=Path, required=True)
    extra_benchmark.add_argument("--output-dir", type=Path, required=True)
    extra_benchmark.add_argument("--classifier", choices=("logistic_regression", "logistic_regression_weak_l2",
                                                            "logistic_regression_strong_l2", "logistic_regression_very_strong_l2",
                                                            "logistic_regression_pairwise_interactions",
                                                            "gaussian_nb_smoothed", "random_forest_shallow", "random_forest_depth6",
                                                            "random_forest_leaf5",
                                                            "xgboost_shallow"), required=True)
    extra_benchmark.add_argument("--folds", type=int, default=5)
    extra_benchmark.add_argument("--seed", type=int, default=42)
    calibration = commands.add_parser("evaluate-calibration", help="Evaluate saved-test probability quality for pre-specified classifiers")
    calibration.add_argument("--task-collection-dir", type=Path, required=True)
    calibration.add_argument("--output-dir", type=Path, required=True)
    calibration.add_argument("--classifier", choices=("gaussian_nb", "logistic_regression", "random_forest_shallow", "xgboost_shallow"),
                             action="append", required=True)
    calibration.add_argument("--seed", type=int, default=42)
    threshold_benchmark = commands.add_parser("benchmark-threshold", help="Evaluate fold-safe probability threshold selection for one classifier")
    threshold_benchmark.add_argument("--task-collection-dir", type=Path, required=True)
    threshold_benchmark.add_argument("--output-dir", type=Path, required=True)
    threshold_benchmark.add_argument("--classifier", choices=("xgboost_shallow",), required=True)
    threshold_benchmark.add_argument("--folds", type=int, default=5)
    threshold_benchmark.add_argument("--seed", type=int, default=42)
    associations = commands.add_parser("analyze-meta-associations", help="Associate task meta-features with relative base-classifier performance")
    associations.add_argument("--task-collection-dir", type=Path, required=True)
    associations.add_argument("--descriptor-artifact-dir", type=Path, required=True)
    associations.add_argument("--performance-dir", type=Path, action="append", required=True)
    associations.add_argument("--output-dir", type=Path, required=True)
    associations.add_argument("--reference-classifier", default="logistic_regression")
    associations.add_argument("--metric", choices=("roc_auc", "average_precision", "balanced_accuracy"), default="roc_auc")
    associations.add_argument("--seed", type=int, default=42)
    associations.add_argument("--bootstrap-replicates", type=int, default=1000)
    from survey_ml.classification.cli import COMMANDS, add_commands, execute
    add_commands(commands)
    workflow = commands.add_parser("run-pipeline", help="Run Stages 1-3 from local sources into a fresh directory")
    workflow.add_argument("--survey-config", type=Path, required=True)
    workflow.add_argument("--task-config", type=Path, required=True)
    workflow.add_argument("--output-dir", type=Path, required=True)
    release_workflow = commands.add_parser(
        "run-release-pipeline",
        help="Run Stages 1-2 once, then build multiple tasks for one survey release",
    )
    release_workflow.add_argument("--survey-config", type=Path, required=True)
    release_workflow.add_argument("--task-config", type=Path, action="append", required=True)
    release_workflow.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(name)s: %(message)s")
    if args.command == "run-pipeline":
        from survey_ml.workflow import run_pipeline
        try:
            _, path = run_pipeline(args.survey_config, args.task_config, args.output_dir)
            print(f"Workflow verified: {path}")
            return 0
        except (ValueError, OSError, KeyError) as exc:
            LOGGER.error("Workflow: %s", exc)
            return 2
    if args.command == "run-release-pipeline":
        from survey_ml.workflow import run_release_pipeline
        try:
            _, path = run_release_pipeline(args.survey_config, args.task_config, args.output_dir)
            print(f"Release workflow verified: {path}")
            return 0
        except (ValueError, OSError, KeyError) as exc:
            LOGGER.error("Release workflow: %s", exc)
            return 2
    if args.command == "run-prototype":
        from survey_ml.prototype import run
        try:
            print(json.dumps(run(args.task_dir, args.output_dir, folds=args.folds, seed=args.seed,
                                 selection_metric=args.selection_metric), indent=2))
            return 0
        except (ValueError, OSError, KeyError) as exc:
            LOGGER.error("Stage 4 prototype: %s", exc)
            return 2
    if args.command == "rerun-selector":
        from survey_ml.prototype import rerun_selector
        try:
            print(json.dumps(rerun_selector(args.prototype_dir, args.output_dir,
                                            selection_metric=args.selection_metric), indent=2))
            return 0
        except (ValueError, OSError, KeyError) as exc:
            LOGGER.error("Stage 4 selector rerun: %s", exc)
            return 2
    if args.command == "evaluate-selector":
        from survey_ml.meta_selection.runner import run_grouped_evaluation
        try:
            candidate_sets = {"rf_nb": ("random_forest", "gaussian_nb"),
                              "lr_nb": ("logistic_regression", "gaussian_nb"),
                              "lr_shallow_rf_xgboost": ("logistic_regression", "random_forest_shallow", "xgboost_shallow"),
                              "all_four": ("gaussian_nb", "logistic_regression", "random_forest_shallow", "xgboost_shallow")}
            print(json.dumps(run_grouped_evaluation(args.task_collection_dir, args.prototype_dir, args.output_dir,
                                                    selection_metric=args.selection_metric,
                                                    feature_set=args.feature_set, classifiers=candidate_sets[args.classifier_set],
                                                    additional_performance_dirs=args.additional_performance_dir,
                                                    descriptor_artifact_dir=args.descriptor_artifact_dir), indent=2))
            return 0
        except (ValueError, OSError, KeyError) as exc:
            LOGGER.error("Grouped selector evaluation: %s", exc)
            return 2
    if args.command == "benchmark-classifier":
        from survey_ml.benchmarking.runner import run_classifier_collection
        try:
            print(json.dumps(run_classifier_collection(args.task_collection_dir, args.output_dir,
                                                       classifier=args.classifier, folds=args.folds, seed=args.seed), indent=2))
            return 0
        except (ValueError, OSError, KeyError) as exc:
            LOGGER.error("Additional classifier benchmark: %s", exc)
            return 2
    if args.command == "evaluate-calibration":
        from survey_ml.benchmarking.runner import run_calibration_collection
        try:
            print(json.dumps(run_calibration_collection(args.task_collection_dir, args.output_dir,
                                                        classifiers=tuple(args.classifier), seed=args.seed), indent=2))
            return 0
        except (ValueError, ConfigurationError) as exc:
            LOGGER.error("Calibration evaluation: %s", exc)
            return 2
    if args.command == "benchmark-threshold":
        from survey_ml.benchmarking.runner import run_threshold_collection
        try:
            print(json.dumps(run_threshold_collection(args.task_collection_dir, args.output_dir,
                                                       classifier=args.classifier, folds=args.folds, seed=args.seed), indent=2))
            return 0
        except (ValueError, OSError, KeyError) as exc:
            LOGGER.error("Threshold benchmark: %s", exc)
            return 2
    if args.command == "analyze-meta-associations":
        from survey_ml.meta_selection.analysis_runner import run_descriptor_associations
        try:
            print(json.dumps(run_descriptor_associations(args.task_collection_dir, args.descriptor_artifact_dir,
                                                         args.performance_dir, args.output_dir,
                                                         reference_classifier=args.reference_classifier,
                                                         metric=args.metric, seed=args.seed,
                                                         bootstrap_replicates=args.bootstrap_replicates), indent=2))
            return 0
        except (ValueError, OSError, KeyError) as exc:
            LOGGER.error("Meta-feature association analysis: %s", exc)
            return 2
    if args.command in COMMANDS or (args.command == "run" and args.stage == "classification"):
        try:
            return execute(args)
        except (ValueError, OSError, KeyError) as exc:
            LOGGER.error("Stage 3: %s", exc)
            return 2
    if args.command == "compare-schemas":
        from survey_ml.harmonization.schema import compare_schemas
        import tomllib
        try:
            mappings = tomllib.loads(args.mappings.read_text(encoding="utf-8"))["mappings"] if args.mappings else None
            print(json.dumps(compare_schemas(json.loads(args.left.read_text(encoding="utf-8")), json.loads(args.right.read_text(encoding="utf-8")), mappings), indent=2))
            return 0
        except (ValueError, OSError, KeyError) as exc:
            LOGGER.error("Schema comparison failed: %s", exc)
            return 2
    try:
        config = load_config(args.config)
    except ConfigurationError as exc:
        LOGGER.error("%s", exc)
        return 2
    if args.command == "validate-config":
        print(f"Configuration valid: {args.config.resolve()}")
        return 0
    if args.command == "run" and args.stage not in {"ingestion", "harmonization", "classification"}:
        LOGGER.error("Stage '%s' is not implemented. Only ingestion, harmonization, and classification are available.", args.stage)
        return 2
    if args.command in {"variable-dictionary", "inspect-variable", "validate-types", "missingness-report", "export-standardized"} or (args.command == "run" and args.stage == "harmonization"):
        from survey_ml.harmonization.pipeline import generate_dictionary, run_harmonization
        from survey_ml.harmonization.settings import stage2_settings
        try:
            if args.command == "variable-dictionary":
                dictionary, path = generate_dictionary(config, args.config)
                print(f"Dictionary: {len(dictionary['variables'])} variables; {path}")
            elif args.command == "inspect-variable":
                path = stage2_settings(config, args.config)["dictionary_path"]
                dictionary = json.loads(path.read_text(encoding="utf-8"))
                print(json.dumps(dictionary["variables"][args.variable], indent=2))
            else:
                if args.command == "run" and (args.download or args.refresh or args.component):
                    raise ValueError("Stage 2 uses the complete Stage 1 table; ingestion-only flags are not supported")
                manifest, path = run_harmonization(config, args.config, export=args.command in {"run", "export-standardized"})
                print(f"{manifest['status']}: {path}")
            return 0
        except (ValueError, OSError, KeyError) as exc:
            LOGGER.error("Stage 2: %s", exc)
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
