"""Thin CLI dispatch for classification definitions and saved bundles."""

import json
from pathlib import Path
from survey_ml.classification.build import summarize
from survey_ml.classification.pipeline import construct, write_inventory
from survey_ml.classification.settings import list_definitions, load_definition
from survey_ml.classification.storage import load_task
from survey_ml.classification.model import TaskError

COMMANDS = {"list-tasks", "validate-task", "build-task", "build-tasks", "task-summary", "validate-task-data", "inspect-task", "task-inventory"}


def add_commands(commands):
    for name in sorted(COMMANDS):
        command = commands.add_parser(name)
        if name in {"list-tasks", "build-tasks"}:
            command.add_argument("--config-dir", type=Path, default=Path("configs/classification"))
        elif name in {"validate-task", "build-task"}:
            command.add_argument("--config", type=Path, required=True)
        elif name == "task-inventory":
            command.add_argument("--task-dir", type=Path, action="append", required=True)
            command.add_argument("--output", type=Path, required=True)
        else:
            command.add_argument("--task-dir", type=Path, required=True)


def execute(args):
    if args.command == "list-tasks":
        result = [{"dataset_id": c["task"]["dataset_id"], "config": str(p)} for p, c, _ in list_definitions(args.config_dir)]
    elif args.command == "validate-task":
        config, _ = load_definition(args.config)
        result = {"valid_definition": config["task"]["dataset_id"], "input_data_checked": False}
    elif args.command in {"build-task", "run"}:
        if args.command == "run" and (args.component or args.download or args.refresh):
            raise TaskError("Classification uses local standardized tables; ingestion flags are unsupported")
        result = summarize(construct(args.config))
    elif args.command == "build-tasks":
        definitions = list_definitions(args.config_dir)
        for _, c, paths in definitions:
            if (paths["output_dir"] / c["task"]["dataset_id"]).exists():
                raise TaskError("One or more outputs already exist; use new versioned output locations")
        tasks = [construct(p) for p, _, _ in definitions]
        roots = {paths["output_dir"] for _, _, paths in definitions}
        result = [summarize(task) for task in tasks]
        for root in roots:
            write_inventory([t for t, (_, _, paths) in zip(tasks, definitions) if paths["output_dir"] == root], root / "inventory.json")
    elif args.command == "task-inventory":
        result = write_inventory([load_task(path) for path in args.task_dir], args.output)
    else:
        task = load_task(args.task_dir)
        result = task.metadata if args.command == "inspect-task" else summarize(task)
    print(json.dumps(result, indent=2))
    return 0
