"""Reproducible Stages 1-3 orchestration with explicit manifest handoff.

All outputs go to a fresh directory. Templates and earlier artifacts are read-only;
generated configs record every resolved input/output binding for separate reruns.
"""

from copy import deepcopy
import json
from pathlib import Path

from survey_ml.config import load_config
from survey_ml.ingestion.settings import ingestion_settings
from survey_ml.ingestion.pipeline import run_ingestion
from survey_ml.ingestion.io import sha256, write_json
from survey_ml.harmonization.settings import stage2_settings
from survey_ml.harmonization.pipeline import run_harmonization
from survey_ml.classification.settings import load_definition
from survey_ml.classification.pipeline import construct, write_inventory
from survey_ml.classification.storage import load_task
from survey_ml.classification.model import TaskError


def write_toml(path, config):
    """Serialize this project's JSON-like TOML schema, including arrays of tables."""
    lines = []

    def literal(value):
        if isinstance(value, Path):
            value = str(value)
        return json.dumps(value, ensure_ascii=False, allow_nan=False)

    def table(name, values, array=False):
        if name:
            lines.append(("[[" if array else "[") + name + ("]]" if array else "]"))
        children = []
        for key, value in values.items():
            full = name + "." + literal(key) if name else literal(key)
            if isinstance(value, dict):
                children.append((full, value, False))
            elif isinstance(value, list) and value and isinstance(value[0], dict):
                children.extend((full, item, True) for item in value)
            else:
                lines.append(literal(key) + " = " + literal(value))
        for child in children:
            table(*child)

    table("", config)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_release_pipeline(survey_path, task_paths, output_dir):
    """Prepare one survey release once, then construct one or more task bundles.

    ``task_paths`` are reviewed task-definition templates for the same survey
    release.  Their source-artifact paths are deliberately replaced with the
    manifests produced in this fresh workflow, rather than relying on paths or
    timestamps from an earlier machine's preparation run.
    """
    survey_path = Path(survey_path).resolve()
    task_paths = [Path(path).resolve() for path in task_paths]
    if not task_paths:
        raise TaskError("At least one task definition is required")
    config = load_config(survey_path)
    ingestion = ingestion_settings(config, survey_path)
    harmonization = stage2_settings(config, survey_path)
    task_configs = []
    for task_path in task_paths:
        task_config, _ = load_definition(task_path)
        if (task_config["source"]["name"], task_config["source"]["release"]) != (
            config["survey"]["name"], config["survey"]["release"]
        ):
            raise TaskError("Workflow source/release must agree across templates")
        task_configs.append((task_path, task_config))
    dataset_ids = [task_config["task"]["dataset_id"] for _, task_config in task_configs]
    if len(dataset_ids) != len(set(dataset_ids)):
        raise TaskError("Task definitions must have distinct dataset IDs")
    root = Path(output_dir).resolve()
    if root.exists():
        raise TaskError("Workflow output directory already exists; choose a new directory")
    if root.is_relative_to(config["survey"]["raw_dir"]):
        raise TaskError("Workflow outputs cannot be inside raw sources")
    root.mkdir(parents=True)
    report = {"status": "running", "stages": {}, "template_hashes": {
        "survey": sha256(survey_path),
        "tasks": {str(path): sha256(path) for path, _ in task_configs},
    }}
    try:
        c = deepcopy(config)
        c["ingestion"].update(output_dir=str(root / "ingested"), report_dir=str(root / "reports/ingestion"),
                              inventory_path=str(ingestion["inventory_path"]))
        h = c["harmonization"]
        h.update(input_path=str(root / "ingested" / (ingestion["dataset_id"] + ".parquet")),
                 source_manifest=str(harmonization["source_manifest"]),
                 output_dir=str(root / "standardized"), report_dir=str(root / "reports/harmonization"),
                 dictionary_path=str(root / "metadata/dictionary.json"), rules_path=str(harmonization["rules_path"]),
                 documents=[{**d, "path": str(d["path"])} for d in harmonization["documents"]])
        stage1_path = root / "configs/ingestion.toml"
        write_toml(stage1_path, c)
        manifest1, path1 = run_ingestion(load_config(stage1_path), stage1_path)
        report["stages"]["ingestion"] = str(path1)
        h["source_manifest"] = str(path1)
        stage2_path = root / "configs/harmonization.toml"
        write_toml(stage2_path, c)
        manifest2, path2 = run_harmonization(load_config(stage2_path), stage2_path)
        report["stages"]["harmonization"] = str(path2)
        tasks, destinations = [], {}
        for template_path, task_config in task_configs:
            t = deepcopy(task_config)
            t["task"]["output_dir"] = str(root / "classification")
            t["source"].update(input_path=manifest2["standardized"]["path"], original_path=manifest1["output"]["path"],
                               missingness_path=manifest2["missingness_reasons"]["path"], dictionary_path=manifest2["dictionary"]["path"],
                               manifest_path=str(path2))
            stage3_path = root / "configs" / f"{t['task']['dataset_id']}.toml"
            write_toml(stage3_path, t)
            task = construct(stage3_path)
            destination = root / "classification" / task.dataset_id
            restored = load_task(destination)
            import pandas as pd
            pd.testing.assert_frame_equal(task.X, restored.X)
            pd.testing.assert_series_equal(task.splits, restored.splits)
            tasks.append(task)
            destinations[task.dataset_id] = str(destination)
        if len(tasks) == 1:
            # Preserve the original generated-config name and report contract.
            write_toml(root / "configs/classification.toml", deepcopy(task_configs[0][1]) | {
                "task": {**task_configs[0][1]["task"], "output_dir": str(root / "classification")},
                "source": {**task_configs[0][1]["source"], "input_path": manifest2["standardized"]["path"],
                           "original_path": manifest1["output"]["path"], "missingness_path": manifest2["missingness_reasons"]["path"],
                           "dictionary_path": manifest2["dictionary"]["path"], "manifest_path": str(path2)},
            })
            report["stages"]["classification"] = destinations[tasks[0].dataset_id]
        else:
            report["stages"]["classification"] = str(root / "classification")
        report["task_bundles"] = destinations
        report["tasks"] = write_inventory(tasks, root / "classification/inventory.json")
        report["status"] = "success"
    except Exception as exc:
        report.update(status="failed", error_type=type(exc).__name__)
        raise
    finally:
        write_json(root / "workflow.json", report)
    return report, root / "workflow.json"


def run_pipeline(survey_path, task_path, output_dir):
    """Prepare one release and one task (backward-compatible convenience API)."""
    return run_release_pipeline(survey_path, [task_path], output_dir)
