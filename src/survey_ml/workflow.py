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


def run_pipeline(survey_path, task_path, output_dir):
    survey_path, task_path = Path(survey_path).resolve(), Path(task_path).resolve()
    config = load_config(survey_path)
    ingestion = ingestion_settings(config, survey_path)
    harmonization = stage2_settings(config, survey_path)
    task_config, _ = load_definition(task_path)
    if (task_config["source"]["name"], task_config["source"]["release"]) != (config["survey"]["name"], config["survey"]["release"]):
        raise TaskError("Workflow source/release must agree across templates")
    root = Path(output_dir).resolve()
    if root.exists():
        raise TaskError("Workflow output directory already exists; choose a new directory")
    if root.is_relative_to(config["survey"]["raw_dir"]):
        raise TaskError("Workflow outputs cannot be inside raw sources")
    root.mkdir(parents=True)
    report = {"status": "running", "stages": {}, "template_hashes": {
        "survey": sha256(survey_path), "task": sha256(task_path)}}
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
        t = deepcopy(task_config)
        t["task"]["output_dir"] = str(root / "classification")
        t["source"].update(input_path=manifest2["standardized"]["path"], original_path=manifest1["output"]["path"],
                           missingness_path=manifest2["missingness_reasons"]["path"], dictionary_path=manifest2["dictionary"]["path"],
                           manifest_path=str(path2))
        stage3_path = root / "configs/classification.toml"
        write_toml(stage3_path, t)
        task = construct(stage3_path)
        destination = root / "classification" / task.dataset_id
        restored = load_task(destination)
        import pandas as pd
        pd.testing.assert_frame_equal(task.X, restored.X)
        pd.testing.assert_series_equal(task.splits, restored.splits)
        report["stages"]["classification"] = str(destination)
        report["tasks"] = write_inventory([task], root / "classification/inventory.json")
        report["status"] = "success"
    except Exception as exc:
        report.update(status="failed", error_type=type(exc).__name__)
        raise
    finally:
        write_json(root / "workflow.json", report)
    return report, root / "workflow.json"
