"""File/provenance orchestration; source inputs are read-only."""

from datetime import datetime, timezone
from importlib.metadata import version
import json
import logging
from pathlib import Path
import platform
import subprocess
import pandas as pd
from survey_ml.classification.build import build_task, summarize
from survey_ml.classification.model import TaskError
from survey_ml.classification.settings import load_definition
from survey_ml.classification.storage import save_task
from survey_ml.ingestion.io import sha256, write_json

LOGGER = logging.getLogger(__name__)


def construct(path, *, export=True):
    config, paths = load_definition(path)
    hashes = {key: sha256(value) for key, value in paths.items() if key != "output_dir"}
    manifest = json.loads(paths["manifest_path"].read_text(encoding="utf-8"))
    if manifest.get("stage") != 2 or manifest.get("status") != "success":
        raise TaskError("Construction requires a successful Stage 2 provenance manifest")
    for key, field in (("input_path", "standardized"), ("dictionary_path", "dictionary"), ("missingness_path", "missingness_reasons")):
        if hashes[key] != manifest[field]["sha256"]:
            raise TaskError(f"Stage 2 checksum mismatch for {key}")
    if hashes["original_path"] != manifest["input_sha256"]:
        raise TaskError("Original target audit table differs from Stage 2 input checksum")
    if config["source"]["name"] != manifest["source"] or config["source"]["release"] != manifest["release"]:
        raise TaskError("Configured source/release disagree with Stage 2 provenance")
    frame = pd.read_parquet(paths["input_path"])
    original = pd.read_parquet(paths["original_path"])
    if frame.shape != original.shape or list(frame) != list(original) or not frame.index.equals(original.index):
        raise TaskError("Original and standardized tables do not have identical schema/row alignment")
    identifier = config["source"].get("identifier")
    if identifier and not original[identifier].equals(frame[identifier]):
        raise TaskError("Original and standardized respondent identifiers do not match")
    dictionary = json.loads(paths["dictionary_path"].read_text(encoding="utf-8"))
    reasons = pd.read_parquet(paths["missingness_path"])
    revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=False)
    provenance = {"input_sha256": hashes["input_path"], "input_hashes": hashes,
                  "input_paths": config["source"], "config_sha256": sha256(path),
                  "python": platform.python_version(), "git_revision": revision.stdout.strip(),
                  "git_dirty": bool(dirty.stdout.strip()), "created_utc": datetime.now(timezone.utc).isoformat(),
                  "dependencies": {p: version(p) for p in ("survey-ml", "pandas", "numpy", "scipy", "scikit-learn", "pyarrow")}}
    task = build_task(frame, dictionary, config, reasons=reasons,
                      original_target=original[config["target"]["variable"]], provenance=provenance)
    for key, digest in hashes.items():
        if sha256(paths[key]) != digest:
            raise TaskError("Source input changed during task construction")
    task.metadata["source_inputs_unchanged"] = True
    if export:
        save_task(task, paths["output_dir"] / task.dataset_id)
    LOGGER.info("Validated task %s: %d observations, %d predictors", task.dataset_id, len(task.X), len(task.X.columns))
    return task


def write_inventory(tasks, path):
    rows = [summarize(task) for task in tasks]
    if len({r["dataset_id"] for r in rows}) != len(rows):
        raise TaskError("Inventory contains duplicate task identifiers")
    write_json(Path(path), {"schema_version": 1, "tasks": rows})
    return rows
