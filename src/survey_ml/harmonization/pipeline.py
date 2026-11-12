"""Stage 2 orchestration: immutable inputs, complete metadata, audited outputs."""

from datetime import datetime, timezone
from importlib.metadata import version
import json
import logging
from pathlib import Path
import platform
import subprocess
import tomllib
from uuid import uuid4

import pandas as pd

from survey_ml.harmonization.dictionary import build_dictionary
from survey_ml.harmonization.metadata import HarmonizationError, PROTECTED, coverage
from survey_ml.harmonization.settings import stage2_settings, validate_rules
from survey_ml.harmonization.transform import standardize
from survey_ml.ingestion.io import export_parquet, sha256, write_json
from survey_ml.ingestion.validation import validate_frame

LOGGER = logging.getLogger(__name__)


def load_inputs(config, config_path):
    settings = stage2_settings(config, config_path)
    try:
        manifest = json.loads(settings["source_manifest"].read_text(encoding="utf-8"))
        with settings["rules_path"].open("rb") as stream:
            rules = validate_rules(tomllib.load(stream))
    except (OSError, ValueError) as exc:
        raise HarmonizationError(f"Cannot read Stage 2 source manifest or rules: {type(exc).__name__}") from exc
    if manifest.get("status") != "success" or "output" not in manifest:
        raise HarmonizationError("Stage 2 requires a successful Stage 1 export manifest")
    for field in ("source", "release"):
        expected = config["survey"]["name" if field == "source" else "release"]
        if manifest.get(field) != expected or rules.get(field) != expected:
            raise HarmonizationError("Rules, Stage 1 provenance, and configuration source/release must agree")
    input_hash = sha256(settings["input_path"])
    if input_hash != manifest["output"]["sha256"]:
        raise HarmonizationError("Stage 1 input checksum differs from its validated manifest")
    frame = pd.read_parquet(settings["input_path"])
    validate_frame(frame, manifest["validation"].get("identifier"))
    return settings, manifest, rules, frame, input_hash


def generate_dictionary(config, config_path):
    settings, manifest, rules, frame, input_hash = load_inputs(config, config_path)
    dictionary = build_dictionary(frame, manifest, settings["documents"], rules)
    dictionary["input_sha256"] = input_hash
    dictionary["source_manifest_sha256"] = sha256(settings["source_manifest"])
    dictionary["rules_sha256"] = sha256(settings["rules_path"])
    write_json(settings["dictionary_path"], dictionary)
    return dictionary, settings["dictionary_path"]


def run_harmonization(config, config_path, *, export=True):
    settings, source_manifest, rules, frame, input_hash = load_inputs(config, config_path)
    dataset_id = source_manifest["dataset_id"]
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:8]
    run_dir = settings["report_dir"] / dataset_id / run_id
    manifest = {"schema_version": 1, "stage": 2, "dataset_id": dataset_id,
                "source": source_manifest["source"], "release": source_manifest["release"],
                "input_path": str(settings["input_path"]), "input_sha256": input_hash,
                "source_manifest": str(settings["source_manifest"]), "source_manifest_sha256": sha256(settings["source_manifest"]),
                "config": config, "config_sha256": sha256(config_path), "rules": rules,
                "rules_sha256": sha256(settings["rules_path"]), "random_seed": config["experiment"]["random_seed"],
                "python": platform.python_version(),
                "dependencies": {p: version(p) for p in ("pandas", "numpy", "pyarrow", "beautifulsoup4", "pypdf", "survey-ml")},
                "started_at_utc": datetime.now(timezone.utc).isoformat(), "status": "running", "failures": [],
                "missingness_alignment": "Same row order and column names as checksummed Stage 1 input",
                "operations_out_of_scope": "No target, feature selection, imputation, scaling, discretization, or modeling"}
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=False)
        manifest.update(git_revision=revision.stdout.strip() or None, git_dirty=bool(dirty.stdout.strip()))
    except OSError:
        manifest.update(git_revision=None, git_dirty=None)
    try:
        dictionary = build_dictionary(frame, source_manifest, settings["documents"], rules)
        dictionary.update(input_sha256=input_hash, source_manifest_sha256=manifest["source_manifest_sha256"], rules_sha256=manifest["rules_sha256"])
        standardized, reasons, report = standardize(frame, dictionary)
        identifier = source_manifest["validation"].get("identifier")
        validate_frame(standardized, identifier)
        if identifier and not standardized[identifier].equals(frame[identifier]):
            raise HarmonizationError("Respondent identifiers changed")
        protected = [c for c, meta in dictionary["variables"].items() if meta["semantic_type"] in PROTECTED]
        pd.testing.assert_frame_equal(frame[protected], standardized[protected])
        if len(frame) != len(standardized) or list(frame.columns) != list(standardized.columns):
            raise HarmonizationError("Stage 2 removed respondents or columns")
        if sha256(settings["input_path"]) != input_hash:
            raise HarmonizationError("Stage 1 input changed during Stage 2 execution")
        manifest.update(rows=len(frame), columns=len(frame.columns), protected_variables=protected,
                        coverage=report["coverage"], semantic_types=report["semantic_types"],
                        transformed_variables=report["transformed_variables"],
                        variables_requiring_review=report["variables_requiring_review"], unresolved_types=report["unresolved_types"],
                        representation_unresolved=report["representation_unresolved"],
                        documentation_failures=dictionary["documentation_failures"], input_unchanged=True)
        write_json(run_dir / "dictionary.json", dictionary)
        write_json(run_dir / "quality_report.json", report)
        write_json(settings["dictionary_path"], dictionary)
        manifest["dictionary"] = {"path": str(run_dir / "dictionary.json"), "sha256": sha256(run_dir / "dictionary.json")}
        manifest["quality_report"] = {"path": str(run_dir / "quality_report.json"), "sha256": sha256(run_dir / "quality_report.json")}
        if export:
            manifest["standardized"] = export_parquet(standardized, settings["output_dir"] / f"{dataset_id}.parquet")
            manifest["missingness_reasons"] = export_parquet(reasons, settings["output_dir"] / f"{dataset_id}.missingness.parquet")
        else:
            manifest["exported"] = False
        manifest["status"] = "success"
    except Exception as exc:
        manifest["status"] = "failed"
        message = str(exc) if isinstance(exc, HarmonizationError) else f"Stage 2 failed ({type(exc).__name__}); consult source metadata and file access"
        manifest["failures"].append(message)
        raise HarmonizationError(f"{message}; manifest: {run_dir / 'manifest.json'}") from exc
    finally:
        manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(run_dir / "manifest.json", manifest)
    LOGGER.info("Stage 2 validated %s: %s rows, %s columns", dataset_id, len(frame), len(frame.columns))
    return manifest, run_dir / "manifest.json"
