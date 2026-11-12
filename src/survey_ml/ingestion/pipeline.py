"""Shared orchestration and mandatory validation around lightweight adapters."""

from datetime import datetime, timezone
from importlib.metadata import version
import json
import logging
from pathlib import Path
import platform
import subprocess
from uuid import uuid4
import pandas as pd

from survey_ml.ingestion.adapters import get_adapter
from survey_ml.ingestion.errors import IngestionError
from survey_ml.ingestion.io import acquire, export_parquet, load_table, sha256, source_documentation, write_json
from survey_ml.ingestion.settings import ingestion_settings
from survey_ml.ingestion.validation import frame_report, validate_frame

LOGGER = logging.getLogger(__name__)


def select_components(settings, requested=None):
    known = {c["id"] for c in settings["components"]}
    requested = set(requested or known)
    if requested - known:
        raise IngestionError("Unknown selected components: " + ", ".join(sorted(requested - known)))
    requested.add(settings["base_component"])
    return [c for c in settings["components"] if c["id"] in requested]


def run_ingestion(config, config_path, *, action="export", components=None, download=False, refresh=False):
    if action not in {"download", "validate", "assemble", "export"}:
        raise IngestionError("Unknown ingestion action")
    if refresh and not download and action != "download":
        raise IngestionError("--refresh requires --download")
    settings = ingestion_settings(config, config_path)
    settings["release"] = config["survey"]["release"]
    source = config["survey"]["name"]
    if source == "tabular_csv" and (download or refresh or action == "download"):
        raise IngestionError("tabular_csv requires an existing local file; downloads are unsupported")
    adapter = get_adapter(source)
    selected = select_components(settings, components)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:8]
    report_path = settings["report_dir"] / settings["dataset_id"] / run_id / "manifest.json"
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(config_path).resolve().parent,
                              capture_output=True, text=True, check=False)
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=Path(config_path).resolve().parent,
                           capture_output=True, text=True, check=False)
    manifest = {"schema_version": 1, "run_id": run_id, "dataset_id": settings["dataset_id"],
                "source": source, "release": settings["release"], "action": action,
                "started_at_utc": datetime.now(timezone.utc).isoformat(),
                "config": config, "config_sha256": sha256(config_path),
                "random_seed": config["experiment"]["random_seed"],
                "git_revision": revision.stdout.strip() if revision.returncode == 0 else None,
                "git_dirty": bool(dirty.stdout.strip()) if dirty.returncode == 0 else None,
                "python": platform.python_version(),
                "dependencies": {p: version(p) for p in ("pandas", "numpy", "scipy", "scikit-learn", "pyarrow", "survey-ml")},
                "files": [], "operations": [], "excluded": [], "warnings": [], "failures": [],
                "unresolved": ["No clinical recoding; missingness counts reflect stored nulls only.",
                               "Eligibility and survey design require review before downstream analysis."],
                "status": "running"}
    try:
        try:
            inventory = json.loads(settings["inventory_path"].read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise IngestionError("Inventory missing or invalid; create a reviewed inventory before ingestion") from exc
        if inventory.get("source") != source or inventory.get("release") != settings["release"]:
            raise IngestionError("Inventory source/release does not match configuration")
        manifest["inventory_sha256"] = sha256(settings["inventory_path"])
        inventory_by_name = {r["filename"].lower(): r for r in inventory["files"]}
        tables = {}
        for component in selected:
            name = component["id"]
            entry = inventory_by_name.get(component["filename"].lower())
            if entry is None:
                raise IngestionError(f"{name} is absent from the reviewed source inventory")
            if component.get("url") and entry.get("url") and component["url"] != entry["url"]:
                raise IngestionError(f"{name} download URL differs from the reviewed release inventory")
            blocked = entry["structure"] in {"repeated", "potential_repeated", "lookup", "pair", "different_population"}
            if component["structure"] in {"repeated", "lookup"} or blocked:
                manifest["excluded"].append({"component": name, "reason": entry["structure"] if blocked else component["structure"],
                                             "evidence": entry.get("structure_evidence"), "downloaded": False})
                continue
            adapter.validate_component(component, settings)
            path, provenance = acquire(config["survey"]["raw_dir"], component,
                                       download=download or action == "download", refresh=refresh)
            manifest["files"].append(provenance)
            try:
                provenance["documentation"] = source_documentation(
                    config["survey"]["raw_dir"], component,
                    download=download or action == "download", refresh=refresh)
            except IngestionError as exc:
                provenance["documentation"] = {"url": component["documentation_url"], "status": "unavailable"}
                manifest["warnings"].append(f"Documentation snapshot unavailable for {name}: {exc}")
            frame = load_table(path, component)
            if "decoding" in frame.attrs:
                provenance["decoding"] = frame.attrs.pop("decoding")
            provenance["validation"] = frame_report(frame, adapter.identifier)
            validate_frame(frame, adapter.identifier, unique=False)
            if adapter.identifier and frame[adapter.identifier].duplicated().any() and component["structure"] == "candidate" and name != settings["base_component"]:
                manifest["excluded"].append({"component": name, "reason": "repeated records detected by file inspection", "downloaded": True})
                continue
            validate_frame(frame, adapter.identifier)
            adapter.validate_table(name, frame, settings)
            provenance["structure_evidence"] = ("actual file inspection: unique nonmissing identifiers" if adapter.identifier else
                                                 "actual file inspection: row/schema validation; no identifier supplied")
            entry.update(inspection="actual file inspection", actual_bytes=provenance["actual_bytes"],
                         sha256=provenance["sha256"], inspected_rows=len(frame), inspected_columns=len(frame.columns),
                         expected_identifier=adapter.identifier, identifier_evidence="actual file inspection",
                         structure="respondent", structure_evidence=provenance["structure_evidence"],
                         direct_merge=source == "nhanes", merge_note=("Unique nonmissing keys verified for these bytes; revalidate on every run" if adapter.identifier else
                                                                     "No joins permitted; observation identity uses source row position"))
            tables[name] = frame
            LOGGER.info("Validated %s: %s rows, %s columns", name, len(frame), len(frame.columns))
        if settings["base_component"] not in tables:
            raise IngestionError("Base component was excluded or unavailable")
        # Download/validate check individual tables without merging.
        if action in {"assemble", "export"}:
            base = tables[settings["base_component"]].copy(deep=True)
            result = adapter.assemble(tables, settings)
            # Adapters cannot opt out of shared final validation or change the declared key.
            if result.identifier != adapter.identifier or result.dataset_id != settings["dataset_id"]:
                raise IngestionError("Adapter returned an inconsistent dataset contract")
            if set(result.column_sources) != set(result.frame.columns):
                raise IngestionError("Adapter omitted column provenance")
            manifest["validation"] = validate_frame(result.frame, adapter.identifier)
            if len(result.frame) != len(base) or (adapter.identifier and not result.frame[adapter.identifier].equals(base[adapter.identifier].reset_index(drop=True))):
                raise IngestionError("Adapter changed base record count, ordering, or identifiers")
            try:
                pd.testing.assert_frame_equal(result.frame[list(base)], base.reset_index(drop=True), check_exact=True)
            except (AssertionError, KeyError) as exc:
                raise IngestionError("Adapter changed or removed base variables or values") from exc
            manifest["column_sources"] = result.column_sources
            manifest["operations"] = result.operations
            if action == "export":
                manifest["output"] = export_parquet(result.frame, settings["output_dir"] / (settings["dataset_id"] + ".parquet"))
        if manifest["excluded"]:
            manifest["warnings"].append("Excluded components are listed explicitly; no aggregation was performed.")
        manifest["status"] = "success"
        write_json(report_path.with_name("inventory.json"), inventory)
        write_json(report_path.with_name("excluded.json"), manifest["excluded"])
    except Exception as exc:
        manifest["status"] = "failed"
        message = str(exc) if isinstance(exc, IngestionError) else f"Ingestion failed ({type(exc).__name__}); check configuration and file access"
        manifest["failures"].append(message)
        raise IngestionError(f"{message}. Failure manifest: {report_path}") from exc
    finally:
        manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(report_path, manifest)
    LOGGER.info("Processing manifest: %s", report_path)
    return manifest, report_path
