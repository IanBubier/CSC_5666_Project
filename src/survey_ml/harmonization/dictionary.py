"""Generate a complete column dictionary using source provenance and documentation."""

from copy import deepcopy
import json
from pathlib import Path
from pypdf.errors import PyPdfError

from survey_ml.harmonization.documentation import load_documentation
from survey_ml.harmonization.metadata import HarmonizationError, infer_type
from survey_ml.ingestion.io import sha256


def build_dictionary(frame, source_manifest, document_specs, rules):
    sources = source_manifest.get("column_sources", {})
    if set(sources) != set(frame.columns):
        raise HarmonizationError("Stage 1 column provenance does not match the input schema")
    parsed, evidence, failures = {}, {}, []
    for spec in document_specs:
        component = spec["component"]
        try:
            records = load_documentation(spec)
            digest = sha256(spec["path"])
        except (OSError, ValueError, PyPdfError) as exc:
            failures.append({"component": component, "url": spec["url"], "issue": f"Documentation unavailable or unparseable ({type(exc).__name__})"})
            continue
        evidence.setdefault(component, []).append({"url": spec["url"], "path": str(spec["path"]), "sha256": digest, "format": spec["format"]})
        target = parsed.setdefault(component, {})
        for name, record in records.items():
            current = target.setdefault(name, {})
            for field, value in record.items():
                if field in current and current[field] and value and current[field] != value:
                    if field != "documentation_issues":
                        current.setdefault("documentation_issues", []).append(f"Conflicting documentation field: {field}")
                        continue
                if value is not None:
                    current[field] = value
    filenames = {f["component"]: f["filename"] for f in source_manifest["files"]}
    variables = {}
    for column in frame:
        origin = sources[column]
        component, original = origin["component"], origin["original_name"]
        definitions = parsed.get(component, {})
        matches = [name for name in definitions if name.casefold() == original.casefold()]
        if len(matches) > 1:
            raise HarmonizationError(f"Ambiguous documentation name match: {original}")
        documented_name = matches[0] if matches else original
        meta = deepcopy(definitions.get(documented_name, {}))
        found = bool(meta)
        meta.setdefault("label", None)
        meta.setdefault("description", None)
        meta.setdefault("eligibility", None)
        meta.setdefault("universe_expression", None)
        meta.setdefault("documented_storage_type", None)
        meta.setdefault("skip_patterns", [])
        meta.setdefault("value_labels", {})
        meta.setdefault("response_ranges", [])
        meta.setdefault("missing_codes", {})
        meta.setdefault("value_table_complete", False)
        meta.setdefault("documentation_issues", [])
        if "pdf_table_complete" in meta:
            # SAS formats may list only special codes; the codebook supplies ranges.
            if meta["pdf_table_complete"]:
                for key, label in meta["pdf_value_labels"].items():
                    meta["value_labels"].setdefault(key, label)
                meta["response_ranges"] = meta["pdf_response_ranges"] or meta["response_ranges"]
                meta["missing_codes"].update(meta["pdf_missing_codes"])
                meta["value_table_complete"] = True
            else:
                meta["value_table_complete"] = False
        semantic, basis = infer_type(meta)
        override = rules.get("variables", {}).get(column, {})
        semantic = override.get("semantic_type", semantic)
        meta.update(original_name=original, name=column, source=source_manifest["source"],
                    documentation_variable_name=documented_name,
                    release=source_manifest["release"], component=component, source_file=filenames[component],
                    original_storage_type=str(frame[column].dtype), semantic_type=semantic,
                    semantic_type_basis=override.get("justification", basis), units=override.get("units"),
                    category_order=override.get("category_order"),
                    role=semantic if semantic in {"identifier", "survey_weight", "survey_design", "administrative", "temporal"} else "variable",
                    documentation_sources=evidence.get(component, []), transformation_rule=override,
                    unresolved=list(meta["documentation_issues"]))
        if not found:
            meta["documentation_status"] = "absent"
            meta["unresolved"].append("No parsed official definition")
        elif meta["label"] and meta["description"] and meta["eligibility"] and not meta["documentation_issues"]:
            meta["documentation_status"] = "verified"
        else:
            meta["documentation_status"] = "incomplete"
        if semantic == "unknown":
            meta["unresolved"].append(basis)
        if semantic == "ordinal" and not meta["category_order"]:
            meta["unresolved"].append("Ordinal ordering is incomplete")
        if meta.get("notes") and "\ufffd" in meta["notes"]:
            meta["unresolved"].append("PDF note contains an undecodable character; consult original PDF")
        if meta.get("pdf_continued"):
            meta["unresolved"].append("PDF definition spans pages; consult original for full notes")
        variables[column] = meta
    unknown_rules = set(rules.get("variables", {})) - set(frame.columns)
    if unknown_rules:
        raise HarmonizationError("Rules name variables not present in input: " + ", ".join(sorted(unknown_rules)))
    return {"schema_version": 1, "dataset_id": source_manifest["dataset_id"],
            "source": source_manifest["source"], "release": source_manifest["release"],
            "documentation_failures": failures, "variables": variables}
