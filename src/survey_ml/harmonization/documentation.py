"""Documentation providers; never executes SAS, PDF, or JSON content."""

import re
from pathlib import Path

from bs4 import BeautifulSoup
from pypdf import PdfReader

from survey_ml.harmonization.metadata import HarmonizationError, response_metadata


def clean(text):
    return " ".join(text.split())


def parse_nhanes_html(text):
    soup = BeautifulSoup(text, "html.parser")
    result = {}
    for heading in soup.select("h3.vartitle[id]"):
        block = heading.parent
        fields = {}
        for dt in block.find_all("dt"):
            dd = dt.find_next_sibling("dd")
            if dd is not None:
                fields[clean(dt.get_text()).rstrip(":").strip()] = clean(dd.get_text(" "))
        name = fields.get("Variable Name")
        if not name:  # Skip questionnaire check items with no released variable definition.
            continue
        rows = []
        table = block.find("table", class_="values")
        if table:
            for tr in table.find_all("tr"):
                cells = tr.find_all("td")
                if len(cells) >= 2:
                    rows.append({"code": clean(cells[0].get_text()), "label": clean(cells[1].get_text()),
                                 "skip_to": clean(cells[4].get_text()) if len(cells) > 4 else ""})
        values, ranges, missing, issues = response_metadata(rows)
        if name in result:
            raise HarmonizationError(f"Duplicate documentation variable: {name}")
        result[name] = {"label": fields.get("SAS Label"), "description": fields.get("English Text"),
                        "eligibility": fields.get("Target"), "universe_expression": None,
                        "instructions": fields.get("English Instructions"),
                        "skip_patterns": [{"code": r["code"], "skip_to": r["skip_to"]} for r in rows if r["skip_to"]],
                        "documented_storage_type": None, "value_labels": values,
                        "response_ranges": ranges, "missing_codes": missing,
                        "value_table_complete": bool(rows), "documentation_issues": issues,
                        "raw_definition": fields, "notes": None}
    if not result:
        raise HarmonizationError("NHANES HTML contains no recognized released-variable definitions")
    return result


def parse_nhis_sas(text):
    """Read declarative VALUE/LABEL/FORMAT sections with a constrained grammar."""
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    formats = {}
    for match in re.finditer(r"\bVALUE\s+(\$?\w+)\s+(.*?);", text, re.S | re.I):
        rows = []
        for row in re.finditer(r"^\s*([^=\n]+?)\s*=\s*\"([^\"]*)\"\s*$", match[2], re.M):
            code, label = row[1].strip(), row[2].strip()
            # SAS display labels repeat the code. Remove only that exact prefix.
            prefix = code + " "
            if label.startswith(prefix):
                label = label[len(prefix):]
            rows.append({"code": code, "label": label})
        expected = len(re.findall(r"=", match[2]))
        formats[match[1].upper()] = (rows, expected == len(rows))
    label_block = re.search(r"\blabel\s+(.*?);", text, re.S | re.I)
    format_block = re.search(r"\bformat\s+((?:[A-Z_0-9$]+\s+\$?SA\d+X\..*?));", text, re.S | re.I)
    if not label_block or not format_block:
        raise HarmonizationError("NHIS SAS LABEL/FORMAT sections could not be located")
    labels = dict(re.findall(r'(\w+)\s*=\s*"([^\"]*)"', label_block[1]))
    associations = dict(re.findall(r"(\w+)\s+(\$?SA\d+X)\.", format_block[1], re.I))
    result = {}
    for name, label in labels.items():
        rows, complete = formats.get(associations.get(name, "").upper(), ([], False))
        values, ranges, missing, issues = response_metadata(rows)
        result[name] = {"label": label, "value_labels": values, "response_ranges": ranges,
                        "missing_codes": missing, "value_table_complete": complete and bool(rows),
                        "documentation_issues": issues, "sas_format": associations.get(name)}
    if not result:
        raise HarmonizationError("No variable labels found in NHIS SAS definitions")
    return result


PDF_FIELDS = ["Variable", "Module", "Section", "File(s)", "Data Type", "Length", "Question Text",
              "Description", "Recode", "Universe", "Universe Description", "Sources", "Question ID",
              "Keywords", "Notes", "Evaluation Report"]


def parse_nhis_page(text, page_number):
    """Extract labeled metadata, not PDF frequency table columns."""
    text = text.split("Unweighted frequencies:")[0]
    pattern = r"(?m)^[ \t]*(" + "|".join(re.escape(x) for x in PDF_FIELDS) + r"):[ \t]*"
    matches = list(re.finditer(pattern, text))
    fields = {m[1]: clean(text[m.end(): matches[i + 1].start() if i + 1 < len(matches) else len(text)])
              for i, m in enumerate(matches)}
    name = fields.get("Variable")
    if not name or not re.fullmatch(r"[A-Z][A-Z0-9_]*", name):
        return None
    return name, {"description": fields.get("Question Text") or fields.get("Description"),
                  "label_pdf": fields.get("Description"), "eligibility": fields.get("Universe Description"),
                  "universe_expression": fields.get("Universe"), "notes": fields.get("Notes"),
                  "documented_storage_type": fields.get("Data Type"), "pdf_page": page_number,
                  "skip_patterns": [], "raw_definition": fields}


def parse_pdf_response_table(text):
    if "Unweighted frequencies:" not in text or "Frequency Missing:" not in text:
        return [], False
    section = text.split("Unweighted frequencies:", 1)[1].split("Frequency Missing:", 1)[0]
    rows = []
    for line in section.splitlines():
        match = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?(?:\s*-\s*[0-9]+(?:\.[0-9]+)?)?|[A-Z]|\.)\s+(.+?)\s+[0-9,]+\s+\d+\.\d+\s*$", line)
        if match:
            rows.append({"code": match[1], "label": clean(match[2])})
    return rows, bool(rows)


def parse_nhis_pdf(path):
    result = {}
    reader = PdfReader(path)
    for number, page in enumerate(reader.pages, start=1):
        text = page.extract_text(extraction_mode="layout")
        parsed = parse_nhis_page(text, number)
        if parsed:
            name, record = parsed
            if name in result:
                raise HarmonizationError(f"Duplicate PDF definition: {name}")
            rows, complete = parse_pdf_response_table(text)
            values, ranges, missing, issues = response_metadata(rows)
            record.update(pdf_value_labels=values, pdf_response_ranges=ranges,
                          pdf_missing_codes=missing, pdf_table_complete=complete)
            if "Unweighted frequencies:" not in text:
                record["pdf_continued"] = True
            result[name] = record
        elif result:
            # A definition may continue onto the next page; use the table there.
            previous = next(reversed(result.values()))
            if previous.get("pdf_continued"):
                rows, complete = parse_pdf_response_table(text)
                if complete:
                    values, ranges, missing, _ = response_metadata(rows)
                    previous.update(pdf_value_labels=values, pdf_response_ranges=ranges,
                                    pdf_missing_codes=missing, pdf_table_complete=True)
    if not result:
        raise HarmonizationError("NHIS PDF contains no recognized variable metadata")
    return result


def load_documentation(spec):
    """Dispatch documentation format; source tables are never loaded here."""
    path = Path(spec["path"])
    if not path.is_file():
        raise HarmonizationError(f"Documentation unavailable: {path}")
    parser = spec["format"]
    if parser == "variable_json":
        import json
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise HarmonizationError("variable_json must be a JSON object")
        records = value.get("variables")
        if not isinstance(records, dict) or not records:
            raise HarmonizationError("variable_json requires a nonempty variables object")
        for name, record in records.items():
            if not isinstance(record, dict) or any(not isinstance(record.get(k), str) or not record[k] for k in ("label", "description", "eligibility")):
                raise HarmonizationError(f"Incomplete variable_json definition: {name}")
            rows = record.get("responses", [])
            if not isinstance(rows, list) or any(not isinstance(row, dict) or
                    any(not isinstance(row.get(k), str) or not row[k] for k in ("code", "label")) for row in rows):
                raise HarmonizationError(f"Invalid variable_json response table: {name}")
            values, ranges, missing, issues = response_metadata(rows)
            record.update(value_labels=values, response_ranges=ranges, missing_codes=missing,
                          documentation_issues=issues, value_table_complete=bool(rows))
        return records
    if parser == "nhanes_html":
        return parse_nhanes_html(path.read_text(encoding="utf-8-sig"))
    if parser == "nhis_sas":
        encoding = spec.get("encoding", "utf-8-sig")
        if encoding not in ("utf-8-sig", "cp1252"):
            raise HarmonizationError(f"Unsupported SAS documentation encoding: {encoding}")
        return parse_nhis_sas(path.read_text(encoding=encoding))
    if parser == "nhis_pdf":
        return parse_nhis_pdf(path)
    raise HarmonizationError(f"Unsupported documentation parser: {parser}")
