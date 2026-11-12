"""CDC inventories: catalogue facts are distinct from inspected record structure."""

from datetime import datetime, timezone
from html.parser import HTMLParser
import json
from pathlib import Path
from urllib.parse import urljoin
from urllib.request import urlopen

from survey_ml.ingestion.errors import IngestionError

NHIS_PAGE = "https://www.cdc.gov/nchs/nhis/documentation/2024-nhis.html"
NHANES_PAGE = "https://wwwn.cdc.gov/nchs/nhanes/search/datapage.aspx?Component={}&CycleBeginYear={}"


class TableParser(HTMLParser):
    """Extract catalogue table cells and links without a scraping dependency."""

    def __init__(self):
        super().__init__()
        self.rows = []
        self.row = None
        self.cell = None
        self.links = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "tr":
            self.row = []
        if tag in ("td", "th") and self.row is not None:
            self.cell = {"text": "", "links": []}
        if tag == "a" and attrs.get("href"):
            self.links.append(attrs["href"])
            if self.cell is not None:
                self.cell["links"].append(attrs["href"])

    def handle_data(self, data):
        if self.cell is not None:
            self.cell["text"] += data

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None:
            self.cell["text"] = " ".join(self.cell["text"].split())
            self.row.append(self.cell)
            self.cell = None
        if tag == "tr" and self.row is not None:
            self.rows.append(self.row)
            self.row = None


def fetch_html(url):
    with urlopen(url, timeout=60) as response:
        return response.read().decode("utf-8-sig")


def nhanes_inventory(release):
    year = release.split("-")[0]
    records = []
    for category in ("Demographics", "Questionnaire", "Examination", "Laboratory", "Dietary"):
        page = NHANES_PAGE.format(category, year)
        parser = TableParser()
        parser.feed(fetch_html(page))
        category_count = 0
        for cells in parser.rows:
            if len(cells) < 3 or "Data [XPT" not in cells[2]["text"]:
                continue
            category_count += 1
            name = cells[2]["text"].split()[0]
            links = cells[2]["links"]
            docs = cells[1]["links"]
            structure = "unverified"
            evidence = "not inspected; identifier and cardinality must be checked at runtime"
            strategy = "Review component documentation before adding to configuration."
            key = "SEQN"
            if name in {"RXQ_RX_J", "DR1IFF_J", "DR2IFF_J"}:
                structure = "repeated"
                evidence = "CDC component documentation describes multiple records per participant"
                strategy = ("Medication-level data require a separately specified person-level transformation."
                            if name == "RXQ_RX_J" else
                            "Consider documented daily Total Nutrient Intakes files; no aggregation implemented.")
            elif name in {"RXQ_DRUG", "DRXFCD_J", "DSBI", "DSII", "DSPI"}:
                structure, key = "lookup", None
                evidence = "CDC catalogue describes a reference database, not a respondent table"
            elif "IDS" in name:
                structure = "potential_repeated"
                evidence = "Individual-supplement title indicates review needed; cardinality unverified"
            records.append({
                "component_id": name, "filename": name + ".XPT", "category": category,
                "description": cells[0]["text"], "format": "xpt",
                "url": urljoin(page, links[0]) if links else None,
                "documentation_url": urljoin(page, docs[0]) if docs else None,
                "published_size": cells[2]["text"].split("[", 1)[1].rstrip("]"),
                "publication": cells[3]["text"] if len(cells) > 3 else None,
                "expected_identifier": key, "identifier_evidence": "unverified" if key else "not applicable",
                "structure": structure, "structure_evidence": evidence,
                "direct_merge": False, "merge_note": "Requires runtime unique-key validation" if structure == "unverified" else "Excluded from direct merge",
                "eligibility": "Review linked codebook; no eligibility restrictions applied in Stage 1",
                "future_processing": strategy, "catalogue_url": page,
                "catalogue_evidence": "CDC listing", "inspection": "not downloaded",
            })
        if not category_count:
            raise IngestionError(f"No XPT entries found on {page}; CDC catalogue may have changed")
    return records


def nhis_inventory(release):
    if release != "2024":
        raise IngestionError("Catalogue refresh currently supports NHIS 2024 only; supply a reviewed inventory for other years")
    parser = TableParser()
    parser.feed(fetch_html(NHIS_PAGE))
    links = [urljoin(NHIS_PAGE, link) for link in parser.links]
    names = {
        "adult24csv.zip": ("Sample Adult", "respondent", "HHX", "One sampled adult per household; verify HHX uniqueness", "adult-summary.pdf"),
        "child24csv.zip": ("Sample Child", "different_population", "HHX", "Household linkage does not identify the same person; disabled", "child-summary.pdf"),
        "adultinc24csv.zip": ("Adult imputed income", "repeated", "HHX", "Multiple imputations require imputation-aware analysis; never direct one-to-one join", "NHIS2024-imputation-techdoc-508.pdf"),
        "childinc24csv.zip": ("Child imputed income", "repeated", "HHX", "Child records and multiple imputations; disabled", "NHIS2024-imputation-techdoc-508.pdf"),
        "final_pair_weight2024csv.zip": ("Parent-child pair weights", "pair", "HHX", "Pair-level analysis requires pair eligibility and weights; disabled", "NHIS-PairWeights-README.txt"),
        "paradata24csv.zip": ("Paradata", "unverified", "HHX", "Relationship and cardinality not verified; disabled", "paradata-summary.pdf"),
    }
    records = []
    for filename, (description, structure, key, note, doc) in names.items():
        matches = [link for link in links if link.lower().endswith("/" + filename.lower())]
        if not matches:
            raise IngestionError(f"CDC listing no longer contains {filename}")
        doc_matches = [link for link in links if link.lower().endswith("/" + doc.lower())]
        records.append({"component_id": filename.removesuffix("csv.zip"), "filename": filename,
                        "description": description, "category": "public-use", "format": "csv_zip",
                        "url": matches[0], "documentation_url": doc_matches[0] if doc_matches else None,
                        "expected_identifier": key, "identifier_evidence": "CDC adult summary" if filename == "adult24csv.zip" else "unverified for ingestion",
                        "structure": structure, "structure_evidence": "CDC documentation" if structure != "unverified" else "unverified",
                        "direct_merge": False, "merge_note": note, "published_size": None,
                        "catalogue_url": NHIS_PAGE, "catalogue_evidence": "CDC listing",
                        "inspection": "not downloaded"})
    return records


def refresh_inventory(source, release, path):
    if source not in {"nhanes", "nhis"}:
        raise IngestionError(f"No CDC inventory implementation for {source}")
    records = nhanes_inventory(release) if source == "nhanes" else nhis_inventory(release)
    result = {"source": source, "release": release,
              "retrieved_at_utc": datetime.now(timezone.utc).isoformat(), "files": records}
    save_inventory(result, path)
    return result


def save_inventory(result, path):
    """Save catalogue facts and explicitly attached inspection evidence."""
    source, release, records = result["source"], result["release"], result["files"]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    excluded = [r for r in records if r["structure"] in {"repeated", "potential_repeated", "lookup", "pair", "different_population"}]
    path.with_name(path.stem + "_excluded.json").write_text(json.dumps(excluded, indent=2) + "\n", encoding="utf-8")
    lines = [f"# {source.upper()} {release} source inventory", "",
             f"Retrieved {result['retrieved_at_utc']}. {len(records)} catalogue entries.", "",
             "URLs, descriptions, and published sizes are CDC catalogue facts. Sizes are approximate",
             "unless measured by ingestion. Unverified structure is not permission to merge.", "",
             "| Component | Category | Structure | Published size | Documentation |",
             "|---|---|---|---|---|"]
    for record in records:
        lines.append(f"| {record['component_id']} | {record['category']} | {record['structure']} | {record['published_size'] or 'not listed'} | [CDC]({record['documentation_url']}) |")
    path.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
