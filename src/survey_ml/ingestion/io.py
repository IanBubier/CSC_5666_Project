"""Immutable source acquisition and conservative tabular decoding."""

import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import tempfile
from urllib.request import HTTPRedirectHandler, build_opener
from urllib.parse import urlparse
import zipfile

import pandas as pd

from survey_ml.ingestion.errors import IngestionError
from survey_ml.ingestion.settings import official_url


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp") as stream:
        temp = Path(stream.name)
        json.dump(value, stream, indent=2, default=str, allow_nan=False)
        stream.write("\n")
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


class CDCRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not official_url(newurl):
            raise IngestionError("Download redirected outside official HTTPS CDC hosts")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def read_csv(stream):
    # Explicit strings preserve leading zeros, literal NA, and numeric response codes.
    text = io.TextIOWrapper(stream, encoding="utf-8-sig", newline="")
    reader = csv.reader(text, strict=True)
    try:
        header = next(reader)
        if not header or len(set(header)) != len(header) or any(not c.strip() for c in header):
            raise IngestionError("CSV has empty or duplicate column names")
        rows = []
        for row in reader:
            if len(row) != len(header):
                raise IngestionError("CSV contains a record with an unexpected field count")
            rows.append(row)
        # Only truly empty fields become missing, not whitespace or coded responses.
        return pd.DataFrame(rows, columns=header, dtype="string").replace("", pd.NA)
    except StopIteration as exc:
        raise IngestionError("CSV is empty") from exc
    finally:
        text.detach()


def load_table(path, component):
    path = Path(path)
    if not path.is_file():
        raise IngestionError(f"Missing source file: {path}; use download or supply the configured local file")
    if path.stat().st_size == 0:
        raise IngestionError(f"Empty source file: {path.name}")
    if component.get("expected_bytes") and path.stat().st_size != component["expected_bytes"]:
        raise IngestionError(f"File size mismatch for {path.name}")
    if component.get("sha256") and sha256(path).lower() != component["sha256"].lower():
        raise IngestionError(f"Checksum mismatch for {path.name}")
    try:
        if component["format"] == "xpt":
            with path.open("rb") as stream:
                if not stream.read(80).startswith(b"HEADER RECORD*******LIBRARY HEADER RECORD!!!!!!!"):
                    raise IngestionError(f"Invalid XPT header: {path.name}")
            if path.stat().st_size % 80:
                raise IngestionError(f"Truncated XPT (not an 80-byte record boundary): {path.name}")
            from survey_ml.ingestion.xport import read_xport
            frame = read_xport(path)
        elif component["format"] == "csv_zip":
            with zipfile.ZipFile(path) as archive:
                if archive.testzip() is not None:
                    raise IngestionError(f"ZIP CRC check failed: {path.name}")
                names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
                if len(names) != 1:
                    raise IngestionError("ZIP must contain exactly one CSV; no implicit member selection")
                with archive.open(names[0]) as stream:
                    frame = read_csv(stream)
        elif component["format"] == "csv":
            with path.open("rb") as stream:
                frame = read_csv(stream)
        elif component["format"] == "parquet":
            frame = pd.read_parquet(path)
        elif component["format"] == "documentation":
            beginning = path.read_bytes()[:4096].lower()
            if not (beginning.startswith(b"%pdf-") or b"<html" in beginning):
                raise IngestionError("Documentation is neither HTML nor PDF")
            return None
        else:
            raise IngestionError("Unsupported input format")
    except IngestionError:
        raise
    except Exception as exc:
        # Parser exceptions can include record values; do not propagate those.
        raise IngestionError(f"Cannot parse {path.name} as {component['format']} ({type(exc).__name__}); check format and file integrity") from exc
    from survey_ml.ingestion.validation import validate_frame
    validate_frame(frame)
    if component.get("expected_rows") and len(frame) != component["expected_rows"]:
        raise IngestionError(f"Row count mismatch for {path.name}")
    return frame


def acquire(raw_dir, component, download=False, refresh=False):
    raw_dir = Path(raw_dir)
    path = raw_dir / component["filename"]
    status, retrieved, final_url = "local", None, None
    sidecar = path.with_name(path.name + ".provenance.json")
    if path.exists() and not refresh:
        if sidecar.exists():
            previous = json.loads(sidecar.read_text(encoding="utf-8"))
            if sha256(path) != previous["sha256"]:
                raise IngestionError(f"Previously recorded source checksum changed: {path.name}")
            retrieved = previous.get("retrieved_at_utc")
            final_url = previous.get("final_url")
            status = "cached"
    elif download:
        url = component.get("url")
        if not url or not official_url(url):
            raise IngestionError(f"No official CDC download URL configured for {component['id']}")
        raw_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=raw_dir, delete=False, suffix=".part") as stream:
            temp = Path(stream.name)
            try:
                with build_opener(CDCRedirect()).open(url, timeout=60) as response:
                    final_url = response.geturl()
                    expected = response.headers.get("Content-Length")
                    while chunk := response.read(1024 * 1024):
                        stream.write(chunk)
                stream.flush()
            except Exception as exc:
                stream.close()
                temp.unlink(missing_ok=True)
                raise IngestionError(f"Download failed for {component['id']} ({type(exc).__name__}); retry or provide a local source file") from exc
        try:
            if expected and temp.stat().st_size != int(expected):
                raise IngestionError(f"Incomplete download for {component['id']}")
            load_table(temp, component)  # Reject HTML error pages and corrupt files before publishing.
            digest = sha256(temp)
            if path.exists():
                if sha256(path) == digest:
                    status = "refreshed_identical"
                else:
                    path = raw_dir / "versions" / digest / component["filename"]
                    path.parent.mkdir(parents=True, exist_ok=True)
                    if path.exists() and sha256(path) != digest:
                        raise IngestionError("Archived source checksum mismatch")
                    if not path.exists():
                        temp.replace(path)
                    status = "downloaded_new_version"
            else:
                temp.replace(path)
                status = "downloaded"
            retrieved = datetime.now(timezone.utc).isoformat()
        finally:
            temp.unlink(missing_ok=True)
    elif refresh:
        raise IngestionError("--refresh requires --download")
    if not path.is_file():
        raise IngestionError(f"Missing source file: {path}; use --download or provide local files")
    provenance = {"component": component["id"], "filename": path.name, "path": str(path),
                  "url": component.get("url"), "final_url": final_url,
                  "documentation_url": component["documentation_url"],
                  "download_status": status, "retrieved_at_utc": retrieved,
                  "observed_at_utc": datetime.now(timezone.utc).isoformat(),
                  "actual_bytes": path.stat().st_size, "sha256": sha256(path)}
    if download and status.startswith(("downloaded", "refreshed")):
        write_json(path.with_name(path.name + ".provenance.json"), provenance)
    return path, provenance


def source_documentation(raw_dir, component, download=False, refresh=False):
    """Keep an immutable snapshot of the linked variable dictionary when available."""
    url = component["documentation_url"]
    filename = component["id"] + "_" + Path(urlparse(url).path).name
    doc = {"id": component["id"] + "_documentation", "filename": filename,
           "format": "documentation", "url": url, "documentation_url": url}
    directory = Path(raw_dir) / "documentation"
    if not download and not (directory / filename).is_file():
        return {"url": url, "status": "not available locally; linked dictionary only"}
    path, provenance = acquire(directory, doc, download=download, refresh=refresh)
    load_table(path, doc)
    return provenance


def export_parquet(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".parquet", delete=False) as stream:
        temp = Path(stream.name)
    try:
        frame.to_parquet(temp, engine="pyarrow", index=False)
        restored = pd.read_parquet(temp)
        pd.testing.assert_frame_equal(frame.reset_index(drop=True), restored)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return {"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size}
