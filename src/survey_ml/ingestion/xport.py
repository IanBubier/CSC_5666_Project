"""Narrow byte-verified workaround for pandas' XPORT zero conversion.

SAS TS-140 defines IBM numeric fields and separate special-missing encodings.
Only all-zero numeric source fields are corrected; small nonzero values are never
rounded. Reader layout attributes are checked, not globally monkey-patched.
"""

import numpy as np
import pandas as pd
from survey_ml.ingestion.errors import IngestionError


def read_xport(path):
    with pd.read_sas(path, format="xport", encoding="utf-8", iterator=True) as reader:
        fields, start, width = reader.fields, reader.record_start, reader.record_length
        if sum(f["field_length"] for f in fields) != width:
            raise IngestionError("Unsupported XPORT record layout")
        offset = 0
        for field in fields:
            if field["npos"] != offset:
                raise IngestionError("Noncontiguous XPORT field layout; cannot verify numeric zeros")
            offset += field["field_length"]
        frame = reader.read()
    with open(path, "rb") as stream:
        stream.seek(start)
        raw = stream.read(len(frame) * width)
    if len(raw) != len(frame) * width:
        raise IngestionError("Truncated XPORT observations")
    records = np.frombuffer(raw, dtype=np.uint8).reshape(len(frame), width)
    counts = {}
    for field in fields:
        if field["ntype"] != "numeric":
            continue
        name = field["name"].decode("utf-8")
        offset, length = field["npos"], field["field_length"]
        zeros = (records[:, offset:offset + length] == 0).all(axis=1)
        if zeros.any():
            frame.loc[zeros, name] = 0.0
            counts[name] = int(zeros.sum())
    frame.attrs["decoding"] = {"policy": "xport_source_byte_zero_v1", "verified_zero_counts": counts}
    return frame
