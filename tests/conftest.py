"""Synthetic XPORT v5 fixture writer (numeric fields only, for tests).

Layout: SAS XPORT v5 80-byte records and 140-byte NAMESTR descriptors.
No survey records are used in these fixtures.
"""

import struct

import pytest


def pytest_addoption(parser):
    parser.addoption("--run-integration", action="store_true", help="Validate already downloaded CDC files and exports (no network)")


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--run-integration"):
        for item in items:
            if "integration" in item.keywords:
                item.add_marker(pytest.mark.skip(reason="Use --run-integration after downloading and exporting CDC files"))


def write_xpt(path, columns, rows):
    def record(text):
        assert len(text) <= 80, (len(text), text)
        return text.encode("ascii").ljust(80, b" ")

    def header(kind):
        return record(f"HEADER RECORD*******{kind:8}HEADER RECORD!!!!!!!000000000000000000000000000000  ")

    content = header("LIBRARY")
    content += record("SAS     SAS     SASLIB  ".ljust(24) + "9.4".ljust(8) + "WIN".ljust(8) + " " * 24 + "01JAN24:00:00:00")
    content += record("01JAN24:00:00:00")
    content += record("HEADER RECORD*******MEMBER  HEADER RECORD!!!!!!!000000000000000001600000000140  ")
    content += header("DSCRPTR")
    content += record("SAS     TEST    SASDATA 9.4     WIN".ljust(64) + "01JAN24:00:00:00")
    content += record("01JAN24:00:00:00 ".ljust(32) + "Synthetic test data".ljust(40))
    names_header = bytearray(header("NAMESTR"))
    names_header[54:58] = f"{len(columns):04d}".encode("ascii")
    content += names_header
    descriptors = b""
    for index, name in enumerate(columns):
        descriptors += struct.pack(
            ">hhhh8s40s8shhh2s8shhl52s", 1, 0, 8, index + 1,
            name.encode().ljust(8), name.encode().ljust(40), b" " * 8,
            0, 0, 0, b"  ", b" " * 8, 0, 0, index * 8, b"\0" * 52,
        )
    content += descriptors.ljust((len(descriptors) + 79) // 80 * 80, b" ")
    content += header("OBS")
    data = b""
    for row in rows:
        for value in row:
            if value is None:
                data += b"." + b"\0" * 7
            elif value == 0:
                data += b"\0" * 8
            else:
                magnitude, exponent = abs(value), 64
                while magnitude >= 1:
                    magnitude /= 16
                    exponent += 1
                while magnitude < 1 / 16:
                    magnitude *= 16
                    exponent -= 1
                data += bytes([exponent | (128 if value < 0 else 0)]) + int(magnitude * 2**56).to_bytes(7, "big")
    path.write_bytes(content + data.ljust((len(data) + 79) // 80 * 80, b" "))
    return path


@pytest.fixture
def xpt_writer():
    return write_xpt
