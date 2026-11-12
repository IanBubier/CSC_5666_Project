# Stage 1 ingestion decisions

## Evidence and source selection

Inventories were collected before data downloads from the official
[NHANES catalogue](https://wwwn.cdc.gov/nchs/nhanes/search/datapage.aspx?Component=Demographics&CycleBeginYear=2017)
and [NHIS 2024 documentation](https://www.cdc.gov/nchs/nhis/documentation/2024-nhis.html).
NHANES includes five catalogue categories and withdrawn entries where listed. NHIS
includes Adult, Child, adult/child imputed income, pair weights, and paradata. This
does not inventory all questionnaires, restricted datasets, or historical revisions.

JSON records distinguish catalogue facts, documented structure, and actual inspection.
Selected files have runtime evidence for unique identifiers. Most unprocessed
NHANES entries remain unverified; catalogue inclusion does not authorize a merge.
Published sizes are approximate; actual_bytes and SHA-256 describe inspected bytes.
Withdrawn files have no active download URL and are not selected.

The [Sample Adult summary](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Dataset_Documentation/NHIS/2024/adult-summary.pdf)
identifies HHX as a seven-character household identifier. One adult is sampled per
household; the adapter checks HHX uniqueness, SRVY_YR, and RECTYPE=10.
NHIS supplementary joins are disabled. Children are different people, income data
require multiple-imputation handling, pair weights serve pair-level analysis, and
paradata relationships remain unverified here. Shared HHX alone is insufficient.

## Joins and repeated records

NHANES demographics is the base. Direct components need SEQN with finite positive
integral numeric values, no missing keys, and no duplicates. Key dtypes must match;
there is no silent coercion. Left joins use Pandas one_to_one validation. Each join
checks base count, key order, and uniqueness. Reports include matched/unmatched base
records, component records outside the base, added columns, and collisions. Outside-base
records are excluded by the explicit left-join policy and counted, not silently lost.

The default collision policy is error. Setting collision_policy='prefix' preserves
both variables by renaming an incoming collision to COMPONENT__VARIABLE. Secondary
collisions still fail. Output column provenance includes original names/components.
The shared key is retained once from the base.

Declared repeated/lookup components and inventory-blocked files are excluded before
download. A candidate component with repeated keys is excluded after inspection and
reported. Unexpected repeats in a declared respondent component fail. Base duplicates
always fail. No aggregation or arbitrary collapsing is performed.

[Medication documentation](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/RXQ_RX_J.htm)
describes drug-level records requiring a separately designed person-level transformation.
[Dietary documentation](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DR1IFF_J.htm)
distinguishes food-level data from daily total-intake files. Future work may consider
the documented totals; Stage 1 does not aggregate. Individual-supplement files are
flagged for review and reference databases are excluded from respondent merges.

## Representation and integrity

CSV loading uses strings, strict field counts, duplicate-header rejection, and one
unambiguous CSV member per ZIP. Only empty fields become Pandas NA. Leading zeros,
literal NA, whitespace, response codes, and decimal text are preserved. NHIS weights
retain their textual precision; numeric typing is a downstream decision. Pandas reads
XPT with UTF-8; numeric columns, including SEQN, remain floating point. SAS missing
values become NaN; special missing-tag distinctions are not retained in the frame.
Original XPT bytes remain authoritative. Other character encodings are unverified.

Downloads restrict URLs and redirects to HTTPS CDC hosts, check Content-Length where
available, parse temporary files, and publish atomically. ZIP CRC, XPT headers, and
80-byte record boundaries are checked. Optional expected_bytes, expected_rows, and
sha256 fields allow stronger pinning. These checks cannot detect every syntactically
valid truncation. Previously downloaded files are checked against sidecar hashes;
local files without sidecars have unverified acquisition dates/upstream identity.

Final validation runs outside the adapter. Parquet is read back and compared for
Pandas equality before publication. Failure manifests record completed validations
and errors. Parser errors are sanitized to avoid logging respondent values.
There is no automatic retry loop or concurrent-writer lock. Retry the command after
network failures and avoid concurrent writes to the same output. Refresh preserves
original files and archives changed versions; default runs retain the original.

## Configuration and extension

Schema version 1 retains [survey] and [experiment]. [ingestion] requires dataset_id,
base_component, output_dir, report_dir, inventory_path, and components. Each component
has id, filename (basename), format (xpt/csv/csv_zip/parquet), structure
(respondent/candidate/repeated/lookup), documentation_url, and optional CDC url,
expected_bytes, expected_rows, and sha256. Omitting url supports local-only ingestion.
Extra fields are not acted upon. Paths resolve relative to the config. The seed is
recorded, not used for modeling.

For a new NHANES cycle, copy the config, change release/dataset_id/raw_dir and component
names/URLs, then obtain and review a separate inventory and dictionaries. The catalogue
refresher uses the cycle start year. For another NHIS year, supply a reviewed inventory
and config; automatic NHIS catalogue refresh currently supports 2024 only. Check that
the identifier and record-type rules still apply before executing.

A local unrelated source can now select `tabular_csv`: one respondent CSV,
no remote acquisition, identifier=None, no component joins, a reviewed inventory,
and separate variable_json documentation for Stage 2. The legacy survey/release
configuration fields identify the source and dataset version, not survey assumptions.
The public run-pipeline command exercises all stages and writes manifest-linked configs.
Its synthetic integration test is in tests/test_verification.py.

Other sources still need an explicit small SourceAdapter implementation and dispatch
registration. Shared validation now snapshots the base frame before assembly and
rejects changes to any original column/value, including in-place adapter mutations.

The XPORT reader now checks the original IBM numeric bytes and decodes canonical
all-zero fields as zero. It never converts arbitrary tiny nonzero values to zero;
special missing codes remain missing. Per-component decoding counts appear in Stage 1
manifests. See verification_report.md for the 19,626-cell NHANES correction and
preserved historical artifacts. The layout helper depends on checked pandas XPORT
reader attributes; unsupported layouts fail explicitly.

ClassificationTask and its ID-based loading API are implemented in survey_ml.classification.
Downstream developers do not need source-specific ingestion functions.
