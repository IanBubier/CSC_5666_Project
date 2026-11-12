# Stage 2: documentation, typing, and harmonization

Stage 2 interprets the existing source tables without changing their populations.
NHANES and NHIS remain independent. No targets, predictor selection, imputation,
scaling, one-hot encoding, discretization, meta-features, or models are constructed.

## Documentation and coverage

The NHANES provider parses the eight cached CDC HTML codebooks with BeautifulSoup.
It extracts labels, question text, response tables, ranges, explicit nonresponse
labels, target populations, instructions, and skip destinations. Case-insensitive
name matching is allowed only when unique; both original and documented names remain
in the dictionary.

NHIS uses the official 2024 Adult.sas definitions and full adult-codebook.pdf.
The SAS file is parsed as text, never executed. It provides 630 labels and format
associations. SAS formats are not necessarily exhaustive: some contain only special
codes. PDF response tables add ranges, and PDF metadata adds question text, storage
type, eligibility/universe expressions, notes, and page references. Layout-aware
extraction handles fields stored out of reading order. Multi-page notes and undecodable
characters are flagged for consultation of the original PDF.

Sources:
- [NHIS 2024 documentation](https://www.cdc.gov/nchs/nhis/documentation/2024-nhis.html)
- [NHIS SAS definitions](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Program_Code/NHIS/2024/Adult.sas)
- [NHIS full codebook](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Dataset_Documentation/NHIS/2024/adult-codebook.pdf)
- NHANES per-component URLs are recorded in configs and each dictionary entry.

The new NHIS documents were downloaded in Stage 2; Stage 1 cached only the Adult
summary PDF. These are documentation downloads, not additional survey cycles.

Every Stage 1 column receives a dictionary entry, including unresolved variables.
Coverage distinguishes verified (parsed label, description, eligibility, and no
conflicting parsed fields), incomplete, and absent documentation. This measures
extraction completeness, not a guarantee that every semantic issue is resolved.
Unknown units are null; undefined applicability is not invented. Notes, skipped items,
and universe expressions remain documentary text and are never executed as code.

## Semantic types and representation

The generic engine supports continuous, discrete, binary, nominal, ordinal, temporal,
identifier, survey_weight, survey_design, administrative, and unknown types.
Storage dtype is recorded separately. Observed cardinality and float storage never
determine whether a measurement is continuous.

Explicit exhaustive categories support binary/nominal inference after removing
documented nonresponses. A documented range alone leaves the semantic type unknown:
it can encode measurements, censored quantities, or special valid codes. Reviewed
TOML overrides assign selected NHANES measurement units/types and the protected survey
roles. Two source-defined ordinal rules preserve education/general-health order.
Others remain unordered or unresolved instead of guessing.

Default categorical conversion retains normalized response codes as Pandas categories;
labels remain metadata. It does not create dummy variables or ordinal integers.
Optional category_map rules must be complete and one-to-one. Undocumented codes
prevent category conversion and remain in their source representation with warnings.
Numeric conversion must preserve values/precision; invalid strings, nonintegral
discrete quantities, or unsafe magnitudes leave the nonmissing source values intact.

Identifiers, survey weights, design variables, release/year metadata, and configured
administrative/temporal fields remain byte-for-byte equivalent at the Pandas-value
and dtype level. Thus NHIS weights remain strings; later numeric analytic use needs
an explicitly reviewed conversion. All rows and columns remain in original order.

## Missingness and audit

Only exact codebook labels establish missing-code rules. Refused, Don't know, Not
Ascertained, Not applicable/Not in universe, and explicitly Missing/Not available
are distinguished. The same numeric code can remain a legitimate value in another
variable. A generic numerical threshold is never a missing-value rule.

A separate Parquet matrix records observed, unrecognized, refused, unknown,
not_ascertained, structural, or unresolved states at the same row/column positions.
Pre-existing nulls retain unresolved cause unless an explicit documented structural
rule establishes a reason. Skip destinations and complex NHIS universe expressions
are recorded but not automatically evaluated. No causal inference is made from an
age alone or an absent component. The generic engine also accepts a documented
measurement_missing reason; the current surveys do not assign it without evidence.

Reports record before/after null counts, documented nonresponse counts, structural
counts, null percentages, unrecognized-code counts, type disagreements, constant
and entirely null variables, operations, and review issues. A zero unrecognized-code
count with domain_verified=false means the domain was not verified, not proof of validity.

Original Stage 1 Parquet files are never overwritten. Every run verifies their SHA-256
against the successful ingestion manifest and checks it again before export. The
original files are the authoritative recovery path for source strings, numeric values,
and recoded missing codes. Missingness matrices, code mappings, exact rules, input/
documentation hashes, and per-variable operation counts make changes auditable.
The source file must remain available to recover original values; cleaned tables
alone cannot recover refusal versus unknown codes.

## Configuration and execution

Existing survey TOMLs now include [harmonization] with input_path, source_manifest,
output_dir, report_dir, dictionary_path, rules_path, and documentation entries.
Paths resolve relative to the survey config. Rules live in configs/harmonization.
Each explicit override requires a justification and should reference its dictionary.
Stage 1 manifest references are intentionally pinned; update them only after verifying
a newly ingested table and its source/release.

Example optional rules (synthetic names; not applied to either survey):

```toml
schema_version = 1
source = "example"
release = "version1"

[variables.LENGTH]
semantic_type = "continuous"
units = "cm"
justification = "Source manual defines length in centimeters."
unit_conversion = { from = "cm", to = "m", factor = 0.01, offset = 0 }

[variables.RESPONSE]
semantic_type = "ordinal"
category_order = ["1", "2", "3"]
justification = "Source manual orders these codes from low to high."

[variables.FOLLOWUP]
semantic_type = "continuous"
justification = "Source manual explicitly excludes filter-code 2 from this question."
structural_missing_when = { column = "FILTER", equals = "2" }
```

Structural rules only annotate existing nulls; they never erase a valid value.
Unit rules check source units, finiteness, and inverse conversion. No actual unit
conversion was necessary for the initial independent surveys. Unit conversion and
structural-rule functionality are verified using synthetic tests.

```powershell
.\.venv\Scripts\survey-ml.exe variable-dictionary --config configs/nhanes_2017_2018.toml
.\.venv\Scripts\survey-ml.exe inspect-variable --config configs/nhanes_2017_2018.toml --variable DIQ010
.\.venv\Scripts\survey-ml.exe validate-types --config configs/nhis_2024.toml
.\.venv\Scripts\survey-ml.exe missingness-report --config configs/nhis_2024.toml
.\.venv\Scripts\survey-ml.exe run harmonization --config configs/nhanes_2017_2018.toml
.\.venv\Scripts\survey-ml.exe run harmonization --config configs/nhis_2024.toml
.\.venv\Scripts\python.exe -m pytest --run-integration
```

export-standardized is an alias for the full Stage 2 operation. validate-types and
missingness-report perform the same quality checks but do not export tables.
variable-dictionary generates metadata only; inspect-variable reads that dictionary.
Stage 2 uses the complete Stage 1 table; ingestion --component/--download/--refresh
flags are rejected. PyCharm can use module survey_ml with the same arguments.

Outputs:
- data/standardized/<dataset_id>.parquet
- data/standardized/<dataset_id>.missingness.parquet
- data/metadata/<dataset_id>.json
- outputs/harmonization/<dataset_id>/<run_id>/{manifest,dictionary,quality_report}.json

Outputs are checked by Parquet round-trip equality. Generated files are ignored by
Git; configs, source, tests, concise coverage/quality summaries, and docs are tracked.
Each run preserves a dictionary/report snapshot even if a later run replaces the
convenience outputs. Do not run simultaneous exports to the same dataset ID.

On a new checkout, run Stage 1 first and pin its successful manifest in the config.
Acquire the additional NHIS documentation from the URLs above into
data/raw/nhis_2024/documentation/Adult.sas and adult-codebook.pdf without overwriting
existing files. Missing or unparseable documentation produces unresolved entries
and explicit coverage failures; no substitute definitions are guessed.

## Future sources and releases

The generic dictionary, type validation, transformation, and export functions
contain no NHANES/NHIS variable rules. Documentation formats live in documentation.py;
survey overrides live in TOML. A future independent source can supply the same
metadata structure to standardize() without a survey identifier or weights. No
additional adapter is implemented here.

compare-schemas --left dictionary1.json --right dictionary2.json compares labels,
types, codes, units, ranges, eligibility, notes, and category order. An optional TOML
file with [[mappings]], left, right, and justification records explicit renames.
Even equal metadata is marked as requiring review: no pooling is performed, cross-source
comparison is rejected, and release identity is mandatory for any future combining.
No additional years/cycles were downloaded or processed.

## Current audit status and limitations

The functional audit corrected canonical XPT zeros in Stage 1 by inspecting source
bytes and regenerated separate outputs. Stage 2 does not perform heuristic zero
repair. Historical Stage 2 artifacts remain unchanged; see verification_report.md
for current paths and counts. NHIS AGEP_A and SLPHOURS_A now have documented discrete
types, with top coding and survey rounding/floor conventions retained.

The variable_json provider supports reviewed non-CDC column definitions with label,
description, eligibility and optional responses (code/label strings). Numeric types
require explicit justified rules. JSON is data and is never executed. The provider
uses the same provenance, missing-code, numeric-conversion and preservation checks.

Unknown semantics remain for 33 NHANES and 89 NHIS variables outside the initial
predictor sets. Two NHIS definitions lack source Universe Description text. Some
multi-page PDF notes remain incomplete. Documentation coverage measures extraction,
not full scientific interpretation. Survey weights, subsamples, skip logic and top
coding still require study-specific review. These QC reports are not meta-features.
