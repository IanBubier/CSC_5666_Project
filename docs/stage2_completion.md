# Stage 2 completion report

Validated November 11, 2026 (America/Los_Angeles). Stage 2 provides reusable documentation extraction, metadata typing, conservative missingness/representation transformations, schema comparison, and separate standardized exports. No classification targets or downstream research stages were implemented.

## Coverage and preserved populations

| Dataset | Respondents | Variables | Verified definitions | Incomplete | Absent | Documented | Verified coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| nhanes_2017_2018 | 9,254 | 220 | 220 | 0 | 0 | 100.00% | 100.00% |
| nhis_2024 | 32,629 | 630 | 628 | 2 | 0 | 100.00% | 99.68% |

Every column has a dictionary entry and source provenance. Verified coverage means parsed labels, descriptions, and eligibility with no field conflicts; it does not mean all variable semantics, units, or skips are resolved. NHIS REPWRKDYTC_A and LEGMSTAT_A have blank Universe Description fields in the original codebook; their explicit Universe expressions are retained. No definitions were fabricated.

All identifiers, respondent counts, column names/order, protected weights, survey-design fields, and release metadata were preserved. Both Stage 1 Parquet SHA-256 hashes still match their Stage 1 manifests. Raw source files were not edited.

## Semantic type distributions

| Type | NHANES | NHIS |
|---|---:|---:|
| continuous | 24 | 0 |
| discrete | 5 | 0 |
| binary | 72 | 367 |
| nominal | 77 | 163 |
| ordinal | 1 | 1 |
| temporal | 0 | 3 |
| identifier | 1 | 1 |
| survey_weight | 3 | 1 |
| survey_design | 2 | 2 |
| administrative | 2 | 1 |
| unknown | 33 | 91 |

Unknown means a semantic interpretation was withheld, not that a column was omitted. Source ranges can mix quantities with valid special/censored codes. Storage types are recorded independently.

## Transformations and missingness

| Dataset | Variables with operations | Before null cells | Documented new nulls | After null cells | Unresolved semantic types | Unresolved representations |
|---|---:|---:|---:|---:|---:|---:|
| nhanes_2017_2018 | 200 | 1,196,100 | 5,234 | 1,201,334 | 33 | 40 |
| nhis_2024 | 602 | 9,832,671 | 171,813 | 10,004,484 | 91 | 91 |

These are descriptive quality-control cell counts, not dataset meta-features. Safe operations include exact documented missing-code recoding, categorical dtype/code normalization, reviewed numeric dtype conversions, and two explicit ordinal orders. No units required conversion in the actual survey runs; unit conversion and structural-null annotation were tested with synthetic data. An unresolved numeric type can still have a safely documented refused/unknown code recoded.

Missingness reason matrices distinguish observed values, unrecognized codes, refusals, unknown responses, not-ascertained responses, structural missingness where explicit, and unresolved null causes. Complex skip logic was not inferred. Optional rules never overwrite a valid response merely because a structural condition matches.

## Outputs and audit records

### nhanes_2017_2018

- Standardized table: [data/standardized/nhanes_2017_2018.parquet](../data/standardized/nhanes_2017_2018.parquet)
- Missingness matrix: [data/standardized/nhanes_2017_2018.missingness.parquet](../data/standardized/nhanes_2017_2018.missingness.parquet)
- Complete variable dictionary: [outputs/harmonization/nhanes_2017_2018/20261112T063939_08e2cd80/dictionary.json](../outputs/harmonization/nhanes_2017_2018/20261112T063939_08e2cd80/dictionary.json)
- Per-variable QC/operations: [outputs/harmonization/nhanes_2017_2018/20261112T063939_08e2cd80/quality_report.json](../outputs/harmonization/nhanes_2017_2018/20261112T063939_08e2cd80/quality_report.json)
- Manifest: [outputs/harmonization/nhanes_2017_2018/20261112T063939_08e2cd80/manifest.json](../outputs/harmonization/nhanes_2017_2018/20261112T063939_08e2cd80/manifest.json)

### nhis_2024

- Standardized table: [data/standardized/nhis_2024.parquet](../data/standardized/nhis_2024.parquet)
- Missingness matrix: [data/standardized/nhis_2024.missingness.parquet](../data/standardized/nhis_2024.missingness.parquet)
- Complete variable dictionary: [outputs/harmonization/nhis_2024/20261112T063953_525b471c/dictionary.json](../outputs/harmonization/nhis_2024/20261112T063953_525b471c/dictionary.json)
- Per-variable QC/operations: [outputs/harmonization/nhis_2024/20261112T063953_525b471c/quality_report.json](../outputs/harmonization/nhis_2024/20261112T063953_525b471c/quality_report.json)
- Manifest: [outputs/harmonization/nhis_2024/20261112T063953_525b471c/manifest.json](../outputs/harmonization/nhis_2024/20261112T063953_525b471c/manifest.json)

Each manifest records configuration/rules, input/document hashes, library/Python versions, Git revision/dirty state, seed, output hashes, and explicit failures. Original values are recoverable from the unchanged checksummed Stage 1 table. Per-run dictionary/report snapshots remain available when convenience outputs are regenerated.

## Validation and limitations

- Baseline: all 70 existing tests passed before Stage 2, including the two Stage 1 real-data checks.
- Final suite: 111 passed; no failures or skipped tests with --run-integration. This includes four real-data tests and synthetic parser, typing, mapping, numeric precision, missingness, preservation, schema-comparison, CLI, and Parquet tests.
- The old harmonization-placeholder assertion was replaced by working Stage 2 CLI tests. All later-stage placeholders and existing ingestion tests remain.
- Editable installation with BeautifulSoup and pypdf succeeded; pip check found no broken requirements. CLI imports and commands were verified on Windows/Python 3.12.3.
- Initial sandboxed baseline tests could not perform atomic file renames. They passed outside that restriction. Other platforms/Python versions and additional releases were not tested.

**Important Stage 1 decoder limitation:** a synthetic XPT fixture with an exact zero was decoded by the installed Pandas reader as 5.397605346934028e-79. Similar tiny values appear in NHANES source tables. Stage 2 preserves and flags them rather than silently repairing data or modifying Stage 1. A separate, validated ingestion-reader correction and deliberate regeneration decision are required before analyses relying on zero-valued NHANES responses or weights. The original 70-test baseline did not exercise zero-valued XPT measurements.

NHANES columns flagged for this artifact: RIDAGEYR, RIDAGEMN, RIDEXAGM, DMDEDUC3, DMDHHSZA, DMDHHSZB, DMDHHSZE, WTMEC2YR, INDFMPIR, DID250, DID260, DID341, DID350, BPXDI1, BPXDI2, BPXDI3, BPXDI4, WTSAF2YR.

Other limitations: unknown semantics for some ranges/mixed codes; exact nonresponse-label matching is intentionally conservative; some PDF notes span pages or contain undecodable characters; not all eligibility/skip logic can be evaluated from public variables. NHIS weights remain original strings because design metadata is protected. Future analysis must review numerical weight conversion, top coding, subsamples, and missingness. No additional cycles were downloaded.

Exact unresolved-variable lists, review lists, type distributions, reason counts, and checksums are retained in [stage2_results.json](stage2_results.json). Full per-variable issues are in the quality reports linked above.

## Files created or modified

- New harmonization modules: documentation.py, metadata.py, dictionary.py, settings.py, transform.py, schema.py, pipeline.py; updated package initializer.
- Added source-specific TOML overrides in configs/harmonization and Stage 2 paths/document specs in both survey configs.
- Extended CLI/config validation and added BeautifulSoup/pypdf dependencies.
- Added test_harmonization.py, test_harmonization_cli.py, test_stage2_integration.py; updated only the activated-stage placeholder test.
- Added data/standardized and data/metadata directory markers; generated tables, dictionaries, and reports remain ignored by Git.
- Updated README/research documentation and added harmonization methodology, this completion report, aggregate results, and the frozen Stage 2 environment.

See [Stage 2 methodology](harmonization.md) for commands and extension contracts.
