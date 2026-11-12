# Stage 1 completion report

Validated November 11, 2026 (America/Los_Angeles). Scope stops at source ingestion, within-source assembly, validation, and storage. No scientific results or classification tasks were produced.

## Actual CDC data processed

| Dataset | Rows | Columns | Unique IDs | Missing IDs | Duplicate ID rows |
|---|---:|---:|---:|---:|---:|
| nhanes_2017_2018 | 9,254 | 220 | 9,254 | 0 | 0 |
| nhis_2024 | 32,629 | 630 | 32,629 | 0 | 0 |

## Files downloaded and processed

Original data files and nine linked variable-dictionary snapshots were downloaded from CDC. Later runs reused cached files. Original raw bytes and ZIP packaging were retained.

| File | Bytes | Rows | Columns |
|---|---:|---:|---:|
| DEMO_J.XPT | 3,412,720 | 9,254 | 46 |
| MCQ_J.XPT | 5,420,800 | 8,897 | 76 |
| DIQ_J.XPT | 3,851,840 | 8,897 | 54 |
| BMX_J.XPT | 1,466,000 | 8,704 | 21 |
| BPX_J.XPT | 1,466,000 | 8,704 | 21 |
| GHB_J.XPT | 103,520 | 6,401 | 2 |
| GLU_J.XPT | 98,480 | 3,036 | 4 |
| TCHOL_J.XPT | 179,680 | 7,435 | 3 |
| adult24csv.zip | 5,543,360 | 32,629 | 630 |

## NHANES join results

All seven joins were left, one-to-one, on SEQN. Every join retained the same 9,254 base identifiers in the same order. No column collisions or component-only respondents occurred.

| Component | Matched base | Unmatched base | Outside base | Variables added |
|---|---:|---:|---:|---:|
| MCQ_J | 8,897 | 357 | 0 | 75 |
| DIQ_J | 8,897 | 357 | 0 | 53 |
| BMX_J | 8,704 | 550 | 0 | 20 |
| BPX_J | 8,704 | 550 | 0 | 20 |
| GHB_J | 6,401 | 2,853 | 0 | 1 |
| GLU_J | 3,036 | 6,218 | 0 | 3 |
| TCHOL_J | 7,435 | 1,819 | 0 | 2 |

NHIS retained Sample Adult directly; no supplementary joins were performed.

## Inventoried but not processed

NHANES: 134 catalogue entries, 8 processed, 126 not processed. NHIS: 6 file groups, Sample Adult processed, 5 not processed (Child, adult/child imputed income, parent-child pair weights, paradata). Exact filenames are listed in [stage1_results.json](stage1_results.json), with full source metadata in the [NHANES inventory](inventories/nhanes_2017_2018.md) and [NHIS inventory](inventories/nhis_2024.md).

Repeated-record exclusions are recorded separately in the inventory JSON. RXQ_RX_J and DR1IFF_J/DR2IFF_J are documented repeated-record files. Individual supplement files are flagged for review; lookup databases are not respondent tables. None were part of the eight-component execution, so no selected real-data component was dropped or aggregated. Runtime detection/exclusion of repeated candidates was verified with synthetic fixtures.

## Outputs and provenance

- Table: [data/harmonized/nhanes_2017_2018.parquet](../data/harmonized/nhanes_2017_2018.parquet)
- Final validated manifest: [outputs/ingestion/nhanes_2017_2018/20261112T014031_bd7fef67/manifest.json](../outputs/ingestion/nhanes_2017_2018/20261112T014031_bd7fef67/manifest.json)
- Table: [data/harmonized/nhis_2024.parquet](../data/harmonized/nhis_2024.parquet)
- Final validated manifest: [outputs/ingestion/nhis_2024/20261112T014033_4b746231/manifest.json](../outputs/ingestion/nhis_2024/20261112T014033_4b746231/manifest.json)

Each manifest includes per-variable missingness/dtypes, input hashes and dictionary snapshots, configuration, versions, seed, Git revision/dirty state, output hash, joins, and column provenance. The manifest directory also contains inspection-enriched inventory.json and excluded.json. Aggregate reproducibility results are retained in stage1_results.json; large data/reports remain ignored by Git.

## Verification

- Stage 0 baseline: all original 20 tests passed before implementation; baseline commit 341d410.
- Final full suite: 70 passed, including 68 synthetic/regression checks and 2 opt-in real-CDC integration checks; no failures or skips in this run.
- Real-data tests independently compared all output columns with original source values, checked identifier uniqueness, base preservation, and source/output SHA-256 hashes.
- Editable installation succeeded after changes; pip check reported no broken requirements. Installed CLI commands and later-stage failure behavior were verified.
- Initial test failures exposed a synthetic XPT writer bug and Windows sandbox restrictions on atomic renames. The fixture was corrected; final tests ran outside the restrictive sandbox and passed.
- Python 3.11, other operating systems, other releases, and unselected components were not integration-tested. Routine pytest intentionally skips the two real-data checks unless --run-integration is supplied.

## Stage 2 issues and limitations

- Most unprocessed NHANES component structures and eligibility details remain unverified. Review dictionaries before expanding selection.
- NHIS supplementary joins are deliberately disabled, including multiple-imputation files. Automatic NHIS catalogue refresh currently supports 2024 only.
- Stored NHIS fields are strings, preserving codes/leading zeros. Decide numeric types and missing-value sentinels explicitly in Stage 2; only empty CSV fields currently count as null.
- XPT uses Pandas numeric decoding and UTF-8 text. SAS special-missing-tag distinctions are not retained in DataFrames; raw XPTs remain authoritative.
- Missingness includes eligibility and design effects; no clinical recoding, imputation, population estimation, or harmonization was performed. Review weights, subsamples, and variable-specific universes before analysis.
- Integrity checks detect common corruption but cannot prove completeness of every syntactically valid file without pinned checksums/counts. There is no concurrent-writer lock or automatic retry.
- The Ali and Smith PDF was not analyzed for Stage 1. The classification interface is a Protocol only, reserved for Stage 3.

See [ingestion methodology](ingestion.md) for configuration extension and source-adapter contracts.
