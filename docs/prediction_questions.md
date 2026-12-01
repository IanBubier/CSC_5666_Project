# Adult diagnosis-history dataset families

The [release matrix](inventories/prediction_question_matrix.tsv) groups 54 proposed
tasks by question, then survey and release. Each row describes a separate adult
dataset. The four existing diabetes bundles retain their original eligibility,
predictor lists and IDs. Twelve matrix rows now have prepared six-predictor
bundles. The ten-predictor extensions remain proposals.

## Prepared six-predictor tasks

| Release | Diabetes | Hypertension | Asthma |
|---|---:|---:|---:|
| NHANES 2015–2016 | 5,585 | 5,713 | 5,715 |
| NHANES 2017–2018 | 5,393 | 5,559 | 5,564 |
| NHIS 2023 | 28,998 | 28,983 | 29,000 |
| NHIS 2024 | 32,079 | 32,059 | 32,078 |

Each count is the number of eligible adults with a usable target. All twelve
use the six source columns in the matrix, including age in documented whole
years with the release's upper code preserved. For cross-survey comparisons,
use the public helper below to retrieve the common representation. Each release
keeps one source-group ID across outcomes. Partition assignments are task-specific.

```python
from survey_ml.classification import core6_partition, load_task_by_id

task = load_task_by_id("nhis_2024_hypertension_core6")
X_train, y_train, feature_types = core6_partition(task, "train")
```

The helper uses the saved split and a fixed ordered age category (20–39, 40–59,
60–79, 80+). It maps the documented sex codes to Male/Female and the four
history variables to Yes/No, preserving missing predictors and respondent
indices. Use the returned feature types with these columns. The stored bundles,
ordinary partition API and current Stage 4 CLI use the original representations.

Review of all four release dictionaries confirmed the lifetime smoking threshold,
the three distinct cardiovascular diagnosis questions, and eligibility of
adults 20+. NHANES age is top-coded at 80 and NHIS at 85. The hypertension
target in NHIS includes an interviewer instruction to record yes for a person
taking medication to control high blood pressure. NHANES uses the reported
ever-told response. The NHANES diabetes borderline code is audited as excluded;
the NHIS diabetes question has pregnancy/prediabetes wording and no separate
borderline class. Both asthma targets refer to lifetime diagnosis.

IDs follow `<release>_<question>_core6` (for example,
`nhis_2024_hypertension_core6`). Use `load_task_by_id()` from the project root.
The generated bundles are under `data/core6/<release>/classification/`.
See the [verified inventory](inventories/core6_verified.json) for class counts,
partition sizes, missingness and exclusions. Included source positions and
labels were checked against original survey responses for all twelve tasks.

The two NHANES source configurations ending in `_core6.toml` join DEMO, DIQ,
MCQ, SMQ and BPQ once per release. The NHIS definitions reuse the verified
Sample Adult tables from the earlier preparation runs. To reproduce one task
with locally staged files, supply its survey and task configs to the existing CLI
and choose a fresh directory, for example:

```powershell
.\.venv\Scripts\survey-ml.exe run-pipeline --survey-config configs/nhanes_2015_2016_core6.toml --task-config configs/classification/nhanes_2015_2016_asthma_core6.toml --output-dir data/reproductions/nhanes_2015_asthma_01
```

## Questions and predictors

Use adults aged 20 or older and an explicit yes/no reported professional diagnosis.
For each question, use the six shared concepts below for comparisons across
surveys. Within each survey, the proposed extended set adds its two survey-specific
predictors and the two other diagnosis histories shown here (ten predictors).

| Target | NHANES / NHIS | Other diagnoses in extended set | Exclude from predictors |
|---|---|---|---|
| Ever diagnosed with diabetes | DIQ010 / DIBEV_A | Hypertension, asthma | Diabetes responses, medications, glucose monitoring, diagnosis age and diagnostic glycemic measurements |
| Ever told of hypertension | BPQ020 / HYPEV_A | Diabetes, asthma | Repeat-visit hypertension, hypertension treatment, BP readings and follow-up questions |
| Ever diagnosed with asthma | MCQ010 / ASEV_A | Diabetes, hypertension | Current asthma, age at diagnosis, asthma attacks, inhalers and asthma-related emergency care |

Apply exclusions to skip indicators and missingness derived from those follow-ups
as well. The other diagnoses are contemporary self-reports. Their use is appropriate
for this cross-sectional classification question; onset order is unknown.

| Shared predictor | NHANES | NHIS | Harmonization decision for a common representation |
|---|---|---|---|
| Age | RIDAGEYR | AGEP_A | Use common age bands (20–39, 40–59, 60–79, 80+) to accommodate differing upper age codes. Determine eligibility from valid documented ages; audit indeterminate ages. |
| Recorded sex | RIAGENDR | SEX_A | Map documented response labels. Retain nonresponse as missing. |
| Ever smoked at least 100 cigarettes | SMQ020 | SMKEV_A | Map the lifetime threshold to yes/no. Current smoking and smoking frequency are separate concepts. |
| Ever diagnosed with coronary heart disease | MCQ160C | CHDEV_A | Use only the coronary heart disease question. |
| Ever diagnosed with heart attack | MCQ160E | MIEV_A | Include the myocardial infarction wording. Keep this separate from coronary heart disease. |
| Ever diagnosed with stroke | MCQ160F | STREV_A | Map the ever-diagnosed item to yes/no. |

For the **NHANES extension**, use adult educational attainment (DMDEDUC2)
and family income relative to the poverty threshold (INDFMPIR). Compare category
labels, income-ratio caps and missingness by cycle. For the **NHIS extension**,
use Census region (REGION) and self-rated general health (PHSTAT_A). Align
region labels and the ordered health categories. General health can reflect
consequences of diagnosis, so retain the shared-only version for comparison.
NHIS education was left out of the seven-year extension because the same public
variable was not confirmed across all seven releases.

## Evidence and build status

The screen checked variable presence in the CDC demographic and questionnaire
lists for each two-year NHANES cycle from 1999–2000 through 2017–2018 and
August 2021–August 2023, and in annual NHIS Sample Adult summaries for
2019–2025. Matrix rows link to release-specific evidence. NHANES identifiers
are displayed in uppercase; match to the actual file schema, including mixed-case
MCQ names. For question wording and response details see the
[NHANES codebooks](https://wwwn.cdc.gov/Nchs/Nhanes/search/DataPage.aspx?Component=Questionnaire)
and [NHIS documentation](https://www.cdc.gov/nchs/nhis/documentation/).

These are concept-level matches. Before building a row, check each codebook's
question universe and response codes, including partial-year coverage and proxy
rules, and verify join coverage, class counts and predictor missingness in the
actual file. Preserve borderline, pregnancy-related, refused, unknown and skipped
responses according to the specific question. In particular, document the
disposition of borderline responses and pregnancy wording for diabetes and the
ever-told versus repeated-visit distinction for hypertension.

NHANES requires demographics plus SMQ and MCQ for the shared predictors, and
DIQ/BPQ wherever the target or extended predictors require them. The initial
two-component NHANES pilot therefore needs additional source components.
The NHIS inputs are the annual Sample Adult files. Save each new specification
to a new task ID and bundle. Keep identifiers, weights and sampling design
outside the predictors and report whether analyses are weighted.

Keep all tasks from one release together for selector evaluation. Use a shared
evaluation group across NHIS 2019 and 2020 because some adults were
reinterviewed. The overlapping NHANES 2017–March 2020 combined file is omitted.
Earlier survey designs require their own review. See the
[NHIS design history](https://www.cdc.gov/nchs/hus/sources-definitions/nhis.htm)
and [NHANES combined-release documentation](https://www.cdc.gov/nchs/webinars/nhanes-pre-pandemic-release.html).
