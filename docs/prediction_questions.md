# Adult diagnosis-history dataset families

The [release matrix](inventories/prediction_question_matrix.tsv) groups 54
release/question pairs by question, then survey and release. Each row identifies
two adult datasets with matching cohorts. Each release has three six-predictor
bundles and three ten-predictor bundles. Four earlier diabetes tasks are also available.

## Eligible respondents in both predictor sets

| Release | Diabetes | Hypertension | Asthma |
|---|---:|---:|---:|
| NHANES 1999–2000 | 4,817 | 4,814 | 4,875 |
| NHANES 2001–2002 | 5,333 | 5,346 | 5,407 |
| NHANES 2003–2004 | 4,970 | 4,987 | 5,034 |
| NHANES 2005–2006 | 4,886 | 4,964 | 4,972 |
| NHANES 2007–2008 | 5,833 | 5,929 | 5,929 |
| NHANES 2009–2010 | 6,092 | 6,206 | 6,211 |
| NHANES 2011–2012 | 5,438 | 5,552 | 5,556 |
| NHANES 2013–2014 | 5,592 | 5,765 | 5,764 |
| NHANES 2015–2016 | 5,585 | 5,713 | 5,715 |
| NHANES 2017–2018 | 5,393 | 5,559 | 5,564 |
| NHANES 2021–2023 | 7,536 | 7,796 | 7,800 |
| NHIS 2019 | 31,341 | 31,330 | 31,339 |
| NHIS 2020 | 31,126 | 31,109 | 31,130 |
| NHIS 2021 | 28,895 | 28,877 | 28,901 |
| NHIS 2022 | 27,143 | 27,128 | 27,146 |
| NHIS 2023 | 28,998 | 28,983 | 29,000 |
| NHIS 2024 | 32,079 | 32,059 | 32,078 |
| NHIS 2025 | 23,782 | 23,758 | 23,783 |

Each count is the number of eligible adults with a usable target in either
version of the task. Both versions include the shared six source columns,
including age in documented whole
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

Review of the release dictionaries confirmed the lifetime smoking threshold,
the three distinct cardiovascular diagnosis questions, and eligibility of
adults 20+. NHANES age is top-coded at 85 through 2005–2006 and at 80 from 2007–2008 onward. NHIS uses 85 throughout. The hypertension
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
labels were checked against original survey responses for all 54 tasks.

NHANES joins the demographics, diabetes, medical conditions, smoking and blood
pressure components once per release. NHIS uses the annual Sample Adult file,
including the main cross-sectional file for 2020. NHIS 2023 and 2024 reuse the
original verified tables. In 2019, NHIS reports interview quarter only. In 2025,
the month field groups November and December and the quarter field identifies a
modified fourth quarter. Both fields stay outside the predictors.
[2025 Sample Adult codebook](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Dataset_Documentation/NHIS/2025/adult-codebook.pdf)

Each added release has a source inventory, such as the
[NHANES 1999–2000 inventory](inventories/nhanes_1999_2000_core6.json).
On a fresh machine, download each file in its `acquisition` list to the specified
project-relative path and verify its SHA-256. Then run the survey and task
configurations with a fresh output directory:

```powershell
.\.venv\Scripts\survey-ml.exe run-pipeline --survey-config configs/nhanes_1999_2000_core6.toml --task-config configs/classification/nhanes_1999_2000_asthma_core6.toml --output-dir data/reproductions/nhanes_1999_asthma_01
```

## Questions and predictors

Use adults aged 20 or older and an explicit yes/no reported professional diagnosis.
For each question, use the six shared concepts below for comparisons across
surveys. Within each survey, the extended set adds its two survey-specific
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

**NHANES.** Adult education (DMDEDUC2) retains the five ordered levels from
less than ninth grade through college graduate or above. Refused (7) and unknown
(9) are missing. Family income relative to the poverty threshold (INDFMPIR) is
continuous, with 5 representing 5 or higher. When diabetes is a predictor,
DIQ010 retains borderline (3) as a separate response. When diabetes is the
target, the eligibility audit excludes that response.

**NHIS.** REGION retains the four Census regions. PHSTAT_A retains the five
ordered levels from excellent (1) through poor (5). Refused (7), not ascertained
(8), and unknown (9) are represented as missing according to each item’s codebook.
Self-rated general health and the other diagnoses are contemporaneous with the
target and can reflect consequences of illness.

**Paired comparisons.** Each extended definition groups identical profiles on
the six shared predictors before making its split. This reproduces the original
grouping even when added predictors distinguish people in the same group. The
[extended inventory](inventories/extended10_verified.json) records class counts,
partition sizes, exclusions and predictor missingness. Validation compares each
bundle with its baseline and the added values with original responses.

Use the registered task ID or the release's `paired/classification/` directory.
The initial NHANES 2017–2018 and NHIS 2024 diabetes pilot artifacts in the
unregistered `data/extended10/<release>/classification/` directories predate
the split correction and are excluded from the verified inventory.

To rebuild one task, use the matching extended survey and classification TOMLs.
For a batch from prepared sources, use a fresh destination:

```powershell
.\.venv\Scripts\survey-ml.exe run-pipeline --survey-config configs/nhanes_2017_2018_extended10.toml --task-config configs/classification/nhanes_2017_2018_diabetes_extended10.toml --output-dir data/reproductions/nhanes_diabetes_extended_01
.\.venv\Scripts\survey-ml.exe build-question asthma --predictor-set extended10 --output-dir data/question_batches/asthma_extended_01
```

## Evidence and build status

The screen checked variable presence in the CDC demographic and questionnaire
lists for each two-year NHANES cycle from 1999–2000 through 2017–2018 and
August 2021–August 2023, and in annual NHIS Sample Adult summaries for
2019–2025. Matrix rows link to release-specific evidence. NHANES identifiers
are displayed in uppercase; match to the actual file schema, including mixed-case
MCQ names. For question wording and response details see the
[NHANES codebooks](https://wwwn.cdc.gov/Nchs/Nhanes/search/DataPage.aspx?Component=Questionnaire)
and [NHIS documentation](https://www.cdc.gov/nchs/nhis/documentation/).

These are concept-level matches. Before expanding the predictor sets, check each codebook's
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
reinterviewed. The individual task splits do not enforce this cross-year evaluation rule. See the [2020 survey documentation](https://www.cdc.gov/nchs/nhis/documentation/2020-nhis.html). The overlapping NHANES 2017–March 2020 combined file is omitted.
Earlier survey designs require their own review. See the
[NHIS design history](https://www.cdc.gov/nchs/hus/sources-definitions/nhis.htm)
and [NHANES combined-release documentation](https://www.cdc.gov/nchs/webinars/nhanes-pre-pandemic-release.html).
