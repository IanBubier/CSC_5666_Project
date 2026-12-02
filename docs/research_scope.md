# Research scope

The research asks whether information-theoretic dataset meta-features improve
classifier selection. Ali and Smith (2006), On Learning Algorithm Selection for
Classification, remains a conceptual reference supplied by the user. Its PDF was
not analyzed for Stage 1; no formulas or findings are attributed to it here.

Stage 1 acquires and validates source records. It does not harmonize variables,
define clinical targets, impute, estimate meta-features, or train models.
The data/harmonized directory stores unharmonized source tables.

NHANES and NHIS remain independent datasets. NHANES left joins retain every
demographics respondent, including those without examinations or laboratory values.
Missingness may reflect eligibility, nonresponse, or design; this stage neither
distinguishes those mechanisms nor recodes response sentinels.

Before Stage 2, review eligibility and measurement protocols in the cached dictionaries.
Weights, strata, clusters, and population scope require explicit analytic decisions.
No population estimates or classifier-selection conclusions were produced.

SourceDataset contains source records and provenance. ClassificationTask now provides
X, y, feature_types, metadata/provenance, groups, splits and audit tables. The legacy
ClassificationDataset protocol remains compatible. Downstream code should consume
the classification interface rather than import source loading functions.

The 108 registered tasks share 18 source releases. Evaluation must account for
related releases and prevent leakage across related observations,
and distinguish exploratory associations from external validation. The Stage 4
prototype defines entropy, mutual information and discretization in
[its methodology](stage4_prototype.md). Equivalent variables and noise–signal
ratio remain future decisions.

Stages 2 and 3 provide conservative standardization and paired six- and ten-predictor
tasks for diabetes, hypertension and asthma diagnosis history. See the
[release guide](prediction_questions.md). The original functional audit verified byte-level
XPT zero correction in regenerated outputs and reviewed the NHIS age/sleep types.
A minimal local CSV adapter and documented
single-command workflow demonstrate source independence. Scientific restrictions
and provenance are described in verification_report.md. The downstream Stage 4
prototype now computes eight information-theoretic descriptors and benchmarks
Random Forest/GaussianNB, with an optional in-sample logistic selector. Its historical
numerical report predates correctness fixes and requires regeneration before reuse.
Independent meta-level evaluation and evidence of improved selection remain future work.
