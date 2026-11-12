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

Two releases cannot establish broad classifier-selection generalization. Future
design must define independent tasks, prevent leakage across related observations,
and distinguish exploratory associations from external validation. Definitions of
entropy, mutual information, discretization, equivalent variables, and noiseâ€“signal
ratio remain future decisions.

Stages 2 and 3 now provide conservative standardization and two reported
diabetes-history classification tasks. The functional audit verified byte-level
XPT zero correction in regenerated outputs and reviewed the NHIS age/sleep types.
Legacy artifacts remain unchanged. A minimal local CSV adapter and documented
single-command workflow demonstrate source independence. Scientific restrictions
and provenance are described in verification_report.md. Our implementation scope
ends at Stage 3; all meta-features and modeling belong to downstream teammates.
