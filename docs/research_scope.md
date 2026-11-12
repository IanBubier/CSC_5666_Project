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

SourceDataset contains source records and provenance. ClassificationDataset is only
a Protocol reserving X, y, feature_types, dataset_id, provenance, and optional groups
for Stage 3. Nothing constructs a classification dataset now. Downstream code should
consume source-neutral contracts rather than import source loading functions.

Two releases cannot establish broad classifier-selection generalization. Future
design must define independent tasks, prevent leakage across related observations,
and distinguish exploratory associations from external validation. Definitions of
entropy, mutual information, discretization, equivalent variables, and noiseâ€“signal
ratio remain future decisions.

Stage 2 now adds source-specific documentation extraction and generic conservative
standardization in separate outputs. It retains all respondents/variables and keeps
uncertain meanings explicit. Stage 3 must address the limitations documented in
harmonization.md, including the observed XPT zero-decoding artifact, before analytic
use. No downstream research tasks are implemented.
