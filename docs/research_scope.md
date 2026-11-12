# Research scope and configuration

The planned study asks whether information-theoretic dataset meta-features improve
classifier selection. Ali and Smith (2006), *On Learning Algorithm Selection for
Classification*, is a user-provided conceptual reference. The supplied PDF has not
been analyzed or copied into this scaffold. No formulas or findings are attributed
to it here. Review the paper before designing scientific implementations.

NHANES 2017–2018 and NHIS 2024 are independent releases from independent surveys.
The source links in configs are user-provided landing pages, not verified download
manifests. Data acquisition, component selection, respondent keys, target choice,
and missing-value handling remain future work. No data is downloaded by this project.

Each TOML file pairs survey settings with experiment settings. Copy a config for a
new release or experiment. Schema version 1 requires nonempty survey.name,
survey.release, survey.raw_dir, experiment.name, and an integer random_seed between
0 and 2**32 - 1. Paths are relative to the TOML file, not the shell working directory.
Additional fields are allowed for future stages but are not validated or consumed.
Configuration validation does not check source availability, data existence, or
scientific suitability. A seed is recorded now but no model is trained.

Future stages: ingestion → harmonization → classification dataset construction →
metafeatures → benchmarking → meta-selection. Their package directories are empty
extension points. The CLI reserves stage names and fails explicitly until they
are implemented. Experiment design must address the limited number of independent
datasets and distinguish exploratory evidence from out-of-dataset generalization.
