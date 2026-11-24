# Stage 4.1 prototype results

The six-model comparison completed on November 20, 2026 using the two existing,
separately constructed diabetes-history tasks. These are unweighted sample
classification results with fixed settings, not population estimates, clinical
validation, or evidence that meta-features improve classifier selection.

NHANES 2017–2018: `svm_l1` had the highest mean validation ROC-AUC (0.8367; Random Forest 0.8329, difference +0.0038).

NHIS 2024: `svm_l1` had the highest mean validation ROC-AUC (0.8383; Random Forest 0.8315, difference +0.0068).

## Tasks and evaluation

| Task | Retained rows | Predictors | Train rows | Test rows | Train positive | Test positive |
| --- | --- | --- | --- | --- | --- | --- |
| NHANES 2017–2018 | 5,393 | 47 | 4,314 | 1,079 | 701 | 175 |
| NHIS 2024 | 32,600 | 42 | 26,079 | 6,521 | 2967 | 742 |

The inputs are the checksum-verified bundles under
`data/reproductions/notebook_20261115T014505Z_e2a83a62/`, with one classification
directory per survey. They are the available notebook-reproduced bundles, rather
than the `data/verification/*_final_a/` paths referenced by older reports. This
report uses only this fresh run's scores and does not substitute historical scores.
NHANES and NHIS respondents were never pooled or joined.

NHANES retains adults aged 20+ with DIQ010 yes/no responses; its target audit
excludes 3,685 observations for age eligibility, 172 eligible borderline responses,
and four eligible unknown responses. NHIS retains Sample Adults aged 18+ with
DIBEV_A yes/no responses; 18 refused and 11 unknown responses are excluded.
Both targets represent self-reported diagnosis history, not laboratory diabetes
status or incident disease. The saved coding maps yes to 1 and no to 0; label 1
is positive for all metrics.

The saved approximately 80/20 train/test assignments were reused unchanged.
Five shuffled folds with seed 42 were constructed within training only; fitting
seeds were 43–47 and final training fits used seed 42. Training group IDs are
unique in both tasks, so both use `StratifiedKFold`; NHIS's repeated saved group
is entirely in its test partition. All known groups remain within partitions.
Public group IDs cannot rule out every unsaved household or sampling dependency.

Numeric median imputation, categorical most-frequent imputation and one-hot
encoding were fitted within each training fold. Numeric scaling was additionally
fitted for GaussianNB and the three SVMs. ROC-AUC and average precision use SVM
decision scores and positive-class probabilities for the other models. Balanced
accuracy uses each estimator's default prediction rule. Random Forest and SVMs
use balanced class weights; GaussianNB and XGBoost use their unweighted fitting
settings. Hyperparameters, thresholds and calibration were not tuned.
The [Stage 4.1 methodology](stage4.1_prototype.md) lists all fixed settings.

## Training cross-validation performance

Values are arithmetic mean ± sample standard deviation across five validation
folds per task. Standard deviations describe fold variation; they are not standard
errors, confidence intervals, or significance tests. Training sets overlap across
folds, and fold results are correlated. All six models use the same folds.

| Task | Classifier | ROC-AUC | Average precision | Balanced accuracy |
| --- | --- | --- | --- | --- |
| NHANES 2017–2018 | `random_forest` | 0.8329 ± 0.0108 | 0.4841 ± 0.0140 | 0.6672 ± 0.0065 |
| NHANES 2017–2018 | `gaussian_nb` | 0.7493 ± 0.0218 | 0.3468 ± 0.0289 | 0.6909 ± 0.0184 |
| NHANES 2017–2018 | `xgboost` | 0.8272 ± 0.0047 | 0.4809 ± 0.0292 | 0.6337 ± 0.0192 |
| NHANES 2017–2018 | `svm` | 0.8358 ± 0.0089 | 0.4866 ± 0.0325 | 0.7622 ± 0.0058 |
| NHANES 2017–2018 | `svm_l1` | 0.8367 ± 0.0125 | 0.4997 ± 0.0402 | 0.7600 ± 0.0097 |
| NHANES 2017–2018 | `svm_l2` | 0.8354 ± 0.0128 | 0.4984 ± 0.0410 | 0.7575 ± 0.0100 |
| NHIS 2024 | `random_forest` | 0.8315 ± 0.0066 | 0.3717 ± 0.0173 | 0.6368 ± 0.0130 |
| NHIS 2024 | `gaussian_nb` | 0.7688 ± 0.0030 | 0.2622 ± 0.0040 | 0.7054 ± 0.0043 |
| NHIS 2024 | `xgboost` | 0.8295 ± 0.0069 | 0.3775 ± 0.0166 | 0.5718 ± 0.0041 |
| NHIS 2024 | `svm` | 0.8309 ± 0.0073 | 0.3616 ± 0.0130 | 0.7541 ± 0.0068 |
| NHIS 2024 | `svm_l1` | 0.8383 ± 0.0060 | 0.3938 ± 0.0150 | 0.7609 ± 0.0065 |
| NHIS 2024 | `svm_l2` | 0.8382 ± 0.0059 | 0.3936 ± 0.0149 | 0.7606 ± 0.0063 |

## Held-out descriptive performance

Each pre-specified model was fitted on the complete saved training partition and
scored once on its saved test partition. Test observations were excluded from
meta-feature computation, training cross-validation and winner labelling.
These saved test partitions were used in earlier project comparisons and are
not fresh external validation. Comparing their scores here does not evaluate
the meta-selector, and test scores were not used for hyperparameter tuning.

| Task | Classifier | Test rows | ROC-AUC | Average precision | Balanced accuracy |
| --- | --- | --- | --- | --- | --- |
| NHANES 2017–2018 | `random_forest` | 1,079 | 0.8176 | 0.3867 | 0.6496 |
| NHANES 2017–2018 | `gaussian_nb` | 1,079 | 0.7295 | 0.3130 | 0.6698 |
| NHANES 2017–2018 | `xgboost` | 1,079 | 0.8064 | 0.3964 | 0.6149 |
| NHANES 2017–2018 | `svm` | 1,079 | 0.8179 | 0.4017 | 0.7349 |
| NHANES 2017–2018 | `svm_l1` | 1,079 | 0.8271 | 0.4548 | 0.7515 |
| NHANES 2017–2018 | `svm_l2` | 1,079 | 0.8268 | 0.4543 | 0.7520 |
| NHIS 2024 | `random_forest` | 6,521 | 0.8343 | 0.3566 | 0.6358 |
| NHIS 2024 | `gaussian_nb` | 6,521 | 0.7713 | 0.2650 | 0.7066 |
| NHIS 2024 | `xgboost` | 6,521 | 0.8392 | 0.3802 | 0.5601 |
| NHIS 2024 | `svm` | 6,521 | 0.8382 | 0.3633 | 0.7628 |
| NHIS 2024 | `svm_l1` | 6,521 | 0.8448 | 0.3771 | 0.7721 |
| NHIS 2024 | `svm_l2` | 6,521 | 0.8448 | 0.3772 | 0.7721 |

ROC-AUC, average precision and balanced accuracy measure different aspects of
performance. Differences in class balancing and default prediction rules also
affect balanced accuracy; the largest value in one column is not a universal
classifier ranking. Average precision depends on class prevalence, so comparing
its magnitude between these two survey tasks is not a controlled model comparison.

## Fold winners and selector status

Fold winners use the highest validation ROC-AUC among all six candidates; a tie
for the highest score prevents assigning a winner. Counts below are descriptive.

| Task | `random_forest` | `gaussian_nb` | `xgboost` | `svm` | `svm_l1` | `svm_l2` |
| --- | --- | --- | --- | --- | --- | --- |
| NHANES 2017–2018 | 2 | 0 | 0 | 0 | 3 | 0 |
| NHIS 2024 | 0 | 0 | 0 | 0 | 4 | 1 |

Status: `fitted_in_sample_prototype_only`. Fold-level rows within a task are correlated; this is not a generalization estimate.

The selector has no independent meta-level evaluation. Any saved selector
predictions are in-sample demonstrations; only classes observed as fold
winners can be learned. Two source groups and correlated folds cannot
establish classifier-selection generalization or improvement from the descriptors.

## Training-fold descriptors

These are means over the five fitting subsets, in bits, using the corrected
`observed_quantiles_v2` discretization. They describe the reviewed predictors and
observed labels under this coding and missingness treatment. They do not explain
causally why a classifier wins, and differ with population and predictor choices.

| Descriptor | NHANES 2017–2018 | NHIS 2024 |
| --- | --- | --- |
| mean_feature_target_mi_bits | 0.012939 | 0.009791 |
| max_feature_target_mi_bits | 0.098059 | 0.059816 |
| mean_pairwise_feature_mi_bits | 0.063724 | 0.019326 |
| mean_conditional_feature_mi_given_target_bits | 0.071655 | 0.019091 |
| mean_conditional_feature_target_mi_bits | 0.020870 | 0.009556 |
| target_entropy_bits | 0.640243 | 0.511183 |
| mean_feature_entropy_bits | 1.827995 | 1.164294 |
| mean_class_conditional_js_divergence_bits | 0.023534 | 0.024108 |

## Reproducibility and verification

The versioned [experiment configuration](../configs/experiments/stage4_1.toml)
records repository-relative bundle paths, all six candidates, five folds and seed 42.
Generated artifacts remain local and ignored by Git in
`outputs/stage4_1_20261120_v1/`:

- `environment.freeze.txt`: resolved installed environment, frozen before fitting.
- `experiment.toml`, `run.py`, `run.log`, `run_record.json`: configuration snapshot,
  executed driver, log, elapsed time, warning counts and configuration/environment hashes.
- `results/`: schema-4 metadata, 60 fold/classifier performance rows, 12 held-out
  performance rows, 10 descriptor rows, 30,393 training fold assignments,
  and any available meta-example/selector tables. Metadata includes effective
  settings, input/output checksums, code hashes and installed versions.
- `verify.py`, `verification.json`: independent artifact checks and their aggregate result.

The driver was invoked from the repository root with
`.venv/bin/python -u outputs/stage4_1_20261120_v1/run.py`; its output was saved in
`run.log`. The driver is retained locally with the run. To replay through the
public API from the root, first freeze the environment into a fresh directory:

```bash
mkdir -p outputs/stage4_1_replay
.venv/bin/python -m pip freeze --all > outputs/stage4_1_replay/environment.freeze.txt
.venv/bin/python - <<'PYTHON'
from pathlib import Path
import tomllib
from survey_ml.prototype import run

root = Path.cwd()
config = tomllib.loads((root / "configs/experiments/stage4_1.toml").read_text())
run([root / path for path in config["task_directories"]],
    root / "outputs/stage4_1_replay/results",
    folds=config["folds"], seed=config["seed"], classifiers=config["classifiers"])
PYTHON
```

Choose another fresh directory if replay results already exist; existing results
are never overwritten. Run inputs must be available locally. The frozen file
records this environment, including the editable checkout; reproducing it also
requires the recorded package source bytes. This dirty checkout is not a committed
release or a portable locked deployment.

Runtime: Python 3.14.4; survey-ml 0.1.0, pandas 2.3.3, numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1, pyarrow 23.0.1, xgboost 3.4.1. Model-run elapsed time was
1010.89 seconds (not a controlled runtime benchmark).
Git base: `9bd82279738e77af3e779cdffe20cc6b6923085a`; dirty working tree: `True`.
The source-byte checksums in metadata identify the uncommitted implementation.

Checksums:

- Configuration snapshot: `7abecf3efc71b430fc233b2dde670871c1df36c08a0946de51ca205fa04585d4`.
- Frozen environment: `62525a13be95e432a4bfb424780122149a532a39fcba3caad804b1bdf33593ca`.
- Run metadata: `7ee83ccb9b86270f23c039d00e7efdd620746dadfaf4b460648cbda3e4417ce3`.

No warnings were recorded during model fitting or scoring.

Verification passed for input/output checksums, recorded source hashes, unchanged
frozen environment, finite metrics/descriptors, complete candidate matching,
training-only fold coverage, exclusion of test observations, group preservation,
reported fold counts and independently reconstructed winner examples. Existing
task bundles and historical output directories were preserved.

The regression suite passed: **220 passed, 10 skipped**, zero failures
(`.venv/bin/python -m pytest -q`, 18.41 seconds). The skipped tests are opt-in CDC
integration tests whose configured `data/verification` and historical verification
artifacts are absent from this checkout; the available reproduction bundles were
instead checked directly for this run. `pip check` and `git diff --check` passed.

Survey weights, strata and PSUs remain outside the predictors and were not used
for model fitting, scoring, fold allocation or uncertainty estimates. NHANES MEC
scope/design review is still needed for population inference; NHIS's original
weights/design metadata likewise do not make these unweighted scores population
estimates. Cross-sectional predictors can reflect consequences of a diagnosis.
The analysis therefore supports a descriptive comparison on these particular
saved tasks, without clinical, causal, population-wide or selector-generalization claims.
