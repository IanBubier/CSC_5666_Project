# Stage 4 model-selection hypotheses

This document states the hypotheses before interpreting the expanded-task
prototype. The targets are survey self-reported diagnosis histories, not clinical
diagnoses or recommendations. All findings below are descriptive and exploratory.

## Hypotheses

| Dataset characteristic | Hypothesis about relative performance | Rationale |
|---|---|---|
| Higher mean or maximum feature-target MI | Random Forest may gain balanced accuracy over GaussianNB | Strong informative predictors can support nonlinear decision boundaries and interactions. |
| Higher mean conditional feature-target MI | Random Forest may gain | Information remaining after another feature is known is compatible with incremental or interaction-like structure. |
| Higher pairwise MI or conditional pairwise MI given target | Random Forest may gain | Dependence among predictors is a potential violation of GaussianNB's conditional-independence approximation. |
| Higher class-conditional JS divergence | Random Forest may gain | Greater marginal separation between classes can make flexible decision boundaries useful. |
| Higher target entropy | Relative performance may change | Less skewed labels alter the sensitivity/specificity trade-off measured by balanced accuracy. No direction is assumed. |
| Higher mean feature entropy | Relative performance may change | More varied feature distributions can affect both model families; no direction is assumed. |

These are model-behavior hypotheses, not claims about medical mechanisms or
causal effects of survey variables.

## First descriptive check: RF minus GaussianNB balanced accuracy

The grouped evaluation creates one row per task. The outcome below is the mean
inner-cross-validation balanced-accuracy difference, Random Forest minus
GaussianNB. Spearman correlations use all 108 task rows and therefore are not
independent inferential tests: related tasks share release groups, targets and
respondents. They are reported only to prioritize follow-up evaluation.

| Meta-feature | Spearman correlation with RF minus GaussianNB balanced accuracy |
|---|---:|
| Mean feature-target MI | 0.817 |
| Maximum feature-target MI | 0.754 |
| Mean pairwise feature MI | -0.112 |
| Mean conditional feature MI given target | -0.352 |
| Mean conditional feature-target MI | 0.758 |
| Target entropy | 0.530 |
| Mean feature entropy | -0.340 |
| Mean class-conditional JS divergence | 0.617 |

The observed positive associations for feature-target MI, conditional
feature-target MI, target entropy and JS divergence are consistent with several
hypotheses above. The weak negative raw pairwise-MI association does not support a
simple "more redundancy favors Random Forest" story. None of these correlations
separates the effects of target definition, survey release, predictor set or
shared respondents, so they do not establish why either model wins.

The next analysis should use source-group-held-out task-level evaluation and
report variation across held-out release groups. Adding a regularized base-level
logistic regression provides a useful third comparison: a discriminative linear
additive model versus GaussianNB's generative independence approximation and
Random Forest's nonlinear ensemble.

The controlled follow-up with Logistic Regression, regularized Random Forest,
and XGBoost is documented in the
[classifier-characteristics report](stage4_classifier_characteristics.md). Its
main purpose is to refine these hypotheses about base classifiers, not to claim
that the current logistic meta-selector has been validated.
