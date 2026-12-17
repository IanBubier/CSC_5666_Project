# Stage 4 candidate configurations

The next benchmark expansion compares a small set of prespecified model
configurations. Each configuration is a candidate lower-level model for the
meta-selector; it is not an unrestricted search for the best score.

| Candidate family/configuration | Hypothesis tested |
|---|---|
| GaussianNB: default smoothing | A simple generative conditional-independence baseline is sufficient when class-conditional marginal structure dominates. |
| GaussianNB: stronger smoothing | More regularization helps when class-conditional variance estimates are unstable or noisy. |
| Logistic Regression: weaker L2 regularization (`C=10`) | Linear/additive signal is present and retaining more independent effects helps. |
| Logistic Regression: stronger L2 regularization (`C=0.1`) | Linear/additive signal is present, but shrinking noisy coefficients helps. |
| Logistic Regression: much stronger L2 regularization (`C=0.01`) | A marked reduction in coefficient magnitude improves generalization. |
| Logistic Regression: pairwise encoded-feature interactions | Explicit pairwise effects explain some advantage otherwise obtained by tree-based models. |
| Random Forest: depth-limited trees | Limiting interaction order helps without changing leaf-size regularization. |
| Random Forest: larger-leaf trees | Requiring more observations per leaf reduces variance without limiting depth. |
| Random Forest: shallow/regularized trees | Combining limited depth and larger leaves helps without fitting highly variable trees. |
| Random Forest: default/deeper trees | More complex interaction structure helps. |
| XGBoost: shallow boosted trees | Sequentially boosted, low-order nonlinear effects improve on additive or bagged-tree alternatives. |

The initial concrete settings are GaussianNB `var_smoothing=1e-7`; Logistic
Regression `C=10`, `C=0.1`, and `C=0.01` around its default `C=1`; Random Forest `max_depth=6` only, `min_samples_leaf=5`
only, and their combination; and
XGBoost `n_estimators=200`, `max_depth=3`, `learning_rate=0.05`, `subsample=0.8`,
and `colsample_bytree=0.8`. Existing default configurations remain separate
candidates and are never overwritten.

All configurations must be compared inside each task's training partition. The
meta-selector uses only task-training descriptors and inner-CV configuration
winners. Whole `source_group_id` survey releases remain held out for its outer
evaluation. ROC-AUC, average precision and balanced accuracy are separate outcomes;
no metric is selected after observing which one yields more diverse winners.
