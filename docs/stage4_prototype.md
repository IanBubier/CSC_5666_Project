# Stage 4 prototype

This prototype compares `RandomForestClassifier` and `GaussianNB` separately for
each saved `ClassificationTask`. It does not join NHANES and NHIS respondents.

For each task, it accesses only `task.partition("train")`, creates stratified
five-fold splits, and for each split fits preprocessing on the fold-training rows
only. Numeric fields are median-imputed; categorical fields are most-frequent
imputed and one-hot encoded. GaussianNB additionally standardizes numeric fields.
Random Forest uses 200 trees, balanced class weights and the configured seed.

Each fold-training matrix produces the following descriptors in bits: mean and
maximum feature-target mutual information, mean pairwise feature mutual
information, mean conditional feature MI given target, mean conditional
feature-target MI, target entropy, mean feature entropy and mean class-conditional
Jensen-Shannon divergence. Continuous values are equal-frequency discretized within
that fold-training matrix; missingness is an explicit category. Pairwise measures
use all unordered pairs; conditional feature-target MI is the mean over ordered
pairs `I(X_i; y | X_j)`.

The winner label is the classifier with higher fold-validation ROC-AUC. Exact ties
are not assigned a fabricated winner. When both classifiers win at least one fold,
a standardized, regularized logistic regression is fitted to the fold-level
meta-feature records. Its saved predictions are in-sample wiring evidence only:
fold rows within the same task are correlated and the two source groups cannot
support a generalization claim.

The saved 20% test partition is never used to compute descriptors or select a
classifier. The output records each pre-specified base classifier's test scores for
descriptive comparison only; it does not evaluate the selector.
