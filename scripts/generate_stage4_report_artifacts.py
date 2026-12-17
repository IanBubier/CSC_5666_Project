#!/usr/bin/env python3
"""Generate compact, publication-ready Stage 4 tables and figures.

All inputs are existing ignored Stage 4 artifacts. Outputs are intentionally
written to a caller-specified ignored directory so the repository retains the
reproducible generator, not large generated files.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile

_mpl_config = Path(tempfile.gettempdir()) / "survey_ml_matplotlib"
_mpl_config.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_config))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MODEL_ORDER = ["gaussian_nb", "logistic_regression", "random_forest_shallow", "xgboost_shallow"]
MODEL_LABELS = {
    "gaussian_nb": "GaussianNB",
    "logistic_regression": "Logistic regression",
    "random_forest_shallow": "Shallow random forest",
    "xgboost_shallow": "Shallow XGBoost",
}
SHORT_FEATURES = {
    "mean_feature_target_mi_bits": "Mean feature-target MI",
    "max_feature_target_mi_bits": "Maximum feature-target MI",
    "mean_pairwise_feature_mi_bits": "Mean pairwise feature MI",
    "mean_conditional_feature_mi_given_target_bits": "Conditional feature MI | target",
    "mean_conditional_feature_target_mi_bits": "Conditional feature-target MI",
    "target_entropy_bits": "Target entropy",
    "mean_feature_entropy_bits": "Mean feature entropy",
    "mean_class_conditional_js_divergence_bits": "Class-conditional JS divergence",
}
COLORS = {"gaussian_nb": "#6b7280", "logistic_regression": "#2563eb",
          "random_forest_shallow": "#16a34a", "xgboost_shallow": "#d97706"}


def _write_table(frame: pd.DataFrame, path: Path, *, float_format: str = "%.4f") -> None:
    def escape(value) -> str:
        if isinstance(value, (float, np.floating)) and np.isfinite(value):
            value = float_format % value
        elif pd.isna(value):
            value = "--"
        else:
            value = str(value)
        return value.replace("\\", "\\textbackslash{}").replace("&", "\\&").replace("_", "\\_").replace("%", "\\%")

    columns = [escape(value) for value in frame.columns]
    rows = [" & ".join(escape(value) for value in row) + r" \\" for row in frame.itertuples(index=False, name=None)]
    latex = "\n".join([r"\begin{tabular}{" + "l" * len(columns) + r"}", r"\toprule",
                         " & ".join(columns) + r" \\", r"\midrule", *rows, r"\bottomrule", r"\end{tabular}", ""])
    path.write_text(latex, encoding="utf-8")
    frame.to_csv(path.with_suffix(".csv"), index=False)


def _save(figure, output: Path, name: str) -> None:
    figure.tight_layout()
    figure.savefig(output / f"{name}.pdf", bbox_inches="tight")
    figure.savefig(output / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(figure)


def _performance_table(locations: dict[str, Path], threshold_dir: Path) -> pd.DataFrame:
    locations = {classifier: directory / "test_performance.parquet"
                 for classifier, directory in locations.items()}
    rows = []
    for classifier, path in locations.items():
        table = pd.read_parquet(path)
        table = table.loc[table.classifier.eq(classifier)]
        row = table[["roc_auc", "average_precision", "balanced_accuracy"]].mean().to_dict()
        rows.append({"Model": MODEL_LABELS[classifier], "Classifier": classifier,
                     "ROC-AUC": row["roc_auc"], "Average precision": row["average_precision"],
                     "Balanced accuracy (default threshold)": row["balanced_accuracy"],
                     "Balanced accuracy (tuned threshold)": np.nan})
    threshold = pd.read_parquet(threshold_dir / "test_threshold_performance.parquet")
    tuned = threshold.balanced_accuracy.mean()
    for row in rows:
        if row["Classifier"] == "xgboost_shallow":
            row["Balanced accuracy (tuned threshold)"] = tuned
    return pd.DataFrame(rows)


def _performance_figure(performance: pd.DataFrame, output: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), sharey=True)
    labels = performance["Model"].tolist()
    y = np.arange(len(labels))
    panels = [("ROC-AUC", "ROC-AUC"), ("Average precision", "Average precision"),
              ("Balanced accuracy (tuned threshold)", "Balanced accuracy (XGBoost tuned)")]
    for axis, (column, title) in zip(axes, panels):
        values = performance[column].copy()
        if column == "Balanced accuracy (tuned threshold)":
            values = values.fillna(performance["Balanced accuracy (default threshold)"])
        axis.barh(y, values, color=[COLORS[name] for name in performance["Classifier"]])
        axis.set_title(title)
        axis.set_xlim(0.45 if title == "Balanced accuracy" else 0.0, 0.8)
        axis.set_yticks(y)
        axis.invert_yaxis()
        axis.grid(axis="x", alpha=0.2)
        for position, value in enumerate(values):
            axis.text(value + 0.006, position, f"{value:.3f}", va="center", fontsize=8)
    axes[0].set_yticklabels(labels)
    axes[0].tick_params(axis="y", labelleft=True)
    _save(figure, output, "figure_base_classifier_performance")


def _association_table(associations: pd.DataFrame) -> pd.DataFrame:
    selected = [
        ("random_forest_shallow", "mean_feature_entropy_bits"),
        ("random_forest_shallow", "mean_conditional_feature_mi_given_target_bits"),
        ("xgboost_shallow", "mean_conditional_feature_target_mi_bits"),
        ("xgboost_shallow", "mean_pairwise_feature_mi_bits"),
        ("gaussian_nb", "mean_conditional_feature_mi_given_target_bits"),
        ("gaussian_nb", "mean_pairwise_feature_mi_bits"),
    ]
    rows = []
    for classifier, feature in selected:
        row = associations.loc[(associations.candidate_classifier.eq(classifier)) &
                               (associations.meta_feature.eq(feature))].iloc[0]
        rows.append({"Candidate minus LR": MODEL_LABELS[classifier], "Meta-feature": SHORT_FEATURES[feature],
                     "Adjusted rank correlation": row.adjusted_rank_correlation,
                     "95% release-bootstrap interval":
                         f"[{row.group_bootstrap_adjusted_rank_correlation_2_5:+.3f}, "
                         f"{row.group_bootstrap_adjusted_rank_correlation_97_5:+.3f}]"})
    return pd.DataFrame(rows)


def _association_figure(associations: pd.DataFrame, output: Path) -> None:
    candidates = ["gaussian_nb", "random_forest_shallow", "xgboost_shallow"]
    figure, axes = plt.subplots(1, 3, figsize=(12.5, 5.3), sharey=True)
    feature_order = list(SHORT_FEATURES)
    for axis, classifier in zip(axes, candidates):
        subset = associations.loc[associations.candidate_classifier.eq(classifier)].set_index("meta_feature").loc[feature_order]
        y = np.arange(len(subset))
        low = subset.group_bootstrap_adjusted_rank_correlation_2_5.to_numpy()
        high = subset.group_bootstrap_adjusted_rank_correlation_97_5.to_numpy()
        estimate = subset.adjusted_rank_correlation.to_numpy()
        axis.errorbar(estimate, y, xerr=np.vstack([estimate - low, high - estimate]), fmt="o",
                      color=COLORS[classifier], capsize=3)
        axis.axvline(0, color="#555555", linewidth=0.8)
        axis.set_title(f"{MODEL_LABELS[classifier]} minus LR")
        axis.set_xlim(-0.7, 0.7)
        axis.grid(axis="x", alpha=0.2)
        axis.set_yticks(y)
        axis.set_xlabel("Adjusted rank correlation")
    axes[0].set_ylabel("Training-partition meta-feature")
    axes[0].set_yticklabels([SHORT_FEATURES[value] for value in feature_order], fontsize=8)
    axes[0].tick_params(axis="y", labelleft=True)
    _save(figure, output, "figure_meta_feature_associations")


def _threshold_figure(threshold_dir: Path, output: Path) -> None:
    table = pd.read_parquet(threshold_dir / "test_threshold_performance.parquet").copy()
    table["Target"] = table.dataset_id.str.extract(r"_(asthma|diabetes|hypertension)_")[0].str.title()
    summary = table.groupby("Target", sort=False)[["default_threshold_balanced_accuracy", "balanced_accuracy"]].mean()
    summary.loc["All tasks"] = table[["default_threshold_balanced_accuracy", "balanced_accuracy"]].mean()
    figure, axis = plt.subplots(figsize=(6.7, 3.6))
    x = np.arange(len(summary))
    width = 0.36
    axis.bar(x - width / 2, summary.default_threshold_balanced_accuracy, width, label="Default 0.5 threshold", color="#9ca3af")
    axis.bar(x + width / 2, summary.balanced_accuracy, width, label="Fold-safe tuned threshold", color=COLORS["xgboost_shallow"])
    axis.set_xticks(x, summary.index)
    axis.set_ylabel("Saved-test balanced accuracy")
    axis.set_ylim(0.4, 0.78)
    axis.grid(axis="y", alpha=0.2)
    axis.legend(frameon=False, loc="upper left")
    for positions, values in ((x - width / 2, summary.default_threshold_balanced_accuracy),
                              (x + width / 2, summary.balanced_accuracy)):
        for position, value in zip(positions, values):
            axis.text(position, value + 0.008, f"{value:.3f}", ha="center", fontsize=8)
    _save(figure, output, "figure_xgboost_threshold_effect")


def _threshold_prevalence_figure(threshold_dir: Path, calibration_dir: Path, output: Path) -> None:
    """Show a descriptive, post-hoc threshold/prevalence relationship."""
    thresholds = pd.read_parquet(threshold_dir / "test_threshold_performance.parquet")
    calibration = pd.read_parquet(calibration_dir / "test_calibration.parquet")
    prevalence = calibration.loc[calibration.classifier.eq("logistic_regression"),
                                 ["dataset_id", "positive_prevalence"]]
    table = thresholds.merge(prevalence, on="dataset_id", validate="one_to_one")
    table["Target"] = table.dataset_id.str.extract(r"_(asthma|diabetes|hypertension)_")[0].str.title()
    colors = {"Asthma": "#2563eb", "Diabetes": "#d97706", "Hypertension": "#16a34a"}
    figure, axis = plt.subplots(figsize=(5.6, 3.8))
    for target, subset in table.groupby("Target", sort=False):
        axis.scatter(subset.positive_prevalence, subset.threshold, color=colors[target],
                     label=target, alpha=0.8, s=26)
    slope, intercept = np.polyfit(table.positive_prevalence, table.threshold, 1)
    x = np.linspace(table.positive_prevalence.min(), table.positive_prevalence.max(), 100)
    axis.plot(x, slope * x + intercept, color="#444444", linewidth=1, linestyle="--")
    rho = table.threshold.corr(table.positive_prevalence, method="spearman")
    axis.text(0.03, 0.96, f"Spearman $\\rho$ = {rho:.3f}", transform=axis.transAxes, va="top")
    axis.set_xlabel("Saved-test positive-class prevalence")
    axis.set_ylabel("Training-selected XGBoost threshold")
    axis.grid(alpha=0.2)
    axis.legend(title="Target", frameon=False, fontsize=8)
    _save(figure, output, "figure_xgboost_threshold_prevalence")


def _rf_ablation_table(locations: dict[str, Path]) -> pd.DataFrame:
    locations = [
        ("Default forest", locations["base"] / "test_performance.parquet", "random_forest"),
        ("Depth-limited only", locations["depth6"] / "test_performance.parquet", "random_forest_depth6"),
        ("Larger leaves only", locations["leaf5"] / "test_performance.parquet", "random_forest_leaf5"),
        ("Depth-limited + larger leaves", locations["shallow_rf"] / "test_performance.parquet", "random_forest_shallow"),
    ]
    rows = []
    for configuration, path, classifier in locations:
        table = pd.read_parquet(path).loc[lambda frame: frame.classifier.eq(classifier)]
        values = table[["roc_auc", "average_precision", "balanced_accuracy"]].mean()
        rows.append({"RF configuration": configuration, "ROC-AUC": values.roc_auc,
                     "Average precision": values.average_precision, "Balanced accuracy": values.balanced_accuracy})
    return pd.DataFrame(rows)


def _rf_ablation_figure(ablation: pd.DataFrame, output: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), sharey=True)
    labels, y = ablation["RF configuration"].tolist(), np.arange(len(ablation))
    for axis, column, title in zip(axes, ("ROC-AUC", "Average precision", "Balanced accuracy"),
                                   ("ROC-AUC", "Average precision", "Balanced accuracy")):
        values = ablation[column]
        axis.barh(y, values, color=["#9ca3af", "#2563eb", "#d97706", "#16a34a"])
        axis.set_title(title)
        axis.set_yticks(y)
        axis.invert_yaxis()
        axis.grid(axis="x", alpha=0.2)
        for position, value in enumerate(values):
            axis.text(value + 0.006, position, f"{value:.3f}", va="center", fontsize=8)
    axes[0].set_yticklabels(labels)
    axes[0].tick_params(axis="y", labelleft=True)
    _save(figure, output, "figure_random_forest_ablation")


def _rf_signal_figure(ablation_association_dir: Path, selector_dir: Path, output: Path) -> None:
    """Visualize the two strongest RF depth-control meta-feature associations."""
    differences = pd.read_parquet(ablation_association_dir / "task_performance_differences.parquet")
    differences = differences.loc[differences.candidate_classifier.eq("random_forest_depth6"),
                                  ["dataset_id", "candidate_minus_reference"]]
    descriptors = pd.read_parquet(selector_dir / "task_metafeatures.parquet")
    table = differences.merge(descriptors, on="dataset_id", validate="one_to_one")
    table["Target"] = table.dataset_id.str.extract(r"_(asthma|diabetes|hypertension)_")[0].str.title()
    columns = [("mean_conditional_feature_target_mi_bits", "Conditional feature-target MI (bits)"),
               ("max_feature_target_mi_bits", "Maximum feature-target MI (bits)")]
    colors = {"Asthma": "#2563eb", "Diabetes": "#d97706", "Hypertension": "#16a34a"}
    figure, axes = plt.subplots(1, 2, figsize=(9.4, 3.7), sharey=True)
    for axis, (column, label) in zip(axes, columns):
        for target, subset in table.groupby("Target", sort=False):
            axis.scatter(subset[column], subset.candidate_minus_reference, color=colors[target],
                         label=target, alpha=0.75, s=24)
        slope, intercept = np.polyfit(table[column], table.candidate_minus_reference, 1)
        x = np.linspace(table[column].min(), table[column].max(), 100)
        axis.plot(x, slope * x + intercept, color="#444444", linewidth=1, linestyle="--")
        axis.set_xlabel(label)
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Depth-limited RF minus default RF\ninner-CV ROC-AUC")
    axes[1].legend(title="Target", frameon=False, fontsize=8)
    _save(figure, output, "figure_rf_regularization_signal")


def _calibration_figure(calibration_dir: Path, output: Path) -> None:
    """Compare probability-quality summaries without retaining respondent scores."""
    table = pd.read_parquet(calibration_dir / "test_calibration.parquet")
    summary = table.groupby("classifier")[["brier_score", "log_loss", "extreme_probability_rate"]].mean()
    names = ["gaussian_nb", "logistic_regression"]
    labels = ["GaussianNB", "Logistic regression"]
    figure, axes = plt.subplots(1, 3, figsize=(10.0, 3.5))
    panels = [("brier_score", "Mean Brier score"), ("log_loss", "Mean log loss"),
              ("extreme_probability_rate", "Extreme-probability rate")]
    for axis, (column, title) in zip(axes, panels):
        values = summary.loc[names, column]
        axis.bar(labels, values, color=[COLORS[name] for name in names])
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.2)
        axis.tick_params(axis="x", labelrotation=15, labelsize=8)
        for position, value in enumerate(values):
            axis.text(position, value + max(values.max() * 0.03, 0.002), f"{value:.3f}", ha="center", fontsize=8)
    _save(figure, output, "figure_nb_probability_quality")


def _rf_ablation_association_table(association_dir: Path) -> pd.DataFrame:
    source = association_dir / "descriptor_associations.parquet"
    associations = pd.read_parquet(source)
    selected = [
        ("random_forest_depth6", "mean_conditional_feature_target_mi_bits"),
        ("random_forest_depth6", "max_feature_target_mi_bits"),
        ("random_forest_leaf5", "mean_conditional_feature_target_mi_bits"),
        ("random_forest_leaf5", "max_feature_target_mi_bits"),
    ]
    labels = {"random_forest_depth6": "Depth-limited only", "random_forest_leaf5": "Larger leaves only"}
    rows = []
    for classifier, feature in selected:
        row = associations.loc[(associations.candidate_classifier.eq(classifier)) &
                               (associations.meta_feature.eq(feature))].iloc[0]
        rows.append({"RF variant minus default": labels[classifier], "Meta-feature": SHORT_FEATURES[feature],
                     "Adjusted rank correlation": row.adjusted_rank_correlation,
                     "95% release-bootstrap interval":
                         f"[{row.group_bootstrap_adjusted_rank_correlation_2_5:+.3f}, "
                         f"{row.group_bootstrap_adjusted_rank_correlation_97_5:+.3f}]"})
    return pd.DataFrame(rows)


def _selector_table(selector_dir: Path, performance: pd.DataFrame) -> pd.DataFrame:
    selector = json.loads((selector_dir / "metadata.json").read_text())
    rows = [{"Strategy": "Four-model logistic selector", "Saved-test ROC-AUC": selector["summary"]["selected_test_metric_mean"]}]
    for _, row in performance.iterrows():
        rows.append({"Strategy": f"Always {row['Model']}", "Saved-test ROC-AUC": row["ROC-AUC"]})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reproductions-dir", type=Path, default=Path("data/reproductions"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-dir", type=Path, default=Path("stage4_all_tasks_20261203"))
    parser.add_argument("--logistic-dir", type=Path, default=Path("stage4_logistic_regression_20261204"))
    parser.add_argument("--shallow-rf-dir", type=Path, default=Path("stage4_rf_shallow_20261204"))
    parser.add_argument("--xgboost-dir", type=Path, default=Path("stage4_xgboost_shallow_20261204"))
    parser.add_argument("--depth6-dir", type=Path, default=Path("stage4_rf_depth6_20261205"))
    parser.add_argument("--leaf5-dir", type=Path, default=Path("stage4_rf_leaf5_20261205"))
    parser.add_argument("--threshold-dir", type=Path, default=Path("stage4_xgboost_threshold_20261205"))
    parser.add_argument("--association-dir", type=Path, default=Path("stage4_meta_associations_roc_auc_20261205"))
    parser.add_argument("--rf-ablation-association-dir", type=Path,
                        default=Path("stage4_rf_ablation_meta_associations_roc_auc_20261205"))
    parser.add_argument("--selector-dir", type=Path, default=Path("stage4_grouped_all_four_roc_auc_20261204"))
    parser.add_argument("--calibration-dir", type=Path, default=Path("stage4_nb_lr_calibration_extremes_20261217"))
    args = parser.parse_args()
    root, output = args.reproductions_dir.resolve(), args.output_dir.resolve()
    if output.exists():
        raise SystemExit(f"Output directory already exists: {output}")
    output.mkdir(parents=True)
    def artifact_path(value: Path) -> Path:
        return value.resolve() if value.is_absolute() else root / value

    locations = {
        "base": artifact_path(args.base_dir),
        "logistic_regression": artifact_path(args.logistic_dir),
        "shallow_rf": artifact_path(args.shallow_rf_dir),
        "xgboost": artifact_path(args.xgboost_dir),
        "depth6": artifact_path(args.depth6_dir),
        "leaf5": artifact_path(args.leaf5_dir),
    }
    threshold_dir = artifact_path(args.threshold_dir)
    association_dir = artifact_path(args.association_dir)
    selector_dir = artifact_path(args.selector_dir)
    calibration_dir = artifact_path(args.calibration_dir)
    ablation_association_dir = artifact_path(args.rf_ablation_association_dir)
    performance = _performance_table({
        "gaussian_nb": locations["base"],
        "logistic_regression": locations["logistic_regression"],
        "random_forest_shallow": locations["shallow_rf"],
        "xgboost_shallow": locations["xgboost"],
    }, threshold_dir)
    associations = pd.read_parquet(association_dir / "descriptor_associations.parquet")
    selector = _selector_table(selector_dir, performance)
    ablation = _rf_ablation_table(locations)
    ablation_associations = _rf_ablation_association_table(ablation_association_dir)
    _write_table(performance.drop(columns="Classifier"), output / "table_base_classifier_performance.tex")
    _write_table(_association_table(associations), output / "table_meta_feature_associations.tex")
    _write_table(selector, output / "table_selector_baselines.tex")
    _write_table(ablation, output / "table_random_forest_ablation.tex")
    _write_table(ablation_associations, output / "table_random_forest_ablation_meta_associations.tex")
    performance.to_csv(output / "base_classifier_performance_full.csv", index=False)
    associations.to_csv(output / "meta_feature_associations_full.csv", index=False)
    _performance_figure(performance, output)
    _association_figure(associations, output)
    _threshold_figure(threshold_dir, output)
    _threshold_prevalence_figure(threshold_dir, calibration_dir, output)
    _rf_ablation_figure(ablation, output)
    _rf_signal_figure(ablation_association_dir, selector_dir, output)
    _calibration_figure(calibration_dir, output)
    (output / "README.md").write_text(
        "# Stage 4 report artifacts\n\n"
        "Generated with `scripts/generate_stage4_report_artifacts.py` from the ignored Stage 4 result artifacts. "
        "Tables are available as CSV and LaTeX; figures are available as PDF and PNG. "
        "The set includes base performance, meta-feature associations, selector baselines, "
        "the Random Forest ablation, RF signal plots, probability-quality diagnostics, "
        "and XGBoost threshold checks.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
