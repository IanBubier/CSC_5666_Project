"""Common predictor representation for reviewed adult survey releases."""

import pandas as pd

from survey_ml.classification.model import ClassificationTask, TaskError


_NAMES = (
    "age_band", "recorded_sex", "smoked_100_cigarettes",
    "coronary_heart_disease_history", "heart_attack_history", "stroke_history",
)
_COLUMNS = {
    "nhanes": ("RIDAGEYR", "RIAGENDR", "SMQ020", "MCQ160C", "MCQ160E", "MCQ160F"),
    "nhis": ("AGEP_A", "SEX_A", "SMKEV_A", "CHDEV_A", "MIEV_A", "STREV_A"),
}
_AGE_MAX = {
    **{("nhanes", f"{year}-{year + 1}"): 85 for year in range(1999, 2007, 2)},
    **{("nhanes", f"{year}-{year + 1}"): 80 for year in range(2007, 2019, 2)},
    ("nhanes", "2021-2023"): 80,
    **{("nhis", str(year)): 85 for year in range(2019, 2026)},
}


def core6_partition(task: ClassificationTask, name: str = "train"):
    """Return aligned (X, y, feature_types) using fixed, codebook-defined categories."""
    source = task.metadata["definition"]["source"]
    release = (source["name"], source["release"])
    if release not in _AGE_MAX or not task.dataset_id.endswith("_core6"):
        raise TaskError("The comparison requires a core6 task from a reviewed release")
    X, y = task.partition(name)
    columns = _COLUMNS[source["name"]]
    if set(X) != set(columns):
        raise TaskError(f"Expected these six source predictors: {columns}")
    age = X[columns[0]]
    if not pd.api.types.is_integer_dtype(age) or not age.dropna().between(20, _AGE_MAX[release]).all():
        raise TaskError(f"Unexpected adult age representation in {columns[0]}")
    common = pd.DataFrame(index=X.index)
    common["age_band"] = pd.cut(age, bins=[20, 40, 60, 80, 86], right=False,
                                labels=["20–39", "40–59", "60–79", "80+"])
    for column, concept in zip(columns[1:], _NAMES[1:]):
        labels = {"1": "Male", "2": "Female"} if concept == "recorded_sex" else {"1": "Yes", "2": "No"}
        documented = task.metadata["feature_dictionary"][column]["value_labels"]
        values = X[column].astype("string")
        if any(documented.get(k) != v for k, v in labels.items()) or not values.dropna().isin(labels).all():
            raise TaskError(f"Unreviewed response coding in {column}")
        common[concept] = pd.Categorical(values.map(labels), categories=list(labels.values()))
    return common, y, {key: "ordinal" if key == "age_band" else "binary" for key in common}
