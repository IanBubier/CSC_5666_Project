"""Run after an editable install; prints aggregate information, never records."""

import argparse
from pathlib import Path
from survey_ml.classification import load_task, load_task_by_id, list_tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-dir", type=Path)
    parser.add_argument("--dataset-id", default="nhanes_2017_2018_diabetes_core6")
    args = parser.parse_args()
    configs = Path(__file__).resolve().parents[1] / "configs/classification"
    print("Available tasks:", [t["dataset_id"] for t in list_tasks(configs)])
    task = load_task(args.task_dir) if args.task_dir else load_task_by_id(args.dataset_id, config_dir=configs)
    X, y = task.X, task.y
    feature_types, metadata, splits = task.feature_types, task.metadata, task.splits
    X_train, y_train = task.partition("train")
    assert X_train.index.equals(y_train.index)
    assert not set(X_train.index) & set(task.partition("test")[0].index)
    print(task.dataset_id, X.shape, "classes:", y.nunique())
    print("Semantic types:", sorted(set(feature_types.values())))
    print("Source group:", metadata["source_group_id"])
    print("Partitions:", splits.value_counts().to_dict())


if __name__ == "__main__":
    main()
