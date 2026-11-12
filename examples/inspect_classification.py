"""Run after an editable install; prints aggregate information, never records."""

import argparse
from pathlib import Path
from survey_ml.classification import load_task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data/classification/nhanes_2017_2018_diabetes")
    args = parser.parse_args()
    task = load_task(args.task_dir)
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
