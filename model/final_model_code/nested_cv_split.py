from pathlib import Path

# Paths are resolved relative to the repository root so the code runs anywhere.
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data"

import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


INPUT_FILE = Path(f"{DATA_ROOT}/train_set_feature_selection/nc_4754_old_JP.csv")
OUTPUT_DIR = Path(f"{DATA_ROOT}/rf_final_model/nested_cv_split/nc_4754")

ID_COLUMN = "dtxsid"
TARGET_COLUMN = "log10(POD)"

N_OUTER_SPLITS = 10
N_INNER_SPLITS = 5
SHUFFLE = True
RANDOM_STATE = 42


def make_pod_strata(y: pd.Series, n_bins: int = 10) -> pd.Series:
    y = y.copy()
    n_unique = y.nunique()
    q = min(n_bins, n_unique)

    if q < 2:
        return pd.Series(np.zeros(len(y), dtype=int), index=y.index)

    strata = pd.qcut(y, q=q, labels=False, duplicates="drop")
    return strata.astype(int)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    keep_columns = ["casrn", "dtxsid", "name", "count", "log10(POD)"]
    df = pd.read_csv(INPUT_FILE, usecols=lambda c: c in keep_columns)

    required_columns = [ID_COLUMN, TARGET_COLUMN]
    missing_required = [c for c in required_columns if c not in df.columns]
    if missing_required:
        raise ValueError(f"Missing required columns: {missing_required}")

    y_all = df[TARGET_COLUMN]
    outer_strata = make_pod_strata(y_all, n_bins=N_OUTER_SPLITS)

    outer_splitter = StratifiedKFold(
        n_splits=N_OUTER_SPLITS,
        shuffle=SHUFFLE,
        random_state=RANDOM_STATE,
    )

    fold_assignment = df[
        [c for c in ["casrn", "dtxsid", "name", "count", "log10(POD)"] if c in df.columns]
    ].copy()
    fold_assignment["outer_fold"] = -1
    fold_assignment["outer_stratum"] = outer_strata

    nested_cv_indices = {}
    dummy_x = np.zeros((len(df), 1))

    for outer_fold_id, (outer_train_idx, outer_test_idx) in enumerate(
        outer_splitter.split(dummy_x, outer_strata),
        start=1,
    ):
        fold_assignment.loc[outer_test_idx, "outer_fold"] = outer_fold_id

        y_outer_train = y_all.iloc[outer_train_idx].reset_index(drop=True)
        inner_strata = make_pod_strata(y_outer_train, n_bins=N_INNER_SPLITS)

        inner_splitter = StratifiedKFold(
            n_splits=N_INNER_SPLITS,
            shuffle=SHUFFLE,
            random_state=RANDOM_STATE + outer_fold_id,
        )

        inner_folds = {}
        dummy_x_inner = np.zeros((len(outer_train_idx), 1))

        for inner_fold_id, (inner_train_local, inner_valid_local) in enumerate(
            inner_splitter.split(dummy_x_inner, inner_strata),
            start=1,
        ):
            inner_train_idx = outer_train_idx[inner_train_local]
            inner_valid_idx = outer_train_idx[inner_valid_local]

            inner_folds[f"inner_fold_{inner_fold_id}"] = {
                "train_idx": inner_train_idx.tolist(),
                "valid_idx": inner_valid_idx.tolist(),
            }

        nested_cv_indices[f"outer_fold_{outer_fold_id}"] = {
            "outer_train_idx": outer_train_idx.tolist(),
            "outer_test_idx": outer_test_idx.tolist(),
            "inner_folds": inner_folds,
        }

    fold_assignment_path = OUTPUT_DIR / "nested_cv_outer_fold_assignment.csv"
    nested_cv_indices_path = OUTPUT_DIR / "nested_cv_indices.json"
    nested_cv_config_path = OUTPUT_DIR / "nested_cv_config.json"

    fold_assignment.to_csv(fold_assignment_path, index=False)

    with open(nested_cv_indices_path, "w", encoding="utf-8") as f:
        json.dump(nested_cv_indices, f, indent=2, ensure_ascii=False)

    cv_config = {
        "dataset_name": INPUT_FILE.stem,
        "input_file": str(INPUT_FILE),
        "output_dir": str(OUTPUT_DIR),
        "id_column": ID_COLUMN,
        "target_column": TARGET_COLUMN,
        "outer_cv_method": "StratifiedKFold",
        "inner_cv_method": "StratifiedKFold",
        "stratification_target": TARGET_COLUMN,
        "stratification_transform": "log10(POD)",
        "n_outer_splits": N_OUTER_SPLITS,
        "n_inner_splits": N_INNER_SPLITS,
        "shuffle": SHUFFLE,
        "random_state": RANDOM_STATE,
        "n_samples": len(df),
        "output_files": {
            "outer_fold_assignment": str(fold_assignment_path),
            "nested_cv_indices": str(nested_cv_indices_path),
        },
    }

    with open(nested_cv_config_path, "w", encoding="utf-8") as f:
        json.dump(cv_config, f, indent=2, ensure_ascii=False)

    print(f"Saved nested CV split to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()