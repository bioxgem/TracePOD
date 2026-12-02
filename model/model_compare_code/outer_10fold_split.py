from pathlib import Path

# Paths are resolved relative to the repository root so the code runs anywhere.
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data"

import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


INPUT_FILE = Path(f"{DATA_ROOT}/train_set_feature_selection/nc_4754_old_JP.csv")
OUTPUT_DIR = Path(f"{DATA_ROOT}/train_ML_models/outer_cv_split/nc_4754_old_JP")

ID_COLUMN = "dtxsid"
TARGET_COLUMN = "log10(POD)"
EXCLUDE_COLUMNS = ["casrn", "dtxsid", "name", "count", "log10(POD)", "canonical_smiles"]

N_SPLITS = 10
SHUFFLE = True
RANDOM_STATE = 42


def make_pod_strata(y: pd.Series, n_bins: int = 10) -> pd.Series:
    """
    Build POD-based stratification labels from log10(POD).
    Falls back to fewer bins if duplicates are too many.
    """
    y = y.copy()

    n_unique = y.nunique()
    q = min(n_bins, n_unique)

    if q < 2:
        return pd.Series(np.zeros(len(y), dtype=int), index=y.index)

    strata = pd.qcut(y, q=q, labels=False, duplicates="drop")
    return strata.astype(int)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_FILE)

    required_columns = [ID_COLUMN, TARGET_COLUMN]
    missing_required = [c for c in required_columns if c not in df.columns]
    if missing_required:
        raise ValueError(f"Missing required columns: {missing_required}")

    feature_columns = [c for c in df.columns if c not in EXCLUDE_COLUMNS]
    if not feature_columns:
        raise ValueError("No feature columns found after excluding metadata/target columns.")

    y = df[TARGET_COLUMN]
    strata = make_pod_strata(y, n_bins=N_SPLITS)

    splitter = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=SHUFFLE,
        random_state=RANDOM_STATE
    )

    fold_assignment = df[
        [c for c in ["casrn", "dtxsid", "name", "count", "log10(POD)"] if c in df.columns]
    ].copy()
    fold_assignment["fold"] = -1
    fold_assignment["stratum"] = strata

    cv_indices = {}

    for fold_id, (train_idx, valid_idx) in enumerate(splitter.split(df[feature_columns], strata), start=1):
        fold_assignment.loc[valid_idx, "fold"] = fold_id
        cv_indices[f"fold_{fold_id}"] = {
            "train_idx": train_idx.tolist(),
            "valid_idx": valid_idx.tolist()
        }

    fold_assignment_path = OUTPUT_DIR / "cv_fold_assignment.csv"
    cv_indices_path = OUTPUT_DIR / "cv_indices.json"
    cv_config_path = OUTPUT_DIR / "cv_config.json"
    feature_columns_path = OUTPUT_DIR / "feature_columns.json"

    fold_assignment.to_csv(fold_assignment_path, index=False)

    with open(cv_indices_path, "w", encoding="utf-8") as f:
        json.dump(cv_indices, f, indent=2, ensure_ascii=False)

    with open(feature_columns_path, "w", encoding="utf-8") as f:
        json.dump(feature_columns, f, indent=2, ensure_ascii=False)

    cv_config = {
        "dataset_name": INPUT_FILE.stem,
        "input_file": str(INPUT_FILE),
        "output_dir": str(OUTPUT_DIR),
        "id_column": ID_COLUMN,
        "target_column": TARGET_COLUMN,
        "exclude_columns": EXCLUDE_COLUMNS,
        "n_features": len(feature_columns),
        "n_samples": len(df),
        "cv_method": "StratifiedKFold",
        "stratification_target": TARGET_COLUMN,
        "stratification_transform": "log10(POD)",
        "n_splits": N_SPLITS,
        "shuffle": SHUFFLE,
        "random_state": RANDOM_STATE,
        "output_files": {
            "cv_fold_assignment": str(fold_assignment_path),
            "cv_indices": str(cv_indices_path),
            "feature_columns": str(feature_columns_path)
        }
    }

    with open(cv_config_path, "w", encoding="utf-8") as f:
        json.dump(cv_config, f, indent=2, ensure_ascii=False)

    print(f"Saved outer 10-fold split to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
