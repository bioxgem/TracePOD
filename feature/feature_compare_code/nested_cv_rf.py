from pathlib import Path

# Paths are resolved relative to the repository root so the code runs anywhere.
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data"

import argparse
import json
import time
from datetime import datetime

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, median_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, StratifiedKFold
from skopt import BayesSearchCV
from skopt.space import Categorical


# =========================================================
# CLI args
# =========================================================
def parse_args():
    parser = argparse.ArgumentParser(description="Run nested CV RF for one feature matrix.")
    parser.add_argument("--feature-set-name", required=True, help="Output feature set name")
    parser.add_argument("--input-file", required=True, help="CSV file for one feature matrix")
    parser.add_argument(
        "--outer-cv-file",
        default=f"{DATA_ROOT}/feature_compare/outer_cv_split/nc_1844/cv_indices.json",
        help="Outer CV JSON file",
    )
    parser.add_argument(
        "--output-base-dir",
        default=f"{DATA_ROOT}/feature_compare",
        help="Base directory for outputs",
    )
    return parser.parse_args()


ARGS = parse_args()

FEATURE_SET_NAME = ARGS.feature_set_name
INPUT_FILE = Path(ARGS.input_file)
OUTER_CV_FILE = Path(ARGS.outer_cv_file)
OUTPUT_BASE_DIR = Path(ARGS.output_base_dir)


# =========================================================
# Fixed config
# =========================================================
TARGET_COLUMN = "log10(POD)"
EXCLUDE_COLUMNS = ["casrn", "dtxsid", "name", "count", "canonical_smiles", TARGET_COLUMN]
META_COLUMNS = ["casrn", "dtxsid", "name", "count", TARGET_COLUMN]
COMPOUND_KEY_COLUMNS = ["dtxsid", "casrn"]

ZERO_RATIO_THRESHOLD = 0.995
TOP_K_VALUES = [None, 350, 450, 600]
TOP_K_TRIGGER = 200

N_INNER_SPLITS = 5
INNER_RANDOM_STATE = 42
MODEL_RANDOM_STATE = 42
N_JOBS_RF = 8
SCORING = "neg_mean_absolute_error"
N_ITER_PER_SEARCH_PARAMETER = 10

BINARY_IMPUTE_STRATEGY = "most_frequent"
CONTINUOUS_IMPUTE_STRATEGY = "median"

RF_N_ESTIMATORS = [400, 600, 800, 1000, 1200, 1400]
RF_MAX_DEPTH = [None, 24, 32, 40]
RF_MAX_FEATURES = [0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20]
RF_MIN_IMPURITY_DECREASE = [0.0, 1e-6, 1e-5, 5e-5, 1e-4]
RF_MIN_SAMPLES_LEAF = [1, 2, 4]
RF_MAX_SAMPLES = [0.8, 0.9, 1.0]


def log(message: str) -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now}] {message}", flush=True)


def compute_zero_ratio(series: pd.Series) -> float:
    s = pd.to_numeric(series, errors="coerce")
    return float((s == 0).mean())


def compute_metrics(y_true, y_pred) -> dict:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MdAE": float(median_absolute_error(y_true, y_pred)),
        "RMSE": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "R2": float(r2_score(y_true, y_pred)),
    }


def normalize_top_k(value):
    return None if value is None else int(value)


def to_python_scalar(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def sort_outer_cv_items(outer_cv: dict) -> list[tuple[str, dict]]:
    def fold_key(item):
        fold_name = item[0]
        try:
            return int(fold_name.split("_")[1])
        except Exception:
            return fold_name

    return sorted(outer_cv.items(), key=fold_key)


def validate_outer_cv_indices(outer_cv: dict, n_rows: int) -> None:
    valid_coverage = np.zeros(n_rows, dtype=int)

    for fold_name, fold_indices in outer_cv.items():
        if "train_idx" not in fold_indices or "valid_idx" not in fold_indices:
            raise ValueError(f"{fold_name}: missing 'train_idx' or 'valid_idx'")

        train_idx = np.asarray(fold_indices["train_idx"], dtype=int)
        valid_idx = np.asarray(fold_indices["valid_idx"], dtype=int)

        if len(train_idx) == 0 or len(valid_idx) == 0:
            raise ValueError(f"{fold_name}: empty train_idx or valid_idx")

        if train_idx.min() < 0 or valid_idx.min() < 0:
            raise ValueError(f"{fold_name}: negative indices found")

        if train_idx.max() >= n_rows or valid_idx.max() >= n_rows:
            raise ValueError(f"{fold_name}: CV indices exceed dataset row count {n_rows}")

        overlap = np.intersect1d(train_idx, valid_idx)
        if len(overlap) > 0:
            raise ValueError(f"{fold_name}: train/valid overlap found ({len(overlap)} rows)")

        if len(np.unique(valid_idx)) != len(valid_idx):
            raise ValueError(f"{fold_name}: duplicate row indices found inside valid_idx")

        valid_coverage[valid_idx] += 1

    if not np.all(valid_coverage == 1):
        raise ValueError("Outer CV valid_idx coverage is invalid.")


def validate_compound_keys(df: pd.DataFrame, key_columns: list[str]) -> None:
    missing_cols = [c for c in key_columns if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing compound key columns: {missing_cols}")

    if df[key_columns].isna().any().any():
        raise ValueError(f"NaN found in compound key columns: {key_columns}")

    compound_index = pd.MultiIndex.from_frame(df[key_columns], names=key_columns)
    if compound_index.has_duplicates:
        dup_rows = df.loc[compound_index.duplicated(), key_columns]
        raise ValueError(
            "Duplicate compound keys found. "
            f"Example duplicates:\n{dup_rows.head().to_string(index=False)}"
        )


def make_target_strata(y: pd.Series, max_bins: int, n_splits: int):
    values = pd.Series(y).reset_index(drop=True)

    if values.isna().any():
        raise ValueError("Target contains NaN values.")

    max_q = min(max_bins, values.nunique())
    for q in range(max_q, 1, -1):
        try:
            strata = pd.qcut(values, q=q, labels=False, duplicates="drop")
        except ValueError:
            continue

        strata = pd.Series(strata)
        counts = strata.value_counts(dropna=False)

        if len(counts) >= 2 and counts.min() >= n_splits:
            return strata.astype(int)

    return None


def build_inner_cv(y_train: pd.Series):
    strata = make_target_strata(
        y=y_train,
        max_bins=N_INNER_SPLITS,
        n_splits=N_INNER_SPLITS,
    )

    if strata is not None:
        splitter = StratifiedKFold(
            n_splits=N_INNER_SPLITS,
            shuffle=True,
            random_state=INNER_RANDOM_STATE,
        )
        splits = list(splitter.split(np.zeros(len(y_train)), strata))
        return splits, "StratifiedKFold(qcut strata)"

    splitter = KFold(
        n_splits=N_INNER_SPLITS,
        shuffle=True,
        random_state=INNER_RANDOM_STATE,
    )
    splits = list(splitter.split(np.zeros(len(y_train))))
    return splits, "KFold(fallback)"


def estimate_outer_train_usable_feature_count(
    X_train: pd.DataFrame,
    feature_columns: list[str],
    zero_ratio_threshold: float,
) -> int:
    X_num = X_train[feature_columns].apply(pd.to_numeric, errors="coerce")

    zero_filtered = [
        col for col in feature_columns
        if compute_zero_ratio(X_num[col]) < zero_ratio_threshold
    ]

    non_empty = [
        col for col in zero_filtered
        if X_num[col].notna().any()
    ]

    return len(non_empty)


def build_search_space_for_outer_fold(
    X_train: pd.DataFrame,
    feature_columns: list[str],
) -> tuple[dict, list, int]:
    search_space = {
        "n_estimators": Categorical(RF_N_ESTIMATORS),
        "max_depth": Categorical(RF_MAX_DEPTH),
        "max_features": Categorical(RF_MAX_FEATURES),
        "min_impurity_decrease": Categorical(RF_MIN_IMPURITY_DECREASE),
        "min_samples_leaf": Categorical(RF_MIN_SAMPLES_LEAF),
        "max_samples": Categorical(RF_MAX_SAMPLES),
    }

    usable_feature_count = estimate_outer_train_usable_feature_count(
        X_train=X_train,
        feature_columns=feature_columns,
        zero_ratio_threshold=ZERO_RATIO_THRESHOLD,
    )

    top_k_candidates = []
    if usable_feature_count > TOP_K_TRIGGER:
        top_k_candidates = [k for k in TOP_K_VALUES if k is None or k <= usable_feature_count]
        if top_k_candidates:
            search_space["top_k"] = Categorical(top_k_candidates)

    return search_space, top_k_candidates, usable_feature_count


class TypedZeroFilteredTopKRFRegressor(BaseEstimator, RegressorMixin):
    def __init__(
        self,
        zero_ratio_threshold=0.995,
        top_k=None,
        n_estimators=500,
        max_depth=None,
        max_features=0.1,
        min_impurity_decrease=0.0,
        min_samples_leaf=1,
        max_samples=1.0,
        binary_impute_strategy="most_frequent",
        continuous_impute_strategy="median",
        random_state=42,
        n_jobs=8,
        bootstrap=True,
    ):
        self.zero_ratio_threshold = zero_ratio_threshold
        self.top_k = top_k
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features
        self.min_impurity_decrease = min_impurity_decrease
        self.min_samples_leaf = min_samples_leaf
        self.max_samples = max_samples
        self.binary_impute_strategy = binary_impute_strategy
        self.continuous_impute_strategy = continuous_impute_strategy
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.bootstrap = bootstrap

    def _to_dataframe(self, X):
        if isinstance(X, pd.DataFrame):
            return X.copy()
        X_array = np.asarray(X)
        if hasattr(self, "original_feature_names_") and len(self.original_feature_names_) == X_array.shape[1]:
            columns = self.original_feature_names_
        else:
            columns = [f"feature_{i}" for i in range(X_array.shape[1])]
        return pd.DataFrame(X_array, columns=columns)

    def _build_rf(self):
        return RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            max_features=self.max_features,
            min_impurity_decrease=self.min_impurity_decrease,
            min_samples_leaf=self.min_samples_leaf,
            max_samples=self.max_samples,
            bootstrap=self.bootstrap,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )

    @staticmethod
    def _is_binary_feature(series: pd.Series) -> bool:
        s = pd.to_numeric(series, errors="coerce").dropna()
        if s.empty:
            return False
        unique_values = set(np.unique(s))
        return unique_values.issubset({0, 1})

    def _coerce_numeric(self, X_df: pd.DataFrame) -> pd.DataFrame:
        return X_df.apply(pd.to_numeric, errors="coerce")

    def _fit_preprocessor(self, X_df: pd.DataFrame):
        X_num = self._coerce_numeric(X_df)

        self.original_feature_names_ = list(X_num.columns)
        self.n_features_before_filter_ = int(X_num.shape[1])

        self.zero_filtered_feature_names_ = [
            col for col in self.original_feature_names_
            if compute_zero_ratio(X_num[col]) < self.zero_ratio_threshold
        ]
        self.zero_filtered_out_feature_names_ = [
            col for col in self.original_feature_names_
            if col not in self.zero_filtered_feature_names_
        ]

        if not self.zero_filtered_feature_names_:
            raise ValueError("No features left after zero-ratio filtering.")

        X_zero_filtered = X_num[self.zero_filtered_feature_names_].copy()

        self.non_empty_feature_names_ = [
            col for col in self.zero_filtered_feature_names_
            if X_zero_filtered[col].notna().any()
        ]
        self.all_nan_dropped_feature_names_ = [
            col for col in self.zero_filtered_feature_names_
            if col not in self.non_empty_feature_names_
        ]

        if not self.non_empty_feature_names_:
            raise ValueError("No features left after dropping all-NaN columns.")

        X_non_empty = X_zero_filtered[self.non_empty_feature_names_].copy()

        self.binary_feature_names_ = [
            col for col in self.non_empty_feature_names_
            if self._is_binary_feature(X_non_empty[col])
        ]
        self.continuous_feature_names_ = [
            col for col in self.non_empty_feature_names_
            if col not in self.binary_feature_names_
        ]

        blocks = []
        processed_feature_names = []
        processed_feature_types = []

        if self.binary_feature_names_:
            self.binary_imputer_ = SimpleImputer(strategy=self.binary_impute_strategy)
            X_binary = self.binary_imputer_.fit_transform(X_non_empty[self.binary_feature_names_])
            blocks.append(X_binary)
            processed_feature_names.extend(self.binary_feature_names_)
            processed_feature_types.extend(["binary"] * len(self.binary_feature_names_))
        else:
            self.binary_imputer_ = None

        if self.continuous_feature_names_:
            self.continuous_imputer_ = SimpleImputer(strategy=self.continuous_impute_strategy)
            X_continuous = self.continuous_imputer_.fit_transform(X_non_empty[self.continuous_feature_names_])
            blocks.append(X_continuous)
            processed_feature_names.extend(self.continuous_feature_names_)
            processed_feature_types.extend(["continuous"] * len(self.continuous_feature_names_))
        else:
            self.continuous_imputer_ = None

        if not blocks:
            raise ValueError("No usable features left after preprocessing.")

        X_processed = blocks[0] if len(blocks) == 1 else np.hstack(blocks)

        self.processed_feature_names_before_topk_ = processed_feature_names
        self.processed_feature_types_before_topk_ = processed_feature_types

        self.n_features_after_zero_filter_ = int(len(self.zero_filtered_feature_names_))
        self.n_features_after_all_nan_drop_ = int(len(self.non_empty_feature_names_))
        self.n_binary_features_after_filter_ = int(len(self.binary_feature_names_))
        self.n_continuous_features_after_filter_ = int(len(self.continuous_feature_names_))

        return X_processed

    def _transform_preprocessor(self, X_df: pd.DataFrame):
        X_num = self._coerce_numeric(X_df)

        missing_columns = [c for c in self.original_feature_names_ if c not in X_num.columns]
        if missing_columns:
            raise ValueError(f"Missing columns at predict time: {missing_columns}")

        X_non_empty = X_num[self.non_empty_feature_names_].copy()
        blocks = []

        if self.binary_feature_names_:
            X_binary = self.binary_imputer_.transform(X_non_empty[self.binary_feature_names_])
            blocks.append(X_binary)

        if self.continuous_feature_names_:
            X_continuous = self.continuous_imputer_.transform(X_non_empty[self.continuous_feature_names_])
            blocks.append(X_continuous)

        if not blocks:
            raise ValueError("No usable features available at predict time.")

        return blocks[0] if len(blocks) == 1 else np.hstack(blocks)

    def fit(self, X, y):
        X_df = self._to_dataframe(X)
        y = np.asarray(y)

        X_processed = self._fit_preprocessor(X_df)

        if self.top_k is not None and X_processed.shape[1] > int(self.top_k):
            self.selector_model_ = self._build_rf()
            self.selector_model_.fit(X_processed, y)
            selector_importances = self.selector_model_.feature_importances_
            ranking = np.argsort(selector_importances)[::-1]
            k = min(int(self.top_k), X_processed.shape[1])

            self.selected_idx_ = np.sort(ranking[:k])
            self.selector_feature_importances_ = selector_importances
            self.top_k_applied_ = True
        else:
            self.selected_idx_ = np.arange(X_processed.shape[1])
            self.selector_feature_importances_ = None
            self.top_k_applied_ = False

        self.selected_feature_names_ = [
            self.processed_feature_names_before_topk_[i] for i in self.selected_idx_
        ]
        self.selected_feature_types_ = [
            self.processed_feature_types_before_topk_[i] for i in self.selected_idx_
        ]

        X_selected = X_processed[:, self.selected_idx_]

        self.model_ = self._build_rf()
        self.model_.fit(X_selected, y)

        self.feature_importances_ = self.model_.feature_importances_
        self.n_features_after_selection_ = int(X_selected.shape[1])

        return self

    def predict(self, X):
        X_df = self._to_dataframe(X)
        X_processed = self._transform_preprocessor(X_df)
        X_selected = X_processed[:, self.selected_idx_]
        return self.model_.predict(X_selected)


def build_feature_summary_df(best_model, X_train: pd.DataFrame) -> pd.DataFrame:
    X_num = X_train.apply(pd.to_numeric, errors="coerce")
    importance_map = dict(zip(best_model.selected_feature_names_, best_model.feature_importances_))
    selected_set = set(best_model.selected_feature_names_)
    binary_set = set(best_model.binary_feature_names_)
    all_nan_set = set(best_model.all_nan_dropped_feature_names_)

    rows = []
    for feature in best_model.zero_filtered_feature_names_:
        rows.append({
            "feature": feature,
            "zero_ratio_in_outer_train": compute_zero_ratio(X_num[feature]),
            "dropped_all_nan_after_zero_filter": feature in all_nan_set,
            "feature_type_after_filter": None if feature in all_nan_set else ("binary" if feature in binary_set else "continuous"),
            "selected_for_final_model": feature in selected_set,
            "final_model_importance": importance_map.get(feature, np.nan),
        })

    feature_summary_df = pd.DataFrame(rows)
    feature_summary_df = feature_summary_df.sort_values(
        by=["selected_for_final_model", "final_model_importance", "feature"],
        ascending=[False, False, True],
        na_position="last",
    )
    return feature_summary_df


def main():
    output_dir = OUTPUT_BASE_DIR / FEATURE_SET_NAME
    output_dir.mkdir(parents=True, exist_ok=True)

    total_start_time = time.perf_counter()

    log("Single-feature-matrix RF nested CV started")
    log(f"Feature set name: {FEATURE_SET_NAME}")
    log(f"Input file: {INPUT_FILE}")
    log(f"Outer CV file: {OUTER_CV_FILE}")
    log(f"Output dir: {output_dir}")

    df = pd.read_csv(INPUT_FILE)

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found.")

    validate_compound_keys(df, COMPOUND_KEY_COLUMNS)

    with open(OUTER_CV_FILE, "r", encoding="utf-8") as f:
        outer_cv = json.load(f)

    validate_outer_cv_indices(outer_cv, len(df))
    outer_cv_items = sort_outer_cv_items(outer_cv)

    feature_columns = [c for c in df.columns if c not in EXCLUDE_COLUMNS]
    if not feature_columns:
        raise ValueError("No feature columns found after excluding metadata/target columns.")

    available_meta_columns = [c for c in META_COLUMNS if c in df.columns]

    all_fold_metrics = []
    all_predictions = []
    all_best_params = []

    for fold_idx, (fold_name, fold_indices) in enumerate(outer_cv_items, start=1):
        fold_start_time = time.perf_counter()

        train_idx = np.asarray(fold_indices["train_idx"], dtype=int)
        valid_idx = np.asarray(fold_indices["valid_idx"], dtype=int)

        train_df = df.iloc[train_idx].reset_index(drop=True)
        valid_df = df.iloc[valid_idx].reset_index(drop=True)

        X_train = train_df[feature_columns].copy()
        X_valid = valid_df[feature_columns].copy()
        y_train = train_df[TARGET_COLUMN].copy()
        y_valid = valid_df[TARGET_COLUMN].copy()

        search_space, top_k_candidates, outer_train_usable_feature_count = build_search_space_for_outer_fold(
            X_train=X_train,
            feature_columns=feature_columns,
        )
        n_iter = len(search_space) * N_ITER_PER_SEARCH_PARAMETER
        inner_cv, inner_cv_method = build_inner_cv(y_train)

        estimator = TypedZeroFilteredTopKRFRegressor(
            zero_ratio_threshold=ZERO_RATIO_THRESHOLD,
            top_k=None,
            n_estimators=500,
            max_depth=None,
            max_features=0.10,
            min_impurity_decrease=0.0,
            min_samples_leaf=1,
            max_samples=1.0,
            binary_impute_strategy=BINARY_IMPUTE_STRATEGY,
            continuous_impute_strategy=CONTINUOUS_IMPUTE_STRATEGY,
            random_state=MODEL_RANDOM_STATE,
            n_jobs=N_JOBS_RF,
            bootstrap=True,
        )

        opt = BayesSearchCV(
            estimator=estimator,
            search_spaces=search_space,
            n_iter=n_iter,
            scoring=SCORING,
            cv=inner_cv,
            n_jobs=1,
            refit=True,
            random_state=MODEL_RANDOM_STATE,
            return_train_score=False,
            error_score="raise",
        )

        opt.fit(X_train, y_train)

        best_model = opt.best_estimator_
        y_pred = best_model.predict(X_valid)
        best_top_k = normalize_top_k(opt.best_params_.get("top_k"))

        metrics = compute_metrics(y_valid, y_pred)
        metrics["feature_set"] = FEATURE_SET_NAME
        metrics["fold"] = fold_name
        metrics["n_train"] = int(len(train_df))
        metrics["n_valid"] = int(len(valid_df))
        metrics["n_features_before_filter"] = int(len(feature_columns))
        metrics["estimated_usable_features_in_outer_train"] = int(outer_train_usable_feature_count)
        metrics["n_features_after_zero_filter"] = int(best_model.n_features_after_zero_filter_)
        metrics["n_features_after_all_nan_drop"] = int(best_model.n_features_after_all_nan_drop_)
        metrics["n_binary_features_after_filter"] = int(best_model.n_binary_features_after_filter_)
        metrics["n_continuous_features_after_filter"] = int(best_model.n_continuous_features_after_filter_)
        metrics["selected_top_k"] = best_top_k
        metrics["selected_top_k_label"] = "all" if best_top_k is None else str(best_top_k)
        metrics["top_k_applied"] = bool(best_model.top_k_applied_)
        metrics["n_features_after_topk"] = int(best_model.n_features_after_selection_)
        metrics["inner_cv_method"] = inner_cv_method
        metrics["fold_runtime_seconds"] = float(time.perf_counter() - fold_start_time)
        metrics["fold_runtime_minutes"] = float(metrics["fold_runtime_seconds"] / 60.0)

        all_fold_metrics.append(metrics)

        best_params_record = {
            "feature_set": FEATURE_SET_NAME,
            "fold": fold_name,
            "best_score_inner_cv_mae": float(-opt.best_score_),
            "inner_cv_method": inner_cv_method,
            "n_features_before_filter": int(len(feature_columns)),
            "estimated_usable_features_in_outer_train": int(outer_train_usable_feature_count),
            "n_features_after_zero_filter": int(best_model.n_features_after_zero_filter_),
            "n_features_after_all_nan_drop": int(best_model.n_features_after_all_nan_drop_),
            "n_binary_features_after_filter": int(best_model.n_binary_features_after_filter_),
            "n_continuous_features_after_filter": int(best_model.n_continuous_features_after_filter_),
            "n_features_after_topk": int(best_model.n_features_after_selection_),
            "top_k_candidates": [normalize_top_k(k) for k in top_k_candidates],
            "fixed_params": {
                "bootstrap": True,
                "zero_ratio_threshold": ZERO_RATIO_THRESHOLD,
                "binary_impute_strategy": BINARY_IMPUTE_STRATEGY,
                "continuous_impute_strategy": CONTINUOUS_IMPUTE_STRATEGY,
            },
            "best_params": {
                "top_k": best_top_k,
                "top_k_label": "all" if best_top_k is None else str(best_top_k),
                "n_estimators": int(opt.best_params_["n_estimators"]),
                "max_depth": to_python_scalar(opt.best_params_["max_depth"]),
                "max_features": float(opt.best_params_["max_features"]),
                "min_impurity_decrease": float(opt.best_params_["min_impurity_decrease"]),
                "min_samples_leaf": int(opt.best_params_["min_samples_leaf"]),
                "max_samples": float(opt.best_params_["max_samples"]),
            },
        }
        all_best_params.append(best_params_record)

        pred_df = pd.DataFrame({
            "feature_set": FEATURE_SET_NAME,
            "fold": fold_name,
            "row_index": valid_idx,
            "y_true_log10_pod": y_valid.values,
            "y_pred_log10_pod": y_pred,
            "residual": y_pred - y_valid.values,
            "abs_error": np.abs(y_pred - y_valid.values),
        })

        for col in available_meta_columns:
            pred_df[col] = valid_df[col].values

        all_predictions.append(pred_df)

        fold_dir = output_dir / fold_name
        fold_dir.mkdir(parents=True, exist_ok=True)

        feature_importance_df = pd.DataFrame({
            "feature": best_model.selected_feature_names_,
            "feature_type": best_model.selected_feature_types_,
            "importance": best_model.feature_importances_,
        }).sort_values("importance", ascending=False)

        feature_summary_df = build_feature_summary_df(best_model, X_train)
        inner_cv_results_df = pd.DataFrame(opt.cv_results_).sort_values("rank_test_score", ascending=True)

        feature_importance_df.to_csv(fold_dir / "feature_importance.csv", index=False)
        feature_summary_df.to_csv(fold_dir / "feature_summary.csv", index=False)
        pred_df.to_csv(fold_dir / "validation_predictions.csv", index=False)
        inner_cv_results_df.to_csv(fold_dir / "inner_cv_results.csv", index=False)

        with open(fold_dir / "best_params.json", "w", encoding="utf-8") as f:
            json.dump(best_params_record, f, indent=2, ensure_ascii=False)

        with open(fold_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)

    metrics_df = pd.DataFrame(all_fold_metrics)
    predictions_df = pd.concat(all_predictions, ignore_index=True)

    total_elapsed_sec = time.perf_counter() - total_start_time
    pooled_metrics = compute_metrics(
        predictions_df["y_true_log10_pod"].values,
        predictions_df["y_pred_log10_pod"].values,
    )

    summary_metrics = {
        "feature_set": FEATURE_SET_NAME,
        "n_samples": int(len(df)),
        "n_input_features": int(len(feature_columns)),
        "n_folds": int(len(metrics_df)),
        "outer_fold_MAE_mean": float(metrics_df["MAE"].mean()),
        "outer_fold_MAE_std": float(metrics_df["MAE"].std(ddof=1)),
        "outer_fold_MdAE_mean": float(metrics_df["MdAE"].mean()),
        "outer_fold_MdAE_std": float(metrics_df["MdAE"].std(ddof=1)),
        "outer_fold_RMSE_mean": float(metrics_df["RMSE"].mean()),
        "outer_fold_RMSE_std": float(metrics_df["RMSE"].std(ddof=1)),
        "outer_fold_R2_mean": float(metrics_df["R2"].mean()),
        "outer_fold_R2_std": float(metrics_df["R2"].std(ddof=1)),
        "pooled_out_of_fold_MAE": float(pooled_metrics["MAE"]),
        "pooled_out_of_fold_MdAE": float(pooled_metrics["MdAE"]),
        "pooled_out_of_fold_RMSE": float(pooled_metrics["RMSE"]),
        "pooled_out_of_fold_R2": float(pooled_metrics["R2"]),
        "n_features_after_zero_filter_mean": float(metrics_df["n_features_after_zero_filter"].mean()),
        "n_features_after_all_nan_drop_mean": float(metrics_df["n_features_after_all_nan_drop"].mean()),
        "n_binary_features_after_filter_mean": float(metrics_df["n_binary_features_after_filter"].mean()),
        "n_continuous_features_after_filter_mean": float(metrics_df["n_continuous_features_after_filter"].mean()),
        "n_features_after_topk_mean": float(metrics_df["n_features_after_topk"].mean()),
        "total_runtime_seconds": float(total_elapsed_sec),
        "total_runtime_minutes": float(total_elapsed_sec / 60.0),
    }

    run_config = {
        "feature_set": FEATURE_SET_NAME,
        "input_file": str(INPUT_FILE),
        "outer_cv_file": str(OUTER_CV_FILE),
        "output_dir": str(output_dir),
        "target_column": TARGET_COLUMN,
        "compound_key_columns": COMPOUND_KEY_COLUMNS,
        "exclude_columns": EXCLUDE_COLUMNS,
        "meta_columns": available_meta_columns,
        "zero_ratio_threshold": ZERO_RATIO_THRESHOLD,
        "binary_impute_strategy": BINARY_IMPUTE_STRATEGY,
        "continuous_impute_strategy": CONTINUOUS_IMPUTE_STRATEGY,
        "top_k_trigger_feature_count": TOP_K_TRIGGER,
        "top_k_values": TOP_K_VALUES,
        "scoring": SCORING,
        "n_inner_splits": N_INNER_SPLITS,
        "inner_random_state": INNER_RANDOM_STATE,
        "model_random_state": MODEL_RANDOM_STATE,
        "n_jobs_rf": N_JOBS_RF,
        "n_iter_per_search_parameter": N_ITER_PER_SEARCH_PARAMETER,
        "rf_search_space_template": {
            "n_estimators": RF_N_ESTIMATORS,
            "max_depth": RF_MAX_DEPTH,
            "max_features": RF_MAX_FEATURES,
            "min_impurity_decrease": RF_MIN_IMPURITY_DECREASE,
            "min_samples_leaf": RF_MIN_SAMPLES_LEAF,
            "max_samples": RF_MAX_SAMPLES,
            "top_k_rule": {
                "enabled_if_usable_feature_count_gt": TOP_K_TRIGGER,
                "top_k_candidates": TOP_K_VALUES,
            },
        },
    }

    metrics_df.to_csv(output_dir / "outer_fold_metrics.csv", index=False)
    predictions_df.to_csv(output_dir / "all_validation_predictions.csv", index=False)

    with open(output_dir / "all_best_params.json", "w", encoding="utf-8") as f:
        json.dump(all_best_params, f, indent=2, ensure_ascii=False)

    with open(output_dir / "summary_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary_metrics, f, indent=2, ensure_ascii=False)

    with open(output_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2, ensure_ascii=False)

    log(f"RF nested CV finished in {total_elapsed_sec / 60.0:.2f} minutes")


if __name__ == "__main__":
    main()