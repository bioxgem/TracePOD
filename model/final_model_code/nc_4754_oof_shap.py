from pathlib import Path

# Paths are resolved relative to the repository root so the code runs anywhere.
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data"

import json
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import shap

from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer


# =========================================================
# User config
# =========================================================
INPUT_FILE = Path(f"{DATA_ROOT}/feature_generate/nc_4754_old_JP.csv")
NESTED_CV_INDICES_FILE = Path(f"{DATA_ROOT}/rf_final_model/nested_cv_split/nc_4754/nested_cv_indices.json")
NESTED_SUMMARY_FILE = Path(f"{DATA_ROOT}/rf_final_model/nc_4754_old_JP_nested/rf_nested_summary.json")
OUTPUT_DIR = Path(f"{DATA_ROOT}/rf_final_model/nc_4754_oof_shap")

SHAP_N_JOBS = 16
SHAP_BATCH_SIZE = 256

TARGET_COLUMN = "log10(POD)"
EXCLUDE_COLUMNS = ["casrn", "dtxsid", "name", "count", "canonical_smiles", TARGET_COLUMN]
META_COLUMNS = ["casrn", "dtxsid", "name", "count"]

EPS = 1e-12


# =========================================================
# Model class definition
# Must match the training script logic
# =========================================================
def compute_zero_ratio(series: pd.Series) -> float:
    s = pd.to_numeric(series, errors="coerce")
    return float((s == 0).mean())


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


# =========================================================
# Helpers
# =========================================================
def normalize_top_k(value):
    if value is None:
        return None
    if isinstance(value, str) and value.lower() == "none":
        return None
    return int(value)


def safe_mean(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.mean(x)) if x.size > 0 else np.nan


def safe_median(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size > 0 else np.nan


def safe_quantile(x, q):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.quantile(x, q)) if x.size > 0 else np.nan


def safe_std(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.std(x, ddof=1)) if x.size > 1 else np.nan


def safe_fraction(condition_array):
    condition_array = np.asarray(condition_array, dtype=bool)
    return float(np.mean(condition_array)) if condition_array.size > 0 else np.nan


def normalize_shap_values(shap_values, n_samples: int) -> np.ndarray:
    if isinstance(shap_values, list):
        if len(shap_values) != 1:
            raise ValueError(f"Unexpected list output from SHAP: len={len(shap_values)}")
        shap_values = shap_values[0]

    shap_values = np.asarray(shap_values, dtype=np.float64)

    if shap_values.ndim == 3 and shap_values.shape[-1] == 1:
        shap_values = shap_values[:, :, 0]

    if shap_values.ndim != 2:
        raise ValueError(f"Unexpected SHAP matrix shape: {shap_values.shape}")

    if shap_values.shape[0] != n_samples:
        raise ValueError(
            f"SHAP row count {shap_values.shape[0]} does not match n_samples {n_samples}"
        )

    return shap_values


def normalize_base_values(base_values, n_samples: int) -> np.ndarray:
    base_values = np.asarray(base_values, dtype=np.float64)

    if base_values.ndim == 0:
        return np.full(n_samples, float(base_values), dtype=np.float64)

    if base_values.ndim == 2 and base_values.shape[1] == 1:
        base_values = base_values[:, 0]

    base_values = base_values.reshape(-1)

    if base_values.shape[0] == 1:
        return np.full(n_samples, float(base_values[0]), dtype=np.float64)

    if base_values.shape[0] != n_samples:
        raise ValueError(
            f"base_values length {base_values.shape[0]} does not match n_samples {n_samples}"
        )

    return base_values


def compute_tree_shap_batch(model, X_batch: np.ndarray):
    explainer = shap.TreeExplainer(
        model,
        feature_perturbation="tree_path_dependent",
        model_output="raw",
    )

    try:
        explanation = explainer(X_batch, check_additivity=False)
        shap_values = normalize_shap_values(explanation.values, X_batch.shape[0])
        base_values = normalize_base_values(explanation.base_values, X_batch.shape[0])
        backend = "Explanation"
    except Exception:
        shap_values_raw = explainer.shap_values(
            X_batch,
            approximate=False,
            check_additivity=False,
        )
        shap_values = normalize_shap_values(shap_values_raw, X_batch.shape[0])
        base_values = normalize_base_values(explainer.expected_value, X_batch.shape[0])
        backend = "Legacy shap_values"

    return shap_values, base_values, backend


def compute_tree_shap_parallel(model, X: np.ndarray, n_jobs: int, batch_size: int):
    n_samples = X.shape[0]
    batch_starts = list(range(0, n_samples, batch_size))
    batches = [X[start:start + batch_size] for start in batch_starts]

    results = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(compute_tree_shap_batch)(model, batch) for batch in batches
    )

    shap_values = np.vstack([item[0] for item in results])
    base_values = np.concatenate([item[1] for item in results])
    backends = [item[2] for item in results]

    if shap_values.shape[0] != n_samples:
        raise ValueError(
            f"Stacked SHAP rows {shap_values.shape[0]} do not match n_samples {n_samples}"
        )

    if base_values.shape[0] != n_samples:
        raise ValueError(
            f"Stacked base_values rows {base_values.shape[0]} do not match n_samples {n_samples}"
        )

    return shap_values, base_values, ",".join(sorted(set(backends)))


def load_outer_splits(nested_cv_indices_file: Path, n_rows: int):
    with open(nested_cv_indices_file, "r", encoding="utf-8") as f:
        nested_cv = json.load(f)

    outer_fold_names = sorted(nested_cv.keys(), key=lambda x: int(x.split("_")[-1]))
    outer_splits = []
    all_outer_test = []

    for outer_fold_name in outer_fold_names:
        fold = nested_cv[outer_fold_name]
        outer_train_idx = np.asarray(fold["outer_train_idx"], dtype=int)
        outer_test_idx = np.asarray(fold["outer_test_idx"], dtype=int)

        if outer_train_idx.min() < 0 or outer_test_idx.min() < 0:
            raise ValueError(f"{outer_fold_name}: negative indices found")

        if outer_train_idx.max() >= n_rows or outer_test_idx.max() >= n_rows:
            raise ValueError(f"{outer_fold_name}: indices exceed dataset row count {n_rows}")

        if len(np.intersect1d(outer_train_idx, outer_test_idx)) > 0:
            raise ValueError(f"{outer_fold_name}: outer train/test overlap found")

        outer_splits.append({
            "outer_fold_name": outer_fold_name,
            "outer_train_idx": outer_train_idx,
            "outer_test_idx": outer_test_idx,
        })
        all_outer_test.extend(outer_test_idx.tolist())

    if sorted(all_outer_test) != list(range(n_rows)):
        raise ValueError("Outer test indices do not cover all rows exactly once")

    return outer_splits


def load_best_params_map(nested_summary_file: Path):
    with open(nested_summary_file, "r", encoding="utf-8") as f:
        nested_summary = json.load(f)

    rows = nested_summary["outer_fold_best_params"]
    best_params_map = {}
    for row in rows:
        outer_fold = row["outer_fold"]
        best_params_map[outer_fold] = row
    return best_params_map, nested_summary


def build_estimator_from_saved_best_params(best_params: dict):
    return TypedZeroFilteredTopKRFRegressor(
        zero_ratio_threshold=float(best_params["zero_ratio_threshold"]),
        top_k=normalize_top_k(best_params.get("top_k")),
        n_estimators=int(best_params["n_estimators"]),
        max_depth=best_params["max_depth"],
        max_features=float(best_params["max_features"]),
        min_impurity_decrease=float(best_params["min_impurity_decrease"]),
        min_samples_leaf=int(best_params["min_samples_leaf"]),
        max_samples=float(best_params["max_samples"]),
        binary_impute_strategy=str(best_params["binary_impute_strategy"]),
        continuous_impute_strategy=str(best_params["continuous_impute_strategy"]),
        random_state=int(best_params["random_state"]),
        n_jobs=int(best_params["n_jobs_rf"]),
        bootstrap=bool(best_params["bootstrap"]),
    )


def build_prediction_export_df(
    df: pd.DataFrame,
    y_true,
    y_pred,
    base_values,
    shap_sum,
    reconstructed_pred,
    reconstruction_error,
    fold_labels,
):
    meta_cols = [c for c in META_COLUMNS if c in df.columns]

    export_df = df[meta_cols].copy()
    export_df.insert(0, "row_index", df.index.astype(int))
    export_df[TARGET_COLUMN] = np.asarray(y_true, dtype=float)
    export_df["predicted_outer_cv_rebuilt"] = np.asarray(y_pred, dtype=float)
    export_df["residual__predicted_outer_cv_rebuilt"] = export_df[TARGET_COLUMN] - export_df["predicted_outer_cv_rebuilt"]
    export_df["absolute_error__predicted_outer_cv_rebuilt"] = export_df["residual__predicted_outer_cv_rebuilt"].abs()
    export_df["shap_base_value"] = np.asarray(base_values, dtype=float)
    export_df["shap_sum"] = np.asarray(shap_sum, dtype=float)
    export_df["shap_reconstructed_prediction"] = np.asarray(reconstructed_pred, dtype=float)
    export_df["shap_reconstruction_error"] = np.asarray(reconstruction_error, dtype=float)
    export_df["outer_fold"] = fold_labels
    return export_df


def build_oof_feature_summary(
    shap_values_df: pd.DataFrame,
    feature_values_df: pd.DataFrame,
    feature_type_map: dict,
    feature_selected_in_n_outer_folds: dict,
    n_total_outer_folds: int,
):
    rows = []

    for feature in shap_values_df.columns:
        shap_col = pd.to_numeric(shap_values_df[feature], errors="coerce").values.astype(float)
        value_col = pd.to_numeric(feature_values_df[feature], errors="coerce").values.astype(float)

        valid_mask = np.isfinite(shap_col)
        shap_valid = shap_col[valid_mask]
        value_valid = value_col[valid_mask]

        if shap_valid.size == 0:
            continue

        rows.append({
            "feature": feature,
            "feature_type": feature_type_map.get(feature, "unknown"),
            "selected_in_n_outer_folds": int(feature_selected_in_n_outer_folds.get(feature, 0)),
            "selected_in_outer_fold_fraction": float(
                feature_selected_in_n_outer_folds.get(feature, 0) / n_total_outer_folds
            ),
            "n_oof_rows_with_feature": int(valid_mask.sum()),
            "oof_row_coverage_fraction": float(valid_mask.mean()),
            "mean_shap": float(np.mean(shap_valid)),
            "mean_abs_shap": float(np.mean(np.abs(shap_valid))),
            "std_shap": float(np.std(shap_valid, ddof=1)) if shap_valid.size > 1 else np.nan,
            "std_abs_shap": float(np.std(np.abs(shap_valid), ddof=1)) if shap_valid.size > 1 else np.nan,
            "min_shap": float(np.min(shap_valid)),
            "q05_shap": float(np.quantile(shap_valid, 0.05)),
            "q25_shap": float(np.quantile(shap_valid, 0.25)),
            "median_shap": float(np.quantile(shap_valid, 0.50)),
            "q75_shap": float(np.quantile(shap_valid, 0.75)),
            "q95_shap": float(np.quantile(shap_valid, 0.95)),
            "max_shap": float(np.max(shap_valid)),
            "mean_feature_value": float(np.mean(value_valid)),
            "std_feature_value": float(np.std(value_valid, ddof=1)) if value_valid.size > 1 else np.nan,
            "min_feature_value": float(np.min(value_valid)),
            "max_feature_value": float(np.max(value_valid)),
        })

    summary_df = pd.DataFrame(rows)
    if summary_df.empty:
        return summary_df

    summary_df = summary_df.sort_values(
        by=["mean_abs_shap", "mean_shap", "feature"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    summary_df["rank_by_mean_abs_shap"] = np.arange(1, len(summary_df) + 1)
    return summary_df


def build_oof_binary_presence_summary(
    feature_summary_df: pd.DataFrame,
    shap_values_df: pd.DataFrame,
    feature_values_df: pd.DataFrame,
):
    binary_summary_lookup = feature_summary_df.set_index("feature")
    binary_features = feature_summary_df.loc[
        feature_summary_df["feature_type"].astype(str).str.lower() == "binary",
        "feature"
    ].tolist()

    rows = []

    for feature in binary_features:
        x = pd.to_numeric(feature_values_df[feature], errors="coerce").values.astype(float)
        shap_col = pd.to_numeric(shap_values_df[feature], errors="coerce").values.astype(float)

        valid_mask = np.isfinite(x) & np.isfinite(shap_col)
        x = x[valid_mask]
        shap_col = shap_col[valid_mask]

        if x.size == 0:
            continue

        mask_x1 = x == 1
        mask_x0 = x == 0

        x1_vals = shap_col[mask_x1]
        x0_vals = shap_col[mask_x0]

        abs_x1 = np.abs(x1_vals)
        abs_x0 = np.abs(x0_vals)

        mean_abs_x1 = safe_mean(abs_x1)
        mean_abs_x0 = safe_mean(abs_x0)
        delta_abs = mean_abs_x1 - mean_abs_x0 if np.isfinite(mean_abs_x1) and np.isfinite(mean_abs_x0) else np.nan
        ratio_abs = mean_abs_x1 / (mean_abs_x0 + EPS) if np.isfinite(mean_abs_x1) and np.isfinite(mean_abs_x0) else np.nan

        pos_frac_x1 = safe_fraction(x1_vals > 0)
        neg_frac_x1 = safe_fraction(x1_vals < 0)
        sign_consistency_x1 = max(pos_frac_x1, neg_frac_x1) if np.isfinite(pos_frac_x1) and np.isfinite(neg_frac_x1) else np.nan

        n_valid = int(len(x))
        n1 = int(mask_x1.sum())
        n0 = int(mask_x0.sum())
        prevalence = float(n1 / n_valid) if n_valid > 0 else np.nan

        rows.append({
            "feature": feature,
            "feature_type": "binary",
            "n_oof_rows_with_feature": n_valid,
            "n_x_eq_1": n1,
            "n_x_eq_0": n0,
            "prevalence_x_eq_1": prevalence,
            "global_mean_abs_shap": float(binary_summary_lookup.loc[feature, "mean_abs_shap"]),
            "global_mean_shap": float(binary_summary_lookup.loc[feature, "mean_shap"]),
            "selected_in_n_outer_folds": int(binary_summary_lookup.loc[feature, "selected_in_n_outer_folds"]),
            "selected_in_outer_fold_fraction": float(binary_summary_lookup.loc[feature, "selected_in_outer_fold_fraction"]),
            "oof_row_coverage_fraction": float(binary_summary_lookup.loc[feature, "oof_row_coverage_fraction"]),
            "mean_abs_shap_x_eq_1": mean_abs_x1,
            "mean_abs_shap_x_eq_0": mean_abs_x0,
            "delta_mean_abs_shap_x1_minus_x0": delta_abs,
            "ratio_abs_x1_over_x0": ratio_abs,
            "median_abs_shap_x_eq_1": safe_median(abs_x1),
            "median_abs_shap_x_eq_0": safe_median(abs_x0),
            "q75_abs_shap_x_eq_1": safe_quantile(abs_x1, 0.75),
            "q90_abs_shap_x_eq_1": safe_quantile(abs_x1, 0.90),
            "q95_abs_shap_x_eq_1": safe_quantile(abs_x1, 0.95),
            "std_abs_shap_x_eq_1": safe_std(abs_x1),
            "mean_shap_x_eq_1": safe_mean(x1_vals),
            "median_shap_x_eq_1": safe_median(x1_vals),
            "q25_shap_x_eq_1": safe_quantile(x1_vals, 0.25),
            "q75_shap_x_eq_1": safe_quantile(x1_vals, 0.75),
            "mean_shap_x_eq_0": safe_mean(x0_vals),
            "positive_shap_fraction_x_eq_1": pos_frac_x1,
            "negative_shap_fraction_x_eq_1": neg_frac_x1,
            "sign_consistency_x_eq_1": sign_consistency_x1,
        })

    binary_presence_df = pd.DataFrame(rows)
    if binary_presence_df.empty:
        return binary_presence_df

    binary_presence_df = binary_presence_df.sort_values(
        by=["mean_abs_shap_x_eq_1", "median_abs_shap_x_eq_1", "feature"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    binary_presence_df["binary_rank_by_mean_abs_shap_x_eq_1"] = np.arange(
        1, len(binary_presence_df) + 1
    )

    binary_presence_df["binary_rank_by_delta_mean_abs_shap_x1_minus_x0"] = (
        binary_presence_df["delta_mean_abs_shap_x1_minus_x0"]
        .rank(method="first", ascending=False)
        .astype("Int64")
    )

    return binary_presence_df


# =========================================================
# Main
# =========================================================
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    total_start_time = time.perf_counter()

    df = pd.read_csv(INPUT_FILE)
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found.")

    feature_columns = [c for c in df.columns if c not in EXCLUDE_COLUMNS]
    if not feature_columns:
        raise ValueError("No feature columns found after excluding metadata/target columns.")

    X = df[feature_columns].copy()
    y_true = df[TARGET_COLUMN].copy()

    outer_splits = load_outer_splits(NESTED_CV_INDICES_FILE, n_rows=len(df))
    best_params_map, nested_summary = load_best_params_map(NESTED_SUMMARY_FILE)

    n_rows = len(df)

    y_outer_pred = np.full(n_rows, np.nan, dtype=float)
    oof_base_values = np.full(n_rows, np.nan, dtype=float)
    oof_shap_sum = np.full(n_rows, np.nan, dtype=float)
    outer_fold_labels = np.empty(n_rows, dtype=object)

    shap_by_feature = {}
    value_by_feature = {}
    feature_type_votes = defaultdict(list)
    feature_selected_in_n_outer_folds = Counter()
    fold_backend_rows = []

    for outer_split in outer_splits:
        outer_fold_name = outer_split["outer_fold_name"]
        outer_train_idx = outer_split["outer_train_idx"]
        outer_test_idx = outer_split["outer_test_idx"]

        if outer_fold_name not in best_params_map:
            raise ValueError(f"Missing best params for {outer_fold_name} in {NESTED_SUMMARY_FILE}")

        best_params = best_params_map[outer_fold_name]
        estimator = build_estimator_from_saved_best_params(best_params)

        X_outer_train = X.iloc[outer_train_idx].copy()
        y_outer_train = y_true.iloc[outer_train_idx].copy()
        X_outer_test = X.iloc[outer_test_idx].copy()

        estimator.fit(X_outer_train, y_outer_train)

        X_test_processed = estimator._transform_preprocessor(X_outer_test)
        X_test_selected = X_test_processed[:, estimator.selected_idx_]
        X_test_selected = np.asarray(X_test_selected, dtype=np.float32, order="C")

        selected_feature_names = list(estimator.selected_feature_names_)
        selected_feature_types = list(estimator.selected_feature_types_)

        y_test_pred = np.asarray(estimator.model_.predict(X_test_selected), dtype=np.float64).reshape(-1)

        shap_values_fold, base_values_fold, shap_backend_used = compute_tree_shap_parallel(
            model=estimator.model_,
            X=X_test_selected,
            n_jobs=SHAP_N_JOBS,
            batch_size=SHAP_BATCH_SIZE,
        )

        if shap_values_fold.shape != (len(outer_test_idx), len(selected_feature_names)):
            raise ValueError(
                f"{outer_fold_name}: unexpected SHAP shape {shap_values_fold.shape}"
            )

        y_outer_pred[outer_test_idx] = y_test_pred
        oof_base_values[outer_test_idx] = base_values_fold
        oof_shap_sum[outer_test_idx] = shap_values_fold.sum(axis=1)
        outer_fold_labels[outer_test_idx] = outer_fold_name

        fold_backend_rows.append({
            "outer_fold": outer_fold_name,
            "shap_backend_used": shap_backend_used,
            "n_test_rows": int(len(outer_test_idx)),
            "n_selected_features": int(len(selected_feature_names)),
        })

        for j, feature in enumerate(selected_feature_names):
            if feature not in shap_by_feature:
                shap_by_feature[feature] = np.full(n_rows, np.nan, dtype=np.float64)
                value_by_feature[feature] = np.full(n_rows, np.nan, dtype=np.float64)

            shap_by_feature[feature][outer_test_idx] = shap_values_fold[:, j]
            value_by_feature[feature][outer_test_idx] = X_test_selected[:, j]
            feature_type_votes[feature].append(selected_feature_types[j])

        for feature in selected_feature_names:
            feature_selected_in_n_outer_folds[feature] += 1

    if np.isnan(y_outer_pred).any():
        missing_count = int(np.isnan(y_outer_pred).sum())
        raise ValueError(f"OOF prediction contains {missing_count} missing rows.")

    oof_reconstructed_pred = oof_base_values + oof_shap_sum
    oof_reconstruction_error = oof_reconstructed_pred - y_outer_pred

    ordered_features = sorted(shap_by_feature.keys())

    shap_values_df = pd.DataFrame(
        {feature: shap_by_feature[feature] for feature in ordered_features}
    )
    feature_values_df = pd.DataFrame(
        {feature: value_by_feature[feature] for feature in ordered_features}
    )

    feature_type_map = {}
    for feature, votes in feature_type_votes.items():
        vote_counter = Counter(votes)
        feature_type_map[feature] = vote_counter.most_common(1)[0][0]

    oof_feature_summary_df = build_oof_feature_summary(
        shap_values_df=shap_values_df,
        feature_values_df=feature_values_df,
        feature_type_map=feature_type_map,
        feature_selected_in_n_outer_folds=feature_selected_in_n_outer_folds,
        n_total_outer_folds=len(outer_splits),
    )

    oof_binary_presence_df = build_oof_binary_presence_summary(
        feature_summary_df=oof_feature_summary_df,
        shap_values_df=shap_values_df,
        feature_values_df=feature_values_df,
    )

    oof_feature_mean_shap_list_df = oof_feature_summary_df[
        [
            "feature",
            "feature_type",
            "selected_in_n_outer_folds",
            "selected_in_outer_fold_fraction",
            "n_oof_rows_with_feature",
            "oof_row_coverage_fraction",
            "mean_shap",
            "mean_abs_shap",
        ]
    ].copy()

    oof_shap_matrix_df = pd.DataFrame(
        {f"shap__{feature}": shap_values_df[feature].values for feature in ordered_features}
    )
    meta_cols_available = [c for c in META_COLUMNS if c in df.columns]
    for col in reversed(meta_cols_available):
        oof_shap_matrix_df.insert(0, col, df[col].values)

    oof_shap_matrix_df.insert(len(meta_cols_available), TARGET_COLUMN, y_true.values)
    oof_shap_matrix_df.insert(len(meta_cols_available) + 1, "predicted_outer_cv_rebuilt", y_outer_pred)
    oof_shap_matrix_df.insert(len(meta_cols_available) + 2, "shap_base_value", oof_base_values)
    oof_shap_matrix_df.insert(len(meta_cols_available) + 3, "shap_sum", oof_shap_sum)
    oof_shap_matrix_df.insert(len(meta_cols_available) + 4, "shap_reconstructed_prediction", oof_reconstructed_pred)
    oof_shap_matrix_df.insert(len(meta_cols_available) + 5, "shap_reconstruction_error", oof_reconstruction_error)
    oof_shap_matrix_df.insert(len(meta_cols_available) + 6, "outer_fold", outer_fold_labels)

    oof_selected_feature_matrix_df = feature_values_df.copy()
    for col in reversed(meta_cols_available):
        oof_selected_feature_matrix_df.insert(0, col, df[col].values)
    oof_selected_feature_matrix_df.insert(len(meta_cols_available), TARGET_COLUMN, y_true.values)
    oof_selected_feature_matrix_df.insert(len(meta_cols_available) + 1, "predicted_outer_cv_rebuilt", y_outer_pred)
    oof_selected_feature_matrix_df.insert(len(meta_cols_available) + 2, "outer_fold", outer_fold_labels)

    oof_outer_predictions_df = build_prediction_export_df(
        df=df,
        y_true=y_true,
        y_pred=y_outer_pred,
        base_values=oof_base_values,
        shap_sum=oof_shap_sum,
        reconstructed_pred=oof_reconstructed_pred,
        reconstruction_error=oof_reconstruction_error,
        fold_labels=outer_fold_labels,
    )

    oof_shap_matrix_file = OUTPUT_DIR / "oof_shap_matrix.csv"
    oof_selected_feature_matrix_file = OUTPUT_DIR / "oof_selected_feature_matrix.csv"
    oof_feature_mean_shap_list_file = OUTPUT_DIR / "oof_feature_mean_shap_list.csv"
    oof_shap_feature_summary_file = OUTPUT_DIR / "oof_shap_feature_summary_full.csv"
    oof_binary_presence_file = OUTPUT_DIR / "oof_binary_feature_presence_analysis.csv"
    oof_outer_predictions_file = OUTPUT_DIR / "oof_outer_predictions.csv"
    oof_metadata_file = OUTPUT_DIR / "oof_shap_analysis_metadata.json"

    oof_shap_matrix_df.to_csv(oof_shap_matrix_file, index=False)
    oof_selected_feature_matrix_df.to_csv(oof_selected_feature_matrix_file, index=False)
    oof_feature_mean_shap_list_df.to_csv(oof_feature_mean_shap_list_file, index=False)
    oof_feature_summary_df.to_csv(oof_shap_feature_summary_file, index=False)
    oof_binary_presence_df.to_csv(oof_binary_presence_file, index=False)
    oof_outer_predictions_df.to_csv(oof_outer_predictions_file, index=False)

    metadata = {
        "input_file": str(INPUT_FILE),
        "nested_cv_indices_file": str(NESTED_CV_INDICES_FILE),
        "nested_summary_file": str(NESTED_SUMMARY_FILE),
        "output_dir": str(OUTPUT_DIR),
        "target_column": TARGET_COLUMN,
        "excluded_columns": EXCLUDE_COLUMNS,
        "meta_columns": META_COLUMNS,
        "n_samples": int(len(df)),
        "n_input_features_before_pipeline": int(len(feature_columns)),
        "n_outer_folds": int(len(outer_splits)),
        "oof_prediction_source": (
            "Each sample was predicted and explained only by the outer-fold model "
            "reconstructed from that fold's saved best_params and fitted on outer_train only."
        ),
        "shap_method": "TreeExplainer",
        "shap_feature_perturbation": "tree_path_dependent",
        "shap_model_output": "raw",
        "shap_parallel_n_jobs": int(SHAP_N_JOBS),
        "shap_parallel_batch_size": int(SHAP_BATCH_SIZE),
        "mean_absolute_reconstruction_error": float(np.mean(np.abs(oof_reconstruction_error))),
        "median_absolute_reconstruction_error": float(np.median(np.abs(oof_reconstruction_error))),
        "max_absolute_reconstruction_error": float(np.max(np.abs(oof_reconstruction_error))),
        "n_union_selected_features_across_outer_folds": int(len(ordered_features)),
        "feature_selection_coverage_note": (
            "If a feature was not selected by a given outer-fold model, that feature is NaN for rows "
            "belonging to that fold in the OOF SHAP/value matrices. Feature summaries use only rows "
            "where the feature was available in OOF form."
        ),
        "important_interpretation_notes": [
            "This is an OOF SHAP reconstruction, not final-refit SHAP.",
            "Each row's SHAP values come from an outer-fold model that did not train on that row.",
            "Binary feature summaries therefore reflect out-of-fold local attribution conditional on fold-specific preprocessing and top-k selection.",
            "Because top-k selection may differ across folds, feature coverage can vary by feature.",
            "Use mean_shap_x_eq_1 from oof_binary_feature_presence_analysis.csv for feature-level directional attribution when a binary feature is present.",
        ],
        "fold_backend_summary": fold_backend_rows,
        "output_files": {
            "oof_shap_matrix": str(oof_shap_matrix_file),
            "oof_selected_feature_matrix": str(oof_selected_feature_matrix_file),
            "oof_feature_mean_shap_list": str(oof_feature_mean_shap_list_file),
            "oof_shap_feature_summary_full": str(oof_shap_feature_summary_file),
            "oof_binary_feature_presence_analysis": str(oof_binary_presence_file),
            "oof_outer_predictions": str(oof_outer_predictions_file),
        },
        "runtime_seconds": float(time.perf_counter() - total_start_time),
        "runtime_minutes": float((time.perf_counter() - total_start_time) / 60.0),
    }

    with open(oof_metadata_file, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()