from pathlib import Path

# Paths are resolved relative to the repository root so the code runs anywhere.
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data"

import json
import time
from datetime import datetime
from collections import Counter

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score
from skopt import BayesSearchCV
from skopt.space import Categorical, Integer, Real


# =========================================================
# User config
# =========================================================
INPUT_FILE = Path(f"{DATA_ROOT}/feature_generate/nc_4754_old_JP.csv")
NESTED_CV_INDICES_FILE = Path(f"{DATA_ROOT}/rf_final_model/nested_cv_split/nc_4754/nested_cv_indices.json")
OUTPUT_DIR = Path(f"{DATA_ROOT}/rf_final_model/nc_4754_old_JP_nested")


# =========================================================
# Fixed config
# =========================================================
TARGET_COLUMN = "log10(POD)"
EXCLUDE_COLUMNS = ["casrn", "dtxsid", "name", "count", "canonical_smiles", TARGET_COLUMN]
META_COLUMNS = ["casrn", "dtxsid", "name", "count", TARGET_COLUMN]
COMPOUND_KEY_COLUMNS = ["dtxsid", "casrn"]

ZERO_RATIO_THRESHOLD = 0.995
TOP_K_VALUES_FINAL = [None, 300, 350, 400, 450, 500]
TOP_K_TRIGGER = 250

N_JOBS_RF = -1
MODEL_RANDOM_STATE = 42
SCORING = "neg_mean_absolute_error"
N_BAYES_ITER = 60

BINARY_IMPUTE_STRATEGY = "most_frequent"
CONTINUOUS_IMPUTE_STRATEGY = "median"
BOOTSTRAP = True

# nc_4754 search space revised from previous result
SEARCH_N_ESTIMATORS_LOW = 450
SEARCH_N_ESTIMATORS_HIGH = 900

SEARCH_MAX_DEPTH_VALUES = [24, 32, 40, 48, None]

SEARCH_MAX_FEATURES_LOW = 0.10
SEARCH_MAX_FEATURES_HIGH = 0.18

SEARCH_MIN_IMPURITY_DECREASE_VALUES = [0.0, 1e-7, 1e-6, 1e-5]

SEARCH_MIN_SAMPLES_LEAF_LOW = 1
SEARCH_MIN_SAMPLES_LEAF_HIGH = 6

SEARCH_MAX_SAMPLES_LOW = 0.94
SEARCH_MAX_SAMPLES_HIGH = 1.0

# Plot config
PLOT_TITLE = "general non-cancer toxicity"
PLOT_XLABEL = "predicted log10(POD)"
PLOT_YLABEL = "experimental log10(POD)"
PLOT_FIGSIZE = (8.8, 5.6)
PLOT_DPI = 600
PLOT_TRAIN_COLOR = "#18a58f"
PLOT_OUTER_COLOR = "#3f4fe0"
PLOT_TRAIN_ALPHA = 0.48
PLOT_OUTER_ALPHA = 0.48
PLOT_MARKER_SIZE = 28


# =========================================================
# Utilities
# =========================================================
def log(message: str) -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now}] {message}", flush=True)


def compute_zero_ratio(series: pd.Series) -> float:
    s = pd.to_numeric(series, errors="coerce")
    return float((s == 0).mean())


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


def serialize_value(value):
    if value is None:
        return None
    return to_python_scalar(value)


def validate_compound_keys(df: pd.DataFrame, key_columns: list[str]) -> None:
    missing_cols = [c for c in key_columns if c not in df.columns]
    if missing_cols:
        return

    if df[key_columns].isna().any().any():
        raise ValueError(f"NaN found in compound key columns: {key_columns}")

    compound_index = pd.MultiIndex.from_frame(df[key_columns], names=key_columns)
    if compound_index.has_duplicates:
        dup_rows = df.loc[compound_index.duplicated(), key_columns]
        raise ValueError(
            "Duplicate compound keys found. "
            f"Example duplicates:\n{dup_rows.head().to_string(index=False)}"
        )


def estimate_usable_feature_count(
    X: pd.DataFrame,
    feature_columns: list[str],
    zero_ratio_threshold: float,
) -> int:
    X_num = X[feature_columns].apply(pd.to_numeric, errors="coerce")

    zero_filtered = [
        col for col in feature_columns
        if compute_zero_ratio(X_num[col]) < zero_ratio_threshold
    ]

    non_empty = [
        col for col in zero_filtered
        if X_num[col].notna().any()
    ]

    return len(non_empty)


def build_search_space_full_data(
    X: pd.DataFrame,
    feature_columns: list[str],
):
    usable_feature_count = estimate_usable_feature_count(
        X=X,
        feature_columns=feature_columns,
        zero_ratio_threshold=ZERO_RATIO_THRESHOLD,
    )

    search_space = {
        "n_estimators": Integer(SEARCH_N_ESTIMATORS_LOW, SEARCH_N_ESTIMATORS_HIGH),
        "max_depth": Categorical(SEARCH_MAX_DEPTH_VALUES),
        "max_features": Real(SEARCH_MAX_FEATURES_LOW, SEARCH_MAX_FEATURES_HIGH, prior="uniform"),
        "min_impurity_decrease": Categorical(SEARCH_MIN_IMPURITY_DECREASE_VALUES),
        "min_samples_leaf": Integer(SEARCH_MIN_SAMPLES_LEAF_LOW, SEARCH_MIN_SAMPLES_LEAF_HIGH),
        "max_samples": Real(SEARCH_MAX_SAMPLES_LOW, SEARCH_MAX_SAMPLES_HIGH, prior="uniform"),
    }

    top_k_candidates = []
    if usable_feature_count > TOP_K_TRIGGER:
        top_k_candidates = [
            k for k in TOP_K_VALUES_FINAL
            if k is None or k <= usable_feature_count
        ]
        if len(top_k_candidates) > 1:
            search_space["top_k"] = Categorical(top_k_candidates)

    return search_space, top_k_candidates, usable_feature_count


def compute_regression_metrics(y_true, y_pred) -> dict:
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    residuals = y_true_arr - y_pred_arr

    rmse = float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr)))
    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    mdae = float(median_absolute_error(y_true_arr, y_pred_arr))
    r2 = float(r2_score(y_true_arr, y_pred_arr))
    mean_error = float(np.mean(residuals))
    mean_abs_error = float(np.mean(np.abs(residuals)))

    return {
        "n_samples": int(len(y_true_arr)),
        "rmse": rmse,
        "mae": mae,
        "mdae": mdae,
        "r2": r2,
        "mean_error": mean_error,
        "mean_absolute_error_check": mean_abs_error,
    }


def build_estimator_from_params(best_params: dict):
    return TypedZeroFilteredTopKRFRegressor(
        zero_ratio_threshold=best_params["zero_ratio_threshold"],
        top_k=best_params["top_k"],
        n_estimators=best_params["n_estimators"],
        max_depth=best_params["max_depth"],
        max_features=best_params["max_features"],
        min_impurity_decrease=best_params["min_impurity_decrease"],
        min_samples_leaf=best_params["min_samples_leaf"],
        max_samples=best_params["max_samples"],
        binary_impute_strategy=best_params["binary_impute_strategy"],
        continuous_impute_strategy=best_params["continuous_impute_strategy"],
        random_state=best_params["random_state"],
        n_jobs=best_params["n_jobs_rf"],
        bootstrap=best_params["bootstrap"],
    )


def get_available_meta_columns(df: pd.DataFrame) -> list[str]:
    preferred_columns = ["dtxsid", "casrn", "name", "count"]
    return [c for c in preferred_columns if c in df.columns]


def build_prediction_export_df(
    df: pd.DataFrame,
    y_true,
    y_pred,
    prediction_column_name: str,
    fold_labels=None,
    fold_label_name="outer_fold",
) -> pd.DataFrame:
    meta_cols = get_available_meta_columns(df)
    export_df = df[meta_cols].copy()
    export_df.insert(0, "row_index", df.index.astype(int))
    export_df["observed_log10_pod"] = np.asarray(y_true, dtype=float)
    export_df[prediction_column_name] = np.asarray(y_pred, dtype=float)
    export_df[f"residual__{prediction_column_name}"] = (
        export_df["observed_log10_pod"] - export_df[prediction_column_name]
    )
    export_df[f"absolute_error__{prediction_column_name}"] = (
        export_df[f"residual__{prediction_column_name}"].abs()
    )

    if fold_labels is not None:
        export_df[fold_label_name] = fold_labels

    return export_df


def format_metrics_block(label: str, metrics: dict) -> str:
    return (
        f"{label}\n"
        f"RMSE: {metrics['rmse']:.3f}\n"
        f"MAE:  {metrics['mae']:.3f}\n"
        f"MdAE: {metrics['mdae']:.3f}\n"
        f"R2:   {metrics['r2']:.3f}\n"
        f"n={metrics['n_samples']:,}"
    )


def save_prediction_scatter_plot(
    y_true_train,
    y_pred_train,
    y_true_outer,
    y_pred_outer,
    train_metrics: dict,
    outer_metrics: dict,
    png_file: Path,
    pdf_file: Path,
    svg_file: Path,
):
    y_true_train_arr = np.asarray(y_true_train, dtype=float)
    y_pred_train_arr = np.asarray(y_pred_train, dtype=float)
    y_true_outer_arr = np.asarray(y_true_outer, dtype=float)
    y_pred_outer_arr = np.asarray(y_pred_outer, dtype=float)

    all_values = np.concatenate([
        y_true_train_arr,
        y_pred_train_arr,
        y_true_outer_arr,
        y_pred_outer_arr,
    ])
    value_min = float(np.min(all_values))
    value_max = float(np.max(all_values))
    span = value_max - value_min
    pad = 0.05 * span if span > 0 else 0.5

    plot_min = value_min - pad
    plot_max = value_max + pad

    fig, ax = plt.subplots(figsize=PLOT_FIGSIZE)

    ax.scatter(
        y_pred_train_arr,
        y_true_train_arr,
        s=PLOT_MARKER_SIZE,
        c=PLOT_TRAIN_COLOR,
        alpha=PLOT_TRAIN_ALPHA,
        edgecolors="none",
        label="Training data",
        zorder=2,
    )

    ax.scatter(
        y_pred_outer_arr,
        y_true_outer_arr,
        s=PLOT_MARKER_SIZE,
        c=PLOT_OUTER_COLOR,
        alpha=PLOT_OUTER_ALPHA,
        edgecolors="none",
        label="Test data (nested CV outer)",
        zorder=3,
    )

    ax.plot(
        [plot_min, plot_max],
        [plot_min, plot_max],
        linestyle=":",
        linewidth=1.8,
        color="gray",
        zorder=1,
    )

    ax.set_xlim(plot_min, plot_max)
    ax.set_ylim(plot_min, plot_max)
    ax.set_xlabel(PLOT_XLABEL, fontsize=17)
    ax.set_ylabel(PLOT_YLABEL, fontsize=17)
    ax.set_title(PLOT_TITLE, fontsize=22, fontweight="bold")

    ax.grid(True, linestyle="-", alpha=0.25)
    ax.tick_params(axis="both", labelsize=13, width=1.0, length=6)

    train_text = format_metrics_block("Training data", train_metrics)
    outer_text = format_metrics_block("Test data (nested CV outer)", outer_metrics)

    ax.text(
        0.03,
        0.97,
        train_text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=12,
        color="#0d8d7a",
        family="monospace",
    )

    ax.text(
        0.97,
        0.18,
        outer_text,
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=12,
        color="#2238db",
        family="monospace",
    )

    plt.tight_layout()
    fig.savefig(png_file, dpi=PLOT_DPI, bbox_inches="tight")
    fig.savefig(pdf_file, dpi=PLOT_DPI, bbox_inches="tight")
    fig.savefig(svg_file, bbox_inches="tight")
    plt.close(fig)


def summarize_metric_table(metrics_df: pd.DataFrame) -> dict:
    return {
        "mean_rmse": float(metrics_df["rmse"].mean()),
        "std_rmse": float(metrics_df["rmse"].std(ddof=0)),
        "mean_mae": float(metrics_df["mae"].mean()),
        "std_mae": float(metrics_df["mae"].std(ddof=0)),
        "mean_mdae": float(metrics_df["mdae"].mean()),
        "std_mdae": float(metrics_df["mdae"].std(ddof=0)),
        "mean_r2": float(metrics_df["r2"].mean()),
        "std_r2": float(metrics_df["r2"].std(ddof=0)),
        "mean_mean_error": float(metrics_df["mean_error"].mean()),
        "std_mean_error": float(metrics_df["mean_error"].std(ddof=0)),
    }


def most_common_by_first_seen(values):
    counter = Counter(values)
    best_count = max(counter.values())
    for value in values:
        if counter[value] == best_count:
            return value
    return values[0]


def derive_stable_final_params(best_params_rows: list[dict]) -> tuple[dict, dict]:
    categorical_fields = ["top_k", "max_depth", "min_impurity_decrease"]
    integer_fields = ["n_estimators", "min_samples_leaf"]
    float_fields = ["max_features", "max_samples"]

    stability_summary = {}
    stable_params = {}

    for field in categorical_fields:
        values = [row[field] for row in best_params_rows]
        mode_value = most_common_by_first_seen(values)
        stable_params[field] = mode_value
        stability_summary[field] = {
            "selection_rule": "mode",
            "stable_value": serialize_value(mode_value),
            "value_counts": {
                str(k): int(v) for k, v in Counter(values).items()
            },
        }

    for field in integer_fields:
        values = [int(row[field]) for row in best_params_rows]
        median_value = int(round(float(np.median(values))))
        stable_params[field] = median_value
        stability_summary[field] = {
            "selection_rule": "median_rounded_to_int",
            "stable_value": int(median_value),
            "min": int(np.min(values)),
            "median": float(np.median(values)),
            "max": int(np.max(values)),
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=0)),
        }

    for field in float_fields:
        values = [float(row[field]) for row in best_params_rows]
        median_value = float(np.median(values))
        stable_params[field] = median_value
        stability_summary[field] = {
            "selection_rule": "median",
            "stable_value": float(median_value),
            "min": float(np.min(values)),
            "median": float(np.median(values)),
            "max": float(np.max(values)),
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=0)),
        }

    stable_params.update({
        "bootstrap": BOOTSTRAP,
        "zero_ratio_threshold": ZERO_RATIO_THRESHOLD,
        "binary_impute_strategy": BINARY_IMPUTE_STRATEGY,
        "continuous_impute_strategy": CONTINUOUS_IMPUTE_STRATEGY,
        "random_state": MODEL_RANDOM_STATE,
        "n_jobs_rf": N_JOBS_RF,
        "top_k_label": "all" if stable_params["top_k"] is None else str(stable_params["top_k"]),
    })

    return stable_params, stability_summary


def compute_boundary_hit_summary(best_params_rows: list[dict], top_k_candidates: list):
    def approx_equal(a, b, tol=1e-12):
        return abs(float(a) - float(b)) <= tol

    summary = {
        "top_k": {
            "low_edge_value": serialize_value(top_k_candidates[0]) if top_k_candidates else None,
            "high_edge_value": serialize_value(top_k_candidates[-1]) if top_k_candidates else None,
            "n_low_edge": 0,
            "n_high_edge": 0,
        },
        "n_estimators": {
            "low_edge_value": SEARCH_N_ESTIMATORS_LOW,
            "high_edge_value": SEARCH_N_ESTIMATORS_HIGH,
            "n_low_edge": 0,
            "n_high_edge": 0,
        },
        "max_depth": {
            "low_edge_value": serialize_value(SEARCH_MAX_DEPTH_VALUES[0]),
            "high_edge_value": serialize_value(SEARCH_MAX_DEPTH_VALUES[-1]),
            "n_low_edge": 0,
            "n_high_edge": 0,
        },
        "max_features": {
            "low_edge_value": SEARCH_MAX_FEATURES_LOW,
            "high_edge_value": SEARCH_MAX_FEATURES_HIGH,
            "n_low_edge": 0,
            "n_high_edge": 0,
        },
        "min_impurity_decrease": {
            "low_edge_value": SEARCH_MIN_IMPURITY_DECREASE_VALUES[0],
            "high_edge_value": SEARCH_MIN_IMPURITY_DECREASE_VALUES[-1],
            "n_low_edge": 0,
            "n_high_edge": 0,
        },
        "min_samples_leaf": {
            "low_edge_value": SEARCH_MIN_SAMPLES_LEAF_LOW,
            "high_edge_value": SEARCH_MIN_SAMPLES_LEAF_HIGH,
            "n_low_edge": 0,
            "n_high_edge": 0,
        },
        "max_samples": {
            "low_edge_value": SEARCH_MAX_SAMPLES_LOW,
            "high_edge_value": SEARCH_MAX_SAMPLES_HIGH,
            "n_low_edge": 0,
            "n_high_edge": 0,
        },
    }

    for row in best_params_rows:
        if top_k_candidates:
            if row["top_k"] == top_k_candidates[0]:
                summary["top_k"]["n_low_edge"] += 1
            if row["top_k"] == top_k_candidates[-1]:
                summary["top_k"]["n_high_edge"] += 1

        if int(row["n_estimators"]) == SEARCH_N_ESTIMATORS_LOW:
            summary["n_estimators"]["n_low_edge"] += 1
        if int(row["n_estimators"]) == SEARCH_N_ESTIMATORS_HIGH:
            summary["n_estimators"]["n_high_edge"] += 1

        if row["max_depth"] == SEARCH_MAX_DEPTH_VALUES[0]:
            summary["max_depth"]["n_low_edge"] += 1
        if row["max_depth"] == SEARCH_MAX_DEPTH_VALUES[-1]:
            summary["max_depth"]["n_high_edge"] += 1

        if approx_equal(row["max_features"], SEARCH_MAX_FEATURES_LOW):
            summary["max_features"]["n_low_edge"] += 1
        if approx_equal(row["max_features"], SEARCH_MAX_FEATURES_HIGH):
            summary["max_features"]["n_high_edge"] += 1

        if row["min_impurity_decrease"] == SEARCH_MIN_IMPURITY_DECREASE_VALUES[0]:
            summary["min_impurity_decrease"]["n_low_edge"] += 1
        if row["min_impurity_decrease"] == SEARCH_MIN_IMPURITY_DECREASE_VALUES[-1]:
            summary["min_impurity_decrease"]["n_high_edge"] += 1

        if int(row["min_samples_leaf"]) == SEARCH_MIN_SAMPLES_LEAF_LOW:
            summary["min_samples_leaf"]["n_low_edge"] += 1
        if int(row["min_samples_leaf"]) == SEARCH_MIN_SAMPLES_LEAF_HIGH:
            summary["min_samples_leaf"]["n_high_edge"] += 1

        if approx_equal(row["max_samples"], SEARCH_MAX_SAMPLES_LOW):
            summary["max_samples"]["n_low_edge"] += 1
        if approx_equal(row["max_samples"], SEARCH_MAX_SAMPLES_HIGH):
            summary["max_samples"]["n_high_edge"] += 1

    return summary


# =========================================================
# Nested CV loader
# =========================================================
def load_nested_cv_splits(nested_cv_indices_file: Path, n_rows: int):
    with open(nested_cv_indices_file, "r", encoding="utf-8") as f:
        nested_cv = json.load(f)

    outer_fold_names = sorted(nested_cv.keys(), key=lambda x: int(x.split("_")[-1]))
    outer_splits = []
    all_outer_test = []

    for outer_fold_name in outer_fold_names:
        fold = nested_cv[outer_fold_name]

        if "outer_train_idx" not in fold or "outer_test_idx" not in fold or "inner_folds" not in fold:
            raise ValueError(f"{outer_fold_name}: missing outer_train_idx / outer_test_idx / inner_folds")

        outer_train_idx = np.asarray(fold["outer_train_idx"], dtype=int)
        outer_test_idx = np.asarray(fold["outer_test_idx"], dtype=int)

        if len(outer_train_idx) == 0 or len(outer_test_idx) == 0:
            raise ValueError(f"{outer_fold_name}: empty outer_train_idx or outer_test_idx")

        if outer_train_idx.min() < 0 or outer_test_idx.min() < 0:
            raise ValueError(f"{outer_fold_name}: negative indices found")

        if outer_train_idx.max() >= n_rows or outer_test_idx.max() >= n_rows:
            raise ValueError(f"{outer_fold_name}: indices exceed dataset row count {n_rows}")

        overlap = np.intersect1d(outer_train_idx, outer_test_idx)
        if len(overlap) > 0:
            raise ValueError(f"{outer_fold_name}: outer train/test overlap found ({len(overlap)} rows)")

        outer_train_set = set(outer_train_idx.tolist())
        inner_folds = fold["inner_folds"]
        inner_fold_names = sorted(inner_folds.keys(), key=lambda x: int(x.split("_")[-1]))
        local_inner_splits = []

        global_to_local = {int(global_idx): pos for pos, global_idx in enumerate(outer_train_idx.tolist())}
        seen_inner_valid = []

        for inner_fold_name in inner_fold_names:
            inner_fold = inner_folds[inner_fold_name]

            if "train_idx" not in inner_fold or "valid_idx" not in inner_fold:
                raise ValueError(f"{outer_fold_name}/{inner_fold_name}: missing train_idx or valid_idx")

            inner_train_global = np.asarray(inner_fold["train_idx"], dtype=int)
            inner_valid_global = np.asarray(inner_fold["valid_idx"], dtype=int)

            if len(inner_train_global) == 0 or len(inner_valid_global) == 0:
                raise ValueError(f"{outer_fold_name}/{inner_fold_name}: empty train_idx or valid_idx")

            if not set(inner_train_global.tolist()).issubset(outer_train_set):
                raise ValueError(f"{outer_fold_name}/{inner_fold_name}: inner train has rows outside outer train")

            if not set(inner_valid_global.tolist()).issubset(outer_train_set):
                raise ValueError(f"{outer_fold_name}/{inner_fold_name}: inner valid has rows outside outer train")

            if len(np.intersect1d(inner_train_global, outer_test_idx)) > 0:
                raise ValueError(f"{outer_fold_name}/{inner_fold_name}: inner train touches outer test")

            if len(np.intersect1d(inner_valid_global, outer_test_idx)) > 0:
                raise ValueError(f"{outer_fold_name}/{inner_fold_name}: inner valid touches outer test")

            inner_overlap = np.intersect1d(inner_train_global, inner_valid_global)
            if len(inner_overlap) > 0:
                raise ValueError(f"{outer_fold_name}/{inner_fold_name}: inner train/valid overlap found")

            inner_train_local = np.asarray([global_to_local[int(idx)] for idx in inner_train_global], dtype=int)
            inner_valid_local = np.asarray([global_to_local[int(idx)] for idx in inner_valid_global], dtype=int)

            local_inner_splits.append((inner_train_local, inner_valid_local))
            seen_inner_valid.extend(inner_valid_global.tolist())

        if sorted(seen_inner_valid) != sorted(outer_train_idx.tolist()):
            raise ValueError(f"{outer_fold_name}: inner valid folds do not cover outer train exactly once")

        outer_splits.append({
            "outer_fold_name": outer_fold_name,
            "outer_train_idx": outer_train_idx,
            "outer_test_idx": outer_test_idx,
            "inner_local_splits": local_inner_splits,
            "inner_fold_names": inner_fold_names,
        })
        all_outer_test.extend(outer_test_idx.tolist())

    if sorted(all_outer_test) != list(range(n_rows)):
        raise ValueError("Outer test indices do not cover all rows exactly once")

    return outer_splits, outer_fold_names


# =========================================================
# Model
# =========================================================
class TypedZeroFilteredTopKRFRegressor(BaseEstimator, RegressorMixin):
    def __init__(
        self,
        zero_ratio_threshold=0.995,
        top_k=None,
        n_estimators=700,
        max_depth=40,
        max_features=0.14,
        min_impurity_decrease=1e-6,
        min_samples_leaf=2,
        max_samples=0.99,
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
# Main
# =========================================================
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    total_start_time = time.perf_counter()

    log("RF nested CV training started")
    log(f"Input file: {INPUT_FILE}")
    log(f"Nested CV indices file: {NESTED_CV_INDICES_FILE}")
    log(f"Output dir: {OUTPUT_DIR}")

    df = pd.read_csv(INPUT_FILE)

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found.")

    validate_compound_keys(df, COMPOUND_KEY_COLUMNS)

    feature_columns = [c for c in df.columns if c not in EXCLUDE_COLUMNS]
    if not feature_columns:
        raise ValueError("No feature columns found after excluding metadata/target columns.")

    X = df[feature_columns].copy()
    y = df[TARGET_COLUMN].copy()

    outer_splits, outer_fold_names = load_nested_cv_splits(NESTED_CV_INDICES_FILE, n_rows=len(df))

    search_space, top_k_candidates, estimated_usable_feature_count = build_search_space_full_data(
        X=X,
        feature_columns=feature_columns,
    )

    log(f"Loaded dataset with {len(df)} compounds")
    log(f"Initial feature count: {len(feature_columns)}")
    log(f"Estimated usable features after preprocessing: {estimated_usable_feature_count}")
    log(f"Number of outer folds: {len(outer_splits)}")
    log(f"Search parameters: {list(search_space.keys())}")
    log(f"BayesSearchCV n_iter: {N_BAYES_ITER}")

    if "top_k" in search_space:
        log(f"Top-k candidates: {['all' if k is None else k for k in top_k_candidates]}")
    else:
        log("Top-k disabled because usable feature count does not exceed trigger threshold or candidate count is insufficient")

    estimator = TypedZeroFilteredTopKRFRegressor(
        zero_ratio_threshold=ZERO_RATIO_THRESHOLD,
        top_k=400,
        n_estimators=700,
        max_depth=40,
        max_features=0.14,
        min_impurity_decrease=1e-6,
        min_samples_leaf=2,
        max_samples=0.99,
        binary_impute_strategy=BINARY_IMPUTE_STRATEGY,
        continuous_impute_strategy=CONTINUOUS_IMPUTE_STRATEGY,
        random_state=MODEL_RANDOM_STATE,
        n_jobs=N_JOBS_RF,
        bootstrap=BOOTSTRAP,
    )

    y_outer_pred = np.full(shape=len(X), fill_value=np.nan, dtype=float)
    outer_fold_labels = np.full(shape=len(X), fill_value="", dtype=object)
    outer_fold_metrics_rows = []
    outer_fold_best_params_rows = []
    outer_fold_best_scores_rows = []
    outer_fold_sizes = {}

    for outer_split in outer_splits:
        outer_fold_name = outer_split["outer_fold_name"]
        outer_train_idx = outer_split["outer_train_idx"]
        outer_test_idx = outer_split["outer_test_idx"]
        inner_local_splits = outer_split["inner_local_splits"]

        log(f"Running nested CV for {outer_fold_name}")

        X_outer_train = X.iloc[outer_train_idx].copy()
        y_outer_train = y.iloc[outer_train_idx].copy()
        X_outer_test = X.iloc[outer_test_idx].copy()
        y_outer_test = y.iloc[outer_test_idx].copy()

        outer_fold_sizes[outer_fold_name] = {
            "n_train": int(len(outer_train_idx)),
            "n_test": int(len(outer_test_idx)),
        }

        search = BayesSearchCV(
            estimator=estimator,
            search_spaces=search_space,
            n_iter=N_BAYES_ITER,
            scoring=SCORING,
            cv=inner_local_splits,
            n_jobs=1,
            refit=True,
            random_state=MODEL_RANDOM_STATE,
            return_train_score=False,
            error_score="raise",
        )

        search.fit(X_outer_train, y_outer_train)

        outer_test_pred = search.best_estimator_.predict(X_outer_test)
        y_outer_pred[outer_test_idx] = outer_test_pred
        outer_fold_labels[outer_test_idx] = outer_fold_name

        fold_metrics = compute_regression_metrics(y_outer_test, outer_test_pred)
        outer_fold_metrics_rows.append({
            "outer_fold": outer_fold_name,
            "n_train": int(len(outer_train_idx)),
            "n_test": int(len(outer_test_idx)),
            "rmse": fold_metrics["rmse"],
            "mae": fold_metrics["mae"],
            "mdae": fold_metrics["mdae"],
            "r2": fold_metrics["r2"],
            "mean_error": fold_metrics["mean_error"],
        })

        best_top_k = normalize_top_k(search.best_params_.get("top_k"))
        best_params_row = {
            "outer_fold": outer_fold_name,
            "top_k": best_top_k,
            "n_estimators": int(search.best_params_["n_estimators"]),
            "max_depth": to_python_scalar(search.best_params_["max_depth"]),
            "max_features": float(search.best_params_["max_features"]),
            "min_impurity_decrease": float(search.best_params_["min_impurity_decrease"]),
            "min_samples_leaf": int(search.best_params_["min_samples_leaf"]),
            "max_samples": float(search.best_params_["max_samples"]),
            "bootstrap": BOOTSTRAP,
            "zero_ratio_threshold": ZERO_RATIO_THRESHOLD,
            "binary_impute_strategy": BINARY_IMPUTE_STRATEGY,
            "continuous_impute_strategy": CONTINUOUS_IMPUTE_STRATEGY,
            "random_state": MODEL_RANDOM_STATE,
            "n_jobs_rf": N_JOBS_RF,
        }
        outer_fold_best_params_rows.append(best_params_row)

        outer_fold_best_scores_rows.append({
            "outer_fold": outer_fold_name,
            "scoring": SCORING,
            "best_score_raw": float(search.best_score_),
            "best_cv_mae_unweighted_fold_mean": float(-search.best_score_),
        })

    if np.isnan(y_outer_pred).any():
        missing_count = int(np.isnan(y_outer_pred).sum())
        raise ValueError(f"Outer prediction contains {missing_count} missing rows. Check nested CV indices.")

    if np.any(outer_fold_labels == ""):
        missing_count = int(np.sum(outer_fold_labels == ""))
        raise ValueError(f"Outer fold labels contain {missing_count} missing rows. Check nested CV indices.")

    outer_metrics_df = pd.DataFrame(outer_fold_metrics_rows)
    outer_best_params_df = pd.DataFrame(outer_fold_best_params_rows)
    outer_best_scores_df = pd.DataFrame(outer_fold_best_scores_rows)

    pooled_outer_metrics = compute_regression_metrics(y, y_outer_pred)
    outer_fold_metrics_summary = summarize_metric_table(outer_metrics_df)
    stable_final_params, parameter_stability_summary = derive_stable_final_params(outer_fold_best_params_rows)
    boundary_hit_summary = compute_boundary_hit_summary(outer_fold_best_params_rows, top_k_candidates)

    log("Refitting final model on full labeled dataset using stable parameters")
    final_model = build_estimator_from_params(stable_final_params)
    final_model.fit(X, y)

    y_train_pred = final_model.predict(X)
    training_full_refit_metrics = compute_regression_metrics(y, y_train_pred)

    nested_predictions_file = OUTPUT_DIR / "rf_nested_predictions.csv"
    nested_summary_file = OUTPUT_DIR / "rf_nested_summary.json"
    final_model_file = OUTPUT_DIR / "rf_final_model.joblib"
    final_model_metadata_file = OUTPUT_DIR / "rf_final_model_metadata.json"
    final_feature_importance_file = OUTPUT_DIR / "rf_final_feature_importance.csv"
    plot_png_file = OUTPUT_DIR / "rf_nested_predicted_vs_observed.png"
    plot_pdf_file = OUTPUT_DIR / "rf_nested_predicted_vs_observed.pdf"
    plot_svg_file = OUTPUT_DIR / "rf_nested_predicted_vs_observed.svg"

    nested_outer_predictions_df = build_prediction_export_df(
        df=df,
        y_true=y,
        y_pred=y_outer_pred,
        prediction_column_name="predicted_outer_cv",
        fold_labels=outer_fold_labels,
        fold_label_name="outer_fold",
    )

    train_predictions_df = build_prediction_export_df(
        df=df,
        y_true=y,
        y_pred=y_train_pred,
        prediction_column_name="predicted_train_full_refit",
        fold_labels=None,
    )

    nested_predictions_df = nested_outer_predictions_df.merge(
        train_predictions_df[
            [
                "row_index",
                "predicted_train_full_refit",
                "residual__predicted_train_full_refit",
                "absolute_error__predicted_train_full_refit",
            ]
        ],
        on="row_index",
        how="left",
    )
    nested_predictions_df.to_csv(nested_predictions_file, index=False)

    feature_importance_df = pd.DataFrame({
        "feature": final_model.selected_feature_names_,
        "feature_type": final_model.selected_feature_types_,
        "importance": final_model.feature_importances_,
    }).sort_values("importance", ascending=False)
    feature_importance_df.to_csv(final_feature_importance_file, index=False)

    joblib.dump(final_model, final_model_file)

    final_feature_importances_payload = [
        {
            "feature": feature,
            "feature_type": feature_type,
            "importance": float(importance),
        }
        for feature, feature_type, importance in zip(
            final_model.selected_feature_names_,
            final_model.selected_feature_types_,
            final_model.feature_importances_,
        )
    ]

    final_model_metadata = {
        "dataset_name": INPUT_FILE.stem,
        "input_file": str(INPUT_FILE),
        "nested_cv_indices_file": str(NESTED_CV_INDICES_FILE),
        "target_column": TARGET_COLUMN,
        "exclude_columns": EXCLUDE_COLUMNS,
        "meta_columns": META_COLUMNS,
        "compound_key_columns": COMPOUND_KEY_COLUMNS,
        "n_samples": int(len(df)),
        "n_input_features": int(len(feature_columns)),
        "feature_columns": feature_columns,
        "stable_final_params": {
            k: serialize_value(v) for k, v in stable_final_params.items()
        },
        "final_model_feature_counts": {
            "n_features_before_filter": int(final_model.n_features_before_filter_),
            "n_features_after_zero_filter": int(final_model.n_features_after_zero_filter_),
            "n_features_after_all_nan_drop": int(final_model.n_features_after_all_nan_drop_),
            "n_binary_features_after_filter": int(final_model.n_binary_features_after_filter_),
            "n_continuous_features_after_filter": int(final_model.n_continuous_features_after_filter_),
            "n_final_selected_features": int(final_model.n_features_after_selection_),
        },
        "preprocessing_summary": {
            "zero_ratio_threshold": ZERO_RATIO_THRESHOLD,
            "binary_impute_strategy": BINARY_IMPUTE_STRATEGY,
            "continuous_impute_strategy": CONTINUOUS_IMPUTE_STRATEGY,
            "top_k_trigger": TOP_K_TRIGGER,
            "top_k_values_final": [normalize_top_k(k) for k in TOP_K_VALUES_FINAL],
            "zero_filtered_out_features": final_model.zero_filtered_out_feature_names_,
            "all_nan_dropped_features": final_model.all_nan_dropped_feature_names_,
        },
        "selected_feature_names": final_model.selected_feature_names_,
        "selected_feature_types": final_model.selected_feature_types_,
        "final_feature_importances": final_feature_importances_payload,
        "training_full_refit_metrics": training_full_refit_metrics,
        "output_files": {
            "final_model_file": str(final_model_file),
            "final_feature_importance_file": str(final_feature_importance_file),
            "nested_predictions_file": str(nested_predictions_file),
        },
    }

    with open(final_model_metadata_file, "w", encoding="utf-8") as f:
        json.dump(final_model_metadata, f, indent=2, ensure_ascii=False)

    total_elapsed_sec = time.perf_counter() - total_start_time

    nested_summary = {
        "dataset_name": INPUT_FILE.stem,
        "input_file": str(INPUT_FILE),
        "nested_cv_indices_file": str(NESTED_CV_INDICES_FILE),
        "output_dir": str(OUTPUT_DIR),
        "target_column": TARGET_COLUMN,
        "n_samples": int(len(df)),
        "n_input_features": int(len(feature_columns)),
        "estimated_usable_feature_count_before_search": int(estimated_usable_feature_count),
        "outer_fold_names": outer_fold_names,
        "outer_fold_sizes": outer_fold_sizes,
        "scoring": SCORING,
        "n_iter": int(N_BAYES_ITER),
        "search_space": {
            "top_k": [normalize_top_k(k) for k in top_k_candidates],
            "n_estimators": {
                "type": "Integer",
                "low": SEARCH_N_ESTIMATORS_LOW,
                "high": SEARCH_N_ESTIMATORS_HIGH,
            },
            "max_depth": SEARCH_MAX_DEPTH_VALUES,
            "max_features": {
                "type": "Real",
                "low": SEARCH_MAX_FEATURES_LOW,
                "high": SEARCH_MAX_FEATURES_HIGH,
                "prior": "uniform",
            },
            "min_impurity_decrease": SEARCH_MIN_IMPURITY_DECREASE_VALUES,
            "min_samples_leaf": {
                "type": "Integer",
                "low": SEARCH_MIN_SAMPLES_LEAF_LOW,
                "high": SEARCH_MIN_SAMPLES_LEAF_HIGH,
            },
            "max_samples": {
                "type": "Real",
                "low": SEARCH_MAX_SAMPLES_LOW,
                "high": SEARCH_MAX_SAMPLES_HIGH,
                "prior": "uniform",
            },
        },
        "pooled_outer_cv_metrics": pooled_outer_metrics,
        "outer_fold_metrics": outer_metrics_df.to_dict(orient="records"),
        "outer_fold_metrics_summary": outer_fold_metrics_summary,
        "outer_fold_best_params": [
            {k: serialize_value(v) for k, v in row.items()}
            for row in outer_fold_best_params_rows
        ],
        "outer_fold_best_scores": outer_best_scores_df.to_dict(orient="records"),
        "parameter_stability_summary": parameter_stability_summary,
        "boundary_hit_summary": boundary_hit_summary,
        "final_stable_params": {
            k: serialize_value(v) for k, v in stable_final_params.items()
        },
        "training_full_refit_metrics": training_full_refit_metrics,
        "methodological_note": (
            "Pooled outer CV metrics are the primary model performance estimates for reporting, "
            "because each sample is predicted once as an outer-test sample after hyperparameter "
            "selection within the corresponding inner CV only. Training_full_refit_metrics are "
            "apparent fit metrics from a model refit on all labeled samples and should be used "
            "only as an overfitting reference, not as generalization performance."
        ),
        "runtime_seconds": float(total_elapsed_sec),
        "runtime_minutes": float(total_elapsed_sec / 60.0),
        "output_files": {
            "nested_summary_file": str(nested_summary_file),
            "nested_predictions_file": str(nested_predictions_file),
            "final_model_file": str(final_model_file),
            "final_model_metadata_file": str(final_model_metadata_file),
            "final_feature_importance_file": str(final_feature_importance_file),
            "plot_png_file": str(plot_png_file),
            "plot_pdf_file": str(plot_pdf_file),
            "plot_svg_file": str(plot_svg_file),
        },
    }

    with open(nested_summary_file, "w", encoding="utf-8") as f:
        json.dump(nested_summary, f, indent=2, ensure_ascii=False)

    log("Saving nested predicted-vs-observed scatter plot")
    save_prediction_scatter_plot(
        y_true_train=y,
        y_pred_train=y_train_pred,
        y_true_outer=y,
        y_pred_outer=y_outer_pred,
        train_metrics=training_full_refit_metrics,
        outer_metrics=pooled_outer_metrics,
        png_file=plot_png_file,
        pdf_file=plot_pdf_file,
        svg_file=plot_svg_file,
    )

    log(f"Pooled outer CV MAE: {pooled_outer_metrics['mae']:.6f}")
    log(f"Pooled outer CV RMSE: {pooled_outer_metrics['rmse']:.6f}")
    log(f"Training RMSE: {training_full_refit_metrics['rmse']:.6f}")
    log(f"Final selected features: {final_model.n_features_after_selection_}")
    log(f"Finished in {total_elapsed_sec / 60.0:.2f} minutes")


if __name__ == "__main__":
    main()