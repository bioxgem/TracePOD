from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, median_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler


PREDICTION_COLUMNS = [
    "fold",
    "row_index",
    "casrn",
    "dtxsid",
    "name",
    "y_true_log10_pod",
    "y_pred_log10_pod",
    "residual",
    "abs_error",
]


def log(message: str) -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now}] {message}", flush=True)


def build_common_arg_parser(
    *,
    description: str,
    default_input_file: Path,
    default_outer_cv_file: Path,
    default_output_dir: Path,
    default_target_column: str,
    default_zero_ratio_threshold: float,
    default_n_inner_splits: int,
    default_inner_random_state: int,
    default_model_random_state: int,
    default_scoring: str,
    default_binary_impute_strategy: str,
    default_continuous_impute_strategy: str,
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--input-file", type=Path, default=default_input_file)
    parser.add_argument("--outer-cv-file", type=Path, default=default_outer_cv_file)
    parser.add_argument("--output-dir", type=Path, default=default_output_dir)
    parser.add_argument("--target-column", type=str, default=default_target_column)
    parser.add_argument("--zero-ratio-threshold", type=float, default=default_zero_ratio_threshold)
    parser.add_argument("--n-inner-splits", type=int, default=default_n_inner_splits)
    parser.add_argument("--inner-random-state", type=int, default=default_inner_random_state)
    parser.add_argument("--model-random-state", type=int, default=default_model_random_state)
    parser.add_argument("--scoring", type=str, default=default_scoring)
    parser.add_argument("--binary-impute-strategy", type=str, default=default_binary_impute_strategy)
    parser.add_argument("--continuous-impute-strategy", type=str, default=default_continuous_impute_strategy)
    return parser


def make_pod_strata(y: pd.Series, n_bins: int = 5) -> pd.Series:
    values = pd.Series(y).copy()

    if values.isna().any():
        raise ValueError("Target contains NaN values.")

    q = min(n_bins, values.nunique())
    if q < 2:
        return pd.Series(np.zeros(len(values), dtype=int), index=values.index)

    strata = pd.qcut(values, q=q, labels=False, duplicates="drop")
    return strata.astype(int)


def build_optional_stratify_labels(y, n_bins: int = 5, test_size: Optional[float] = None) -> Optional[np.ndarray]:
    strata = make_pod_strata(pd.Series(y), n_bins=n_bins)
    counts = strata.value_counts()
    if strata.nunique() < 2 or (counts < 2).any():
        return None
    if test_size is not None:
        n_samples = len(strata)
        if isinstance(test_size, float):
            n_test = int(np.ceil(n_samples * test_size))
        else:
            n_test = int(test_size)
        n_train = n_samples - n_test
        if n_test < strata.nunique() or n_train < strata.nunique():
            return None
    return strata.to_numpy()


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


def build_prediction_dataframe(fold_name, valid_idx, y_true, y_pred, valid_df: pd.DataFrame) -> pd.DataFrame:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    pred_df = pd.DataFrame({
        "fold": fold_name,
        "row_index": list(valid_idx),
        "y_true_log10_pod": y_true,
        "y_pred_log10_pod": y_pred,
        "residual": y_pred - y_true,
        "abs_error": np.abs(y_pred - y_true),
    })

    for col in ["casrn", "dtxsid", "name"]:
        pred_df[col] = valid_df[col].values if col in valid_df.columns else ""

    pred_df = pred_df[
        [
            "fold",
            "row_index",
            "casrn",
            "dtxsid",
            "name",
            "y_true_log10_pod",
            "y_pred_log10_pod",
            "residual",
            "abs_error",
        ]
    ]
    return pred_df


def build_summary_metrics(metrics_df: pd.DataFrame, total_elapsed_sec: float) -> dict:
    return {
        "MAE_mean": float(metrics_df["MAE"].mean()),
        "MAE_std": float(metrics_df["MAE"].std(ddof=1)),
        "MdAE_mean": float(metrics_df["MdAE"].mean()),
        "MdAE_std": float(metrics_df["MdAE"].std(ddof=1)),
        "RMSE_mean": float(metrics_df["RMSE"].mean()),
        "RMSE_std": float(metrics_df["RMSE"].std(ddof=1)),
        "R2_mean": float(metrics_df["R2"].mean()),
        "R2_std": float(metrics_df["R2"].std(ddof=1)),
        "n_folds": int(len(metrics_df)),
        "total_runtime_seconds": float(total_elapsed_sec),
        "total_runtime_minutes": float(total_elapsed_sec / 60.0),
    }


def write_json(path: Path, data: dict | list) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_dataset_and_cv(input_file: Path, outer_cv_file: Path, target_column: str, exclude_columns: list[str]):
    df = pd.read_csv(input_file)
    with open(outer_cv_file, "r", encoding="utf-8") as f:
        outer_cv = json.load(f)

    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in input file.")

    feature_columns = [c for c in df.columns if c not in exclude_columns]
    if not feature_columns:
        raise ValueError("No feature columns found after excluding metadata/target columns.")

    return df, outer_cv, feature_columns


def write_common_fold_outputs(
    *,
    fold_dir: Path,
    pred_df: pd.DataFrame,
    zero_ratio_df: pd.DataFrame,
    best_params_record: dict,
    metrics: dict,
    selected_features: list[str],
    extra_frames: Optional[dict[str, pd.DataFrame]] = None,
) -> None:
    fold_dir.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(fold_dir / "validation_predictions.csv", index=False)
    zero_ratio_df.to_csv(fold_dir / "filtered_features_zero_ratio.csv", index=False)
    write_json(fold_dir / "best_params.json", best_params_record)
    write_json(fold_dir / "metrics.json", metrics)
    write_json(fold_dir / "selected_features.json", selected_features)

    if extra_frames:
        for filename, frame in extra_frames.items():
            frame.to_csv(fold_dir / filename, index=False)


def write_common_run_outputs(
    *,
    output_dir: Path,
    metrics_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
    all_best_params: list[dict],
    summary_metrics: dict,
    run_config: dict,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(output_dir / "outer_fold_metrics.csv", index=False)
    predictions_df.to_csv(output_dir / "all_validation_predictions.csv", index=False)
    write_json(output_dir / "all_best_params.json", all_best_params)
    write_json(output_dir / "summary_metrics.json", summary_metrics)
    write_json(output_dir / "run_config.json", run_config)


class TypedFeaturePreprocessorMixin:
    def _to_dataframe(self, X):
        if isinstance(X, pd.DataFrame):
            return X.copy()

        X_array = np.asarray(X)
        if hasattr(self, "original_feature_names_") and len(self.original_feature_names_) == X_array.shape[1]:
            columns = self.original_feature_names_
        else:
            columns = [f"feature_{i}" for i in range(X_array.shape[1])]
        return pd.DataFrame(X_array, columns=columns)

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
        selected_feature_names = []

        if self.binary_feature_names_:
            self.binary_imputer_ = SimpleImputer(strategy=self.binary_impute_strategy)
            X_binary = self.binary_imputer_.fit_transform(X_non_empty[self.binary_feature_names_])
            blocks.append(X_binary)
            selected_feature_names.extend(self.binary_feature_names_)
        else:
            self.binary_imputer_ = None

        if self.continuous_feature_names_:
            self.continuous_imputer_ = SimpleImputer(strategy=self.continuous_impute_strategy)
            X_continuous = self.continuous_imputer_.fit_transform(X_non_empty[self.continuous_feature_names_])
            blocks.append(X_continuous)
            selected_feature_names.extend(self.continuous_feature_names_)
        else:
            self.continuous_imputer_ = None

        if not blocks:
            raise ValueError("No usable features left after preprocessing.")

        self.selected_feature_names_ = selected_feature_names
        self.n_features_after_zero_filter_ = int(len(self.zero_filtered_feature_names_))
        self.n_features_after_all_nan_drop_ = int(len(self.non_empty_feature_names_))

        X_processed = blocks[0] if len(blocks) == 1 else np.hstack(blocks)

        if getattr(self, "scale_features", False):
            self.scaler_ = StandardScaler()
            return self.scaler_.fit_transform(X_processed)

        self.scaler_ = None
        return X_processed

    def _transform_preprocessor(self, X_df: pd.DataFrame):
        X_num = self._coerce_numeric(X_df)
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

        X_processed = blocks[0] if len(blocks) == 1 else np.hstack(blocks)

        if getattr(self, "scale_features", False) and self.scaler_ is not None:
            return self.scaler_.transform(X_processed)

        return X_processed
