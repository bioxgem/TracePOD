from pathlib import Path

# Paths are resolved relative to the repository root so the code runs anywhere.
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"

from typing import Mapping
import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer


# =========================================================
# User config
# =========================================================
MODEL_DIR = Path(f"{DATA_ROOT}/rf_final_model/nc_4754_old_JP_nested")
MODEL_FILE = MODEL_DIR / "rf_final_model.joblib"
MODEL_METADATA_FILE = MODEL_DIR / "rf_final_model_metadata.json"

# The two application sets. Pick one with --set; the default is drugbank.
#
# Each set names the feature tables to merge, the committed compound list the
# merged table is checked against, the identifier columns, and where the output
# goes. The compound list is the contract: if the feature tables do not cover
# it, the run stops rather than reporting on whatever happens to be present.
#
#   key_id_cols     the columns that identify a compound and must be filled in
#                   on every row. The market tables also carry DrugBank_ID and
#                   Name, but only for the chemicals that are also in DrugBank.
#   subset_to_list  whether the tables may cover more compounds than the list.
#                   The market tables carry 126,096 rows against a list of
#                   126,034; the extras are dropped so the run covers exactly
#                   the deposited set. The DrugBank tables must match exactly.
SETS = {
    "drugbank": {
        "input_files": {
            "old": Path(f"{DATA_ROOT}/validation_drugbank/db_feature_generate/db_2166_old.csv"),
            "brics_murcko": Path(f"{DATA_ROOT}/validation_drugbank/db_feature_generate/db_2166_brics_murcko_4754.csv"),
            "rawbits": Path(f"{DATA_ROOT}/validation_drugbank/db_feature_generate/db_2166_rawbits_4754.csv"),
        },
        "compound_list_file": REPO_ROOT / "dataset" / "drugbank_2166_info.csv",
        "compound_id_col": "DrugBank_ID",
        "id_cols": ["casrn", "DrugBank_ID", "Name", "canonical_smiles"],
        "key_id_cols": ["casrn", "DrugBank_ID", "Name", "canonical_smiles"],
        "subset_to_list": False,
        "output_dir": Path(f"{DATA_ROOT}/validation_drugbank/4754_nested_model_validation_db_2166"),
    },
    # The 126,034 chemical market inventory in dataset/marketed_126034.csv.
    # The three tables together carry all 757 features the model takes. They
    # are too large for GitHub and are archived on Zenodo; see README.md.
    "marketed": {
        "input_files": {
            "old": REPO_ROOT / "feature" / "db_market_old.csv",
            "brics_murcko": REPO_ROOT / "feature" / "marketed_126034_brics_murcko_4754.csv",
            "rawbits": REPO_ROOT / "feature" / "marketed_126034_rawbits_4754.csv",
        },
        "compound_list_file": REPO_ROOT / "dataset" / "marketed_126034.csv",
        "compound_id_col": "casrn",
        "id_cols": ["DrugBank_ID", "Name", "db_casrn", "db_canonical_smiles",
                    "PREFERRED_NAME", "IUPAC_NAME", "casrn", "canonical_smiles"],
        "key_id_cols": ["casrn"],
        "subset_to_list": True,
        "output_dir": Path(f"{DATA_ROOT}/validation_marketed/4754_nested_model_validation_market_126034"),
    },
}

DEFAULT_SET = "drugbank"

# Bound by select_set() before main() does anything. They stay module-level
# because the rest of this file reads them as configuration, the way the
# single-set version did.
INPUT_FILES = SETS[DEFAULT_SET]["input_files"]
COMPOUND_LIST_FILE = SETS[DEFAULT_SET]["compound_list_file"]
COMPOUND_ID_COL = SETS[DEFAULT_SET]["compound_id_col"]
ID_COLS = SETS[DEFAULT_SET]["id_cols"]
KEY_ID_COLS = SETS[DEFAULT_SET]["key_id_cols"]
SUBSET_TO_LIST = SETS[DEFAULT_SET]["subset_to_list"]
OUTPUT_DIR = SETS[DEFAULT_SET]["output_dir"]
SET_NAME = DEFAULT_SET


def select_set(name: str) -> None:
    """Point the module's configuration at one of SETS."""
    global INPUT_FILES, COMPOUND_LIST_FILE, COMPOUND_ID_COL, ID_COLS
    global KEY_ID_COLS, SUBSET_TO_LIST, OUTPUT_DIR, SET_NAME
    config = SETS[name]
    INPUT_FILES = config["input_files"]
    COMPOUND_LIST_FILE = config["compound_list_file"]
    COMPOUND_ID_COL = config["compound_id_col"]
    ID_COLS = config["id_cols"]
    KEY_ID_COLS = config["key_id_cols"]
    SUBSET_TO_LIST = config["subset_to_list"]
    OUTPUT_DIR = config["output_dir"]
    SET_NAME = name

SHAP_N_JOBS = 16
SHAP_BATCH_SIZE = 256
PREDICT_N_JOBS = -1

TOP_N_BINARY_PLOT = 20
TOP_N_XLSX = 30
RANDOM_SEED = 42
EPS = 1e-12


# =========================================================
# Model class definition
# Required so joblib can load the custom estimator
# Must remain aligned with training-time behavior
# =========================================================
def compute_zero_ratio(series: pd.Series) -> float:
    s = pd.to_numeric(series, errors="coerce")
    return float((s == 0).mean())


class TypedZeroFilteredTopKRFRegressor(BaseEstimator, RegressorMixin):
    def __init__(
        self,
        zero_ratio_threshold=0.995,
        top_k=None,
        n_estimators=800,
        max_depth=40,
        max_features=0.18,
        min_impurity_decrease=1e-6,
        min_samples_leaf=2,
        max_samples=0.98,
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
# Validation / alignment helpers
# =========================================================
def validate_loaded_model(model) -> None:
    required_attrs = [
        "original_feature_names_",
        "zero_filtered_feature_names_",
        "zero_filtered_out_feature_names_",
        "non_empty_feature_names_",
        "all_nan_dropped_feature_names_",
        "binary_feature_names_",
        "continuous_feature_names_",
        "selected_feature_names_",
        "selected_feature_types_",
        "selected_idx_",
        "feature_importances_",
        "model_",
    ]
    missing_attrs = [attr for attr in required_attrs if not hasattr(model, attr)]
    if missing_attrs:
        raise TypeError(
            "Loaded model is not the expected TypedZeroFilteredTopKRFRegressor structure. "
            f"Missing attributes: {missing_attrs}"
        )


def normalize_n_jobs(value):
    if value is None:
        return None
    return int(value)


def configure_prediction_parallelism(model, n_jobs):
    if n_jobs is None:
        return None

    n_jobs = normalize_n_jobs(n_jobs)
    model.n_jobs = n_jobs

    if hasattr(model, "model_"):
        model.model_.n_jobs = n_jobs

    if hasattr(model, "selector_model_") and model.selector_model_ is not None:
        model.selector_model_.n_jobs = n_jobs

    return n_jobs


def load_training_feature_schema(model_metadata_file: Path, model):
    with open(model_metadata_file, "r", encoding="utf-8") as f:
        training_metadata = json.load(f)

    if "feature_columns" not in training_metadata:
        raise ValueError(
            f"{model_metadata_file} does not contain 'feature_columns'."
        )

    feature_columns = list(training_metadata["feature_columns"])
    model_feature_columns = list(model.original_feature_names_)

    if feature_columns != model_feature_columns:
        raise ValueError(
            "Training metadata feature_columns do not match model.original_feature_names_. "
            f"metadata count={len(feature_columns)}, model count={len(model_feature_columns)}"
        )

    metadata_selected_feature_names = training_metadata.get("selected_feature_names")
    if metadata_selected_feature_names is not None:
        if list(metadata_selected_feature_names) != list(model.selected_feature_names_):
            raise ValueError(
                "Training metadata selected_feature_names do not match model.selected_feature_names_."
            )

    return training_metadata, feature_columns


def read_feature_table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    # Only the key columns are required. A table may carry a subset of the
    # other identifier columns: the market BRICS and raw-bit tables carry four,
    # the CHECKMOL table eight.
    missing_id_cols = [c for c in KEY_ID_COLS if c not in df.columns]
    if missing_id_cols:
        raise ValueError(f"{path} is missing required ID columns: {missing_id_cols}")

    feature_cols = [c for c in df.columns if c not in ID_COLS]
    if not feature_cols:
        raise ValueError(f"{path} does not contain any feature columns.")

    # Only the key columns have to be filled in. The market tables carry
    # DrugBank_ID and Name for the 2,464 market chemicals that are also in
    # DrugBank and leave them empty for the rest, which is not an error.
    if df[KEY_ID_COLS].isna().any().any():
        raise ValueError(f"{path} contains missing values in key ID columns {KEY_ID_COLS}.")

    if df[KEY_ID_COLS].duplicated().any():
        dup_df = df.loc[df[KEY_ID_COLS].duplicated(keep=False), KEY_ID_COLS].head(10)
        raise ValueError(
            f"{path} has duplicated ID keys, cannot safely merge."
            f"\nFirst 10 duplicated keys:\n{dup_df.to_string(index=False)}"
        )

    return df


def merge_validation_tables(input_files: Mapping[str, Path]):
    merged = None
    seen_features = set()
    merge_stats = []

    for source_name, path in input_files.items():
        df = read_feature_table(path)
        feature_cols = [c for c in df.columns if c not in ID_COLS]

        duplicated_features = sorted(set(feature_cols) & seen_features)
        if duplicated_features:
            raise ValueError(
                f"{source_name} has duplicate feature columns already seen in previous files."
                f"\nFirst 30 duplicate features: {duplicated_features[:30]}"
            )

        seen_features.update(feature_cols)

        if merged is None:
            merged = df.copy()
        else:
            # Join on the key columns only. The other identifier columns are
            # attributes of the compound, not part of its identity, and
            # joining on them makes the merge fragile: a name column is the
            # obvious case, because PREFERRED_NAME in the market tables was
            # repaired for 1,099 compounds before deposit,
            # so a table generated before that repair and one generated after
            # would silently fail to match on exactly those rows and an inner
            # join would drop them. The key columns are stable identifiers.
            # The attribute columns come from the first table, so they are
            # dropped from the later ones rather than suffixed.
            carried = [c for c in ID_COLS if c not in KEY_ID_COLS]
            merged = merged.merge(
                df.drop(columns=[c for c in carried if c in df.columns]),
                on=KEY_ID_COLS,
                how="inner",
                validate="one_to_one",
            )

        merge_stats.append({
            "source": source_name,
            "path": str(path),
            "input_rows": int(len(df)),
            "feature_count": int(len(feature_cols)),
            "rows_after_merge": int(len(merged)),
        })

    if merged is None or merged.empty:
        raise ValueError("Merged validation table is empty. Check whether ID columns align across files.")

    return merged, merge_stats


def check_compound_list(merged_df: pd.DataFrame, list_file: Path, id_col: str,
                        subset_to_list: bool = False):
    """Assert that the feature tables cover the committed compound list.

    Returns (merged_df, stats). With subset_to_list the merged table may cover
    more compounds than the list, and the extras are dropped: the market
    feature matrix carries 126,096 rows against a 126,034 compound list, and
    reporting on the extra 62 would mean publishing results for a set that is
    not the deposited one. Compounds that are listed but have no features are
    an error either way.

    The list file is written with a UTF-8 BOM by the spreadsheet that produced it,
    so it is read with utf-8-sig; otherwise the first column name carries the BOM.
    """
    list_df = pd.read_csv(list_file, encoding="utf-8-sig")

    if id_col not in list_df.columns:
        raise ValueError(f"{list_file} has no '{id_col}' column.")
    if id_col not in merged_df.columns:
        raise ValueError(f"Merged feature table has no '{id_col}' column.")

    expected = list_df[id_col].astype(str).str.strip()
    if expected.duplicated().any():
        duplicates = sorted(expected[expected.duplicated()].unique())
        raise ValueError(
            f"{list_file} lists duplicate {id_col} values: {duplicates[:10]}"
        )

    expected_set = set(expected)
    present_set = set(merged_df[id_col].astype(str).str.strip())

    missing = sorted(expected_set - present_set)
    unexpected = sorted(present_set - expected_set)

    if missing or (unexpected and not subset_to_list):
        raise ValueError(
            "Feature tables do not match the committed compound list. Reporting on a "
            "different set than the one deposited here would make the results "
            "untraceable, so this is an error. "
            f"{len(missing)} listed compound(s) have no features; first 20: {missing[:20]}. "
            f"{len(unexpected)} compound(s) have features but are not listed; "
            f"first 20: {unexpected[:20]}"
        )

    dropped = 0
    if unexpected:
        keep = merged_df[id_col].astype(str).str.strip().isin(expected_set)
        dropped = int((~keep).sum())
        merged_df = merged_df.loc[keep].reset_index(drop=True)
        print(
            f"  {dropped} compound(s) had features but are not in {list_file.name}; "
            f"dropped so the run covers exactly the {len(expected_set)} listed."
        )

    return merged_df, {
        "compound_list_file": str(list_file),
        "compound_id_column": id_col,
        "compounds_listed": int(len(expected_set)),
        "compounds_with_features": int(len(merged_df)),
        "compounds_dropped_not_listed": dropped,
    }


def build_external_raw_input(merged_df: pd.DataFrame, feature_columns: list[str]):
    available_feature_columns = [c for c in merged_df.columns if c not in ID_COLS]
    missing_feature_columns = [c for c in feature_columns if c not in merged_df.columns]
    extra_features = [c for c in available_feature_columns if c not in feature_columns]

    if missing_feature_columns:
        raise ValueError(
            "Validation set is missing required train-time feature columns."
            f"\nMissing count: {len(missing_feature_columns)}"
            f"\nFirst 50 missing features: {missing_feature_columns[:50]}"
        )

    X_full_raw = merged_df.reindex(columns=feature_columns).apply(pd.to_numeric, errors="coerce")
    return X_full_raw, extra_features


# =========================================================
# SHAP helpers copied from train-set workflow
# =========================================================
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

    unique_backends = sorted(set(backends))
    shap_backend_used = ",".join(unique_backends)

    if not np.allclose(base_values, base_values[0], rtol=1e-9, atol=1e-12):
        raise ValueError(
            "Base values are not constant across samples. "
            "For RandomForestRegressor with raw TreeSHAP this is unexpected and suggests "
            "a backend/version/output mismatch."
        )

    return shap_values, base_values, shap_backend_used


def build_feature_summary(
    X_selected_df: pd.DataFrame,
    shap_values: np.ndarray,
    feature_types: list[str],
    rf_importances: np.ndarray,
) -> pd.DataFrame:
    rows = []

    for idx, feature in enumerate(X_selected_df.columns):
        values = pd.to_numeric(X_selected_df.iloc[:, idx], errors="coerce").values.astype(float)
        shap_col = np.asarray(shap_values[:, idx], dtype=float)
        feature_type = feature_types[idx]

        rows.append({
            "feature": feature,
            "feature_type": feature_type,
            "rf_importance": float(rf_importances[idx]),
            "mean_shap": float(np.mean(shap_col)),
            "mean_abs_shap": float(np.mean(np.abs(shap_col))),
            "std_shap": float(np.std(shap_col, ddof=1)) if len(shap_col) > 1 else np.nan,
            "std_abs_shap": float(np.std(np.abs(shap_col), ddof=1)) if len(shap_col) > 1 else np.nan,
            "min_shap": float(np.min(shap_col)),
            "q05_shap": float(np.quantile(shap_col, 0.05)),
            "q25_shap": float(np.quantile(shap_col, 0.25)),
            "median_shap": float(np.quantile(shap_col, 0.50)),
            "q75_shap": float(np.quantile(shap_col, 0.75)),
            "q95_shap": float(np.quantile(shap_col, 0.95)),
            "max_shap": float(np.max(shap_col)),
            "mean_feature_value": float(np.mean(values)),
            "std_feature_value": float(np.std(values, ddof=1)) if len(values) > 1 else np.nan,
            "min_feature_value": float(np.min(values)),
            "max_feature_value": float(np.max(values)),
            "n_samples": int(len(values)),
        })

    summary_df = pd.DataFrame(rows)
    summary_df = summary_df.sort_values(
        by=["mean_abs_shap", "mean_shap", "feature"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    summary_df["rank_by_mean_abs_shap"] = np.arange(1, len(summary_df) + 1)
    return summary_df


def save_global_top30_beeswarm(
    shap_values: np.ndarray,
    X_selected_df: pd.DataFrame,
    output_png: Path,
    output_pdf: Path,
):
    if X_selected_df.shape[1] == 0:
        return

    plt.figure(figsize=(10, 12))
    shap.summary_plot(
        shap_values,
        X_selected_df,
        max_display=30,
        show=False,
        plot_size=None,
    )
    plt.tight_layout()
    plt.savefig(output_png, dpi=300, bbox_inches="tight")
    plt.savefig(output_pdf, dpi=300, bbox_inches="tight")
    plt.close()


def save_all_continuous_beeswarm(
    shap_values_df: pd.DataFrame,
    feature_values_df: pd.DataFrame,
    output_png: Path,
):
    n_features = feature_values_df.shape[1]
    if n_features == 0:
        return

    height = max(8, n_features * 0.28)

    plt.figure(figsize=(10, height))
    shap.summary_plot(
        shap_values_df.values,
        feature_values_df,
        max_display=n_features,
        show=False,
        plot_size=None,
    )
    plt.tight_layout()
    plt.savefig(output_png, dpi=300, bbox_inches="tight")
    plt.close()


def save_binary_x1_boxplot(
    binary_summary_df: pd.DataFrame,
    shap_values_df: pd.DataFrame,
    feature_values_df: pd.DataFrame,
    output_png: Path,
):
    if binary_summary_df.empty:
        return

    top_df = binary_summary_df.sort_values(
        by=["binary_rank_by_mean_abs_shap_x_eq_1", "feature"],
        ascending=[True, True],
    ).head(TOP_N_BINARY_PLOT)

    features = top_df["feature"].tolist()
    rng = np.random.default_rng(RANDOM_SEED)

    data = []
    labels = []

    for feature in features:
        mask_x1 = pd.to_numeric(feature_values_df[feature], errors="coerce").values == 1
        vals = pd.to_numeric(shap_values_df.loc[mask_x1, feature], errors="coerce").values.astype(float)
        vals = vals[np.isfinite(vals)]

        if vals.size == 0:
            continue

        data.append(vals)
        labels.append(feature)

    if not data:
        return

    fig_height = max(8, len(labels) * 0.45)
    fig, ax = plt.subplots(figsize=(10, fig_height))

    positions = np.arange(1, len(labels) + 1)

    ax.boxplot(
        data,
        vert=False,
        positions=positions,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "black", "linewidth": 1.2},
        boxprops={"facecolor": "#c6dbef", "edgecolor": "#3182bd"},
        whiskerprops={"color": "#3182bd"},
        capprops={"color": "#3182bd"},
    )

    for i, vals in enumerate(data, start=1):
        jitter = rng.normal(0, 0.06, size=len(vals))
        ax.scatter(
            vals,
            np.full(len(vals), i) + jitter,
            s=12,
            alpha=0.55,
            color="#08519c",
            edgecolors="none",
        )

    ax.axvline(0.0, color="gray", linewidth=1.0, linestyle="--")
    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    ax.set_xlabel("SHAP value")
    ax.set_ylabel("Feature")
    ax.set_title("Top binary features ranked by mean(|SHAP| | x = 1)")
    ax.invert_yaxis()

    plt.tight_layout()
    plt.savefig(output_png, dpi=300, bbox_inches="tight")
    plt.close()


def build_top_sheet(
    df: pd.DataFrame,
    score_col: str,
    score_rank_col: str,
    positive: bool,
    top_n: int,
):
    if positive:
        sub_df = df[df["mean_shap_x_eq_1"] > 0].copy()
    else:
        sub_df = df[df["mean_shap_x_eq_1"] < 0].copy()

    sub_df = sub_df.sort_values(
        by=[score_col, "mean_abs_shap_x_eq_1", "feature"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    sub_df[score_rank_col] = np.arange(1, len(sub_df) + 1)

    keep_cols = [
        score_rank_col,
        "feature",
        "n_samples",
        "n_x_eq_1",
        "n_x_eq_0",
        "prevalence_x_eq_1",
        "global_mean_abs_shap",
        "global_mean_shap",
        "rf_importance",
        "mean_abs_shap_x_eq_1",
        "mean_abs_shap_x_eq_0",
        "delta_mean_abs_shap_x1_minus_x0",
        "ratio_abs_x1_over_x0",
        "mean_shap_x_eq_1",
        "mean_shap_x_eq_0",
        "median_abs_shap_x_eq_1",
        "median_abs_shap_x_eq_0",
        "q75_abs_shap_x_eq_1",
        "q90_abs_shap_x_eq_1",
        "q95_abs_shap_x_eq_1",
        "std_abs_shap_x_eq_1",
        "positive_shap_fraction_x_eq_1",
        "negative_shap_fraction_x_eq_1",
        "sign_consistency_x_eq_1",
    ]

    keep_cols = [col for col in keep_cols if col in sub_df.columns]
    return sub_df.loc[:, keep_cols].head(top_n)


def save_binary_excel_summary(binary_presence_df: pd.DataFrame, output_xlsx: Path):
    top_mean_abs_pos = build_top_sheet(
        df=binary_presence_df,
        score_col="mean_abs_shap_x_eq_1",
        score_rank_col="rank_by_mean_abs_shap_x_eq_1_within_sign",
        positive=True,
        top_n=TOP_N_XLSX,
    )

    top_mean_abs_neg = build_top_sheet(
        df=binary_presence_df,
        score_col="mean_abs_shap_x_eq_1",
        score_rank_col="rank_by_mean_abs_shap_x_eq_1_within_sign",
        positive=False,
        top_n=TOP_N_XLSX,
    )

    top_delta_pos = build_top_sheet(
        df=binary_presence_df,
        score_col="delta_mean_abs_shap_x1_minus_x0",
        score_rank_col="rank_by_delta_mean_abs_shap_x1_minus_x0_within_sign",
        positive=True,
        top_n=TOP_N_XLSX,
    )

    top_delta_neg = build_top_sheet(
        df=binary_presence_df,
        score_col="delta_mean_abs_shap_x1_minus_x0",
        score_rank_col="rank_by_delta_mean_abs_shap_x1_minus_x0_within_sign",
        positive=False,
        top_n=TOP_N_XLSX,
    )

    with pd.ExcelWriter(output_xlsx) as writer:
        top_mean_abs_pos.to_excel(writer, sheet_name="top_x1_meanabs_pos", index=False)
        top_mean_abs_neg.to_excel(writer, sheet_name="top_x1_meanabs_neg", index=False)
        top_delta_pos.to_excel(writer, sheet_name="top_delta_abs_pos", index=False)
        top_delta_neg.to_excel(writer, sheet_name="top_delta_abs_neg", index=False)


def build_binary_presence_summary(
    feature_summary_df: pd.DataFrame,
    shap_values_df: pd.DataFrame,
    feature_values_df: pd.DataFrame,
    binary_features: list[str],
) -> pd.DataFrame:
    summary_lookup = feature_summary_df.set_index("feature")
    rows = []

    for feature in binary_features:
        x = pd.to_numeric(feature_values_df[feature], errors="coerce").values.astype(float)
        shap_col = pd.to_numeric(shap_values_df[feature], errors="coerce").values.astype(float)

        mask_x1 = x == 1
        mask_x0 = x == 0

        x1_vals = shap_col[mask_x1]
        x0_vals = shap_col[mask_x0]

        x1_vals = x1_vals[np.isfinite(x1_vals)]
        x0_vals = x0_vals[np.isfinite(x0_vals)]

        abs_x1 = np.abs(x1_vals)
        abs_x0 = np.abs(x0_vals)

        mean_abs_x1 = safe_mean(abs_x1)
        mean_abs_x0 = safe_mean(abs_x0)
        delta_abs = mean_abs_x1 - mean_abs_x0 if np.isfinite(mean_abs_x1) and np.isfinite(mean_abs_x0) else np.nan
        ratio_abs = mean_abs_x1 / (mean_abs_x0 + EPS) if np.isfinite(mean_abs_x1) and np.isfinite(mean_abs_x0) else np.nan

        pos_frac_x1 = safe_fraction(x1_vals > 0)
        neg_frac_x1 = safe_fraction(x1_vals < 0)
        sign_consistency_x1 = max(pos_frac_x1, neg_frac_x1) if np.isfinite(pos_frac_x1) and np.isfinite(neg_frac_x1) else np.nan

        n1 = int(mask_x1.sum())
        n0 = int(mask_x0.sum())
        prevalence = float(n1 / len(x)) if len(x) > 0 else np.nan

        rows.append({
            "feature": feature,
            "feature_type": "binary",
            "n_samples": int(len(x)),
            "n_x_eq_1": n1,
            "n_x_eq_0": n0,
            "prevalence_x_eq_1": prevalence,
            "global_mean_abs_shap": float(summary_lookup.loc[feature, "mean_abs_shap"]),
            "global_mean_shap": float(summary_lookup.loc[feature, "mean_shap"]),
            "rf_importance": float(summary_lookup.loc[feature, "rf_importance"]),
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
def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Apply the final random forest to an application set."
    )
    parser.add_argument(
        "--set", dest="set_name", choices=sorted(SETS), default=DEFAULT_SET,
        help="which application set to run (default: %(default)s)",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    select_set(args.set_name)

    total_start_time = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"application set: {SET_NAME}")
    print(f"  compound list: {COMPOUND_LIST_FILE}")
    print(f"  output:        {OUTPUT_DIR}")

    timings = {}

    t0 = time.perf_counter()
    merged_val_df, merge_stats = merge_validation_tables(INPUT_FILES)
    merged_val_df, compound_list_stats = check_compound_list(
        merged_val_df, COMPOUND_LIST_FILE, COMPOUND_ID_COL,
        subset_to_list=SUBSET_TO_LIST,
    )
    meta_cols_available = [c for c in ID_COLS if c in merged_val_df.columns]
    timings["merge_validation_tables_seconds"] = float(time.perf_counter() - t0)

    t0 = time.perf_counter()
    final_model = joblib.load(MODEL_FILE)
    validate_loaded_model(final_model)
    training_metadata, feature_columns = load_training_feature_schema(MODEL_METADATA_FILE, final_model)
    applied_predict_n_jobs = configure_prediction_parallelism(final_model, PREDICT_N_JOBS)
    timings["load_model_and_metadata_seconds"] = float(time.perf_counter() - t0)

    t0 = time.perf_counter()
    X_full_raw, extra_features = build_external_raw_input(merged_val_df, feature_columns)
    id_df = merged_val_df[meta_cols_available].reset_index(drop=True)
    X_full_raw = X_full_raw.reset_index(drop=True)
    timings["align_features_seconds"] = float(time.perf_counter() - t0)

    t0 = time.perf_counter()
    X_processed = final_model._transform_preprocessor(X_full_raw)
    X_selected = X_processed[:, final_model.selected_idx_]

    selected_feature_names = list(final_model.selected_feature_names_)
    selected_feature_types = list(final_model.selected_feature_types_)
    rf_importances = np.asarray(final_model.feature_importances_, dtype=np.float64)

    X_selected_array = np.asarray(X_selected, dtype=np.float32, order="C")
    X_selected_df = pd.DataFrame(X_selected_array, columns=selected_feature_names)
    timings["preprocess_seconds"] = float(time.perf_counter() - t0)

    t0 = time.perf_counter()
    y_pred = np.asarray(final_model.model_.predict(X_selected_array), dtype=np.float64).reshape(-1)
    timings["predict_seconds"] = float(time.perf_counter() - t0)

    t0 = time.perf_counter()
    shap_values, base_values, shap_backend_used = compute_tree_shap_parallel(
        model=final_model.model_,
        X=X_selected_array,
        n_jobs=SHAP_N_JOBS,
        batch_size=SHAP_BATCH_SIZE,
    )
    timings["compute_shap_seconds"] = float(time.perf_counter() - t0)

    if X_selected_array.shape[1] != len(final_model.selected_feature_names_):
        raise ValueError(
            "Selected feature matrix width does not match model.selected_feature_names_. "
            f"{X_selected_array.shape[1]} != {len(final_model.selected_feature_names_)}"
        )

    if shap_values.shape != (len(X_selected_df), len(selected_feature_names)):
        raise ValueError(
            f"Unexpected SHAP shape {shap_values.shape}; expected {(len(X_selected_df), len(selected_feature_names))}"
        )

    if len(selected_feature_names) != len(selected_feature_types):
        raise ValueError("selected_feature_names and selected_feature_types length mismatch.")

    shap_sum = shap_values.sum(axis=1)
    reconstructed_pred = base_values + shap_sum
    reconstruction_error = reconstructed_pred - y_pred

    t0 = time.perf_counter()
    shap_feature_summary_df = build_feature_summary(
        X_selected_df=X_selected_df,
        shap_values=shap_values,
        feature_types=selected_feature_types,
        rf_importances=rf_importances,
    )

    shap_values_df = pd.DataFrame(shap_values, columns=selected_feature_names)
    feature_values_df = X_selected_df.copy()

    continuous_features = shap_feature_summary_df.loc[
        shap_feature_summary_df["feature_type"].astype(str).str.lower() == "continuous", "feature"
    ].tolist()
    binary_features = shap_feature_summary_df.loc[
        shap_feature_summary_df["feature_type"].astype(str).str.lower() == "binary", "feature"
    ].tolist()

    continuous_summary_df = shap_feature_summary_df[
        shap_feature_summary_df["feature"].isin(continuous_features)
    ].copy()

    if not continuous_summary_df.empty:
        continuous_summary_df = continuous_summary_df.sort_values(
            by=["mean_abs_shap", "mean_shap", "feature"],
            ascending=[False, False, True],
        ).reset_index(drop=True)
        continuous_summary_df["continuous_rank_by_mean_abs_shap"] = np.arange(
            1, len(continuous_summary_df) + 1
        )

    binary_presence_df = build_binary_presence_summary(
        feature_summary_df=shap_feature_summary_df,
        shap_values_df=shap_values_df,
        feature_values_df=feature_values_df,
        binary_features=binary_features,
    )

    mean_shap_list_df = shap_feature_summary_df[
        [
            "feature",
            "feature_type",
            "mean_shap",
            "mean_abs_shap",
            "rf_importance",
        ]
    ].copy()
    timings["build_summaries_seconds"] = float(time.perf_counter() - t0)

    shap_matrix_df = pd.DataFrame(
        shap_values,
        columns=[f"shap__{feature}" for feature in selected_feature_names],
    )
    for col in reversed(meta_cols_available):
        shap_matrix_df.insert(0, col, id_df[col].values)
    shap_matrix_df.insert(len(meta_cols_available), "model_prediction", y_pred)
    shap_matrix_df.insert(len(meta_cols_available) + 1, "shap_base_value", base_values)
    shap_matrix_df.insert(len(meta_cols_available) + 2, "shap_sum", shap_sum)
    shap_matrix_df.insert(len(meta_cols_available) + 3, "shap_reconstructed_prediction", reconstructed_pred)
    shap_matrix_df.insert(len(meta_cols_available) + 4, "shap_reconstruction_error", reconstruction_error)

    selected_feature_matrix_df = X_selected_df.copy()
    for col in reversed(meta_cols_available):
        selected_feature_matrix_df.insert(0, col, id_df[col].values)
    selected_feature_matrix_df.insert(len(meta_cols_available), "model_prediction", y_pred)

    shap_matrix_file = OUTPUT_DIR / "shap_matrix.csv"
    selected_feature_matrix_file = OUTPUT_DIR / "selected_feature_matrix.csv"
    feature_mean_shap_list_file = OUTPUT_DIR / "feature_mean_shap_list.csv"
    shap_feature_summary_file = OUTPUT_DIR / "shap_feature_summary_full.csv"
    continuous_summary_file = OUTPUT_DIR / "continuous_feature_analysis.csv"
    binary_presence_file = OUTPUT_DIR / "binary_feature_presence_analysis.csv"
    global_beeswarm_png = OUTPUT_DIR / "shap_top30_beeswarm.png"
    global_beeswarm_pdf = OUTPUT_DIR / "shap_top30_beeswarm.pdf"
    continuous_beeswarm_png = OUTPUT_DIR / "continuous_all_beeswarm.png"
    binary_boxplot_png = OUTPUT_DIR / "binary_top20_shap_x_eq_1_boxplot.png"
    binary_excel_file = OUTPUT_DIR / "binary_feature_top30_direction_split.xlsx"
    metadata_file = OUTPUT_DIR / "shap_analysis_metadata.json"

    t0 = time.perf_counter()
    shap_matrix_df.to_csv(shap_matrix_file, index=False)
    selected_feature_matrix_df.to_csv(selected_feature_matrix_file, index=False)
    mean_shap_list_df.to_csv(feature_mean_shap_list_file, index=False)
    shap_feature_summary_df.to_csv(shap_feature_summary_file, index=False)

    if not continuous_summary_df.empty:
        continuous_summary_df.to_csv(continuous_summary_file, index=False)
    else:
        pd.DataFrame(columns=list(shap_feature_summary_df.columns) + ["continuous_rank_by_mean_abs_shap"]).to_csv(
            continuous_summary_file, index=False
        )

    if not binary_presence_df.empty:
        binary_presence_df.to_csv(binary_presence_file, index=False)
    else:
        pd.DataFrame().to_csv(binary_presence_file, index=False)

    save_global_top30_beeswarm(
        shap_values=shap_values,
        X_selected_df=X_selected_df,
        output_png=global_beeswarm_png,
        output_pdf=global_beeswarm_pdf,
    )

    if continuous_features:
        ordered_continuous_features = continuous_summary_df["feature"].tolist()
        save_all_continuous_beeswarm(
            shap_values_df=shap_values_df[ordered_continuous_features].copy(),
            feature_values_df=feature_values_df[ordered_continuous_features].copy(),
            output_png=continuous_beeswarm_png,
        )

    if not binary_presence_df.empty:
        save_binary_x1_boxplot(
            binary_summary_df=binary_presence_df,
            shap_values_df=shap_values_df,
            feature_values_df=feature_values_df,
            output_png=binary_boxplot_png,
        )
        save_binary_excel_summary(
            binary_presence_df=binary_presence_df,
            output_xlsx=binary_excel_file,
        )

    timings["save_outputs_seconds"] = float(time.perf_counter() - t0)
    timings["total_runtime_seconds"] = float(time.perf_counter() - total_start_time)
    timings["total_runtime_minutes"] = float(timings["total_runtime_seconds"] / 60.0)

    metadata = {
        "application_set": SET_NAME,
        "input_files": {k: str(v) for k, v in INPUT_FILES.items()},
        "model_file": str(MODEL_FILE),
        "model_metadata_file": str(MODEL_METADATA_FILE),
        "output_dir": str(OUTPUT_DIR),
        "id_columns": ID_COLS,
        "meta_columns_in_outputs": meta_cols_available,
        "merge_stats": merge_stats,
        "compound_list_stats": compound_list_stats,
        "row_count_after_inner_join": int(len(merged_val_df)),
        "validation_feature_count_before_alignment": int(len([c for c in merged_val_df.columns if c not in ID_COLS])),
        "feature_schema_validation": {
            "validated": True,
            "feature_columns_match_model_original_feature_names": True,
            "n_feature_columns_from_metadata": int(len(feature_columns)),
            "n_model_original_feature_names": int(len(final_model.original_feature_names_)),
        },
        "extra_features_not_used_by_model": extra_features,
        "n_input_features_before_pipeline": int(len(feature_columns)),
        "n_features_after_zero_filter": int(final_model.n_features_after_zero_filter_),
        "n_features_after_all_nan_drop": int(final_model.n_features_after_all_nan_drop_),
        "n_binary_features_after_filter": int(final_model.n_binary_features_after_filter_),
        "n_continuous_features_after_filter": int(final_model.n_continuous_features_after_filter_),
        "n_final_selected_features": int(final_model.n_features_after_selection_),
        "top_k_applied": bool(final_model.top_k_applied_),
        "selected_top_k": None if final_model.top_k is None else int(final_model.top_k),
        "selected_feature_names": list(final_model.selected_feature_names_),
        "selected_feature_types": list(final_model.selected_feature_types_),
        "zero_filtered_out_features": list(final_model.zero_filtered_out_feature_names_),
        "all_nan_dropped_features": list(final_model.all_nan_dropped_feature_names_),
        "n_continuous_features_selected": int(len(continuous_features)),
        "n_binary_features_selected": int(len(binary_features)),
        "prediction_n_jobs": applied_predict_n_jobs,
        "shap_method": "TreeExplainer",
        "shap_feature_perturbation": "tree_path_dependent",
        "shap_model_output": "raw",
        "shap_backend_used": shap_backend_used,
        "shap_parallel_n_jobs": int(SHAP_N_JOBS),
        "shap_parallel_batch_size": int(SHAP_BATCH_SIZE),
        "shap_base_value": float(base_values[0]),
        "shap_base_value_is_constant": True,
        "mean_absolute_reconstruction_error": float(np.mean(np.abs(reconstruction_error))),
        "median_absolute_reconstruction_error": float(np.median(np.abs(reconstruction_error))),
        "max_absolute_reconstruction_error": float(np.max(np.abs(reconstruction_error))),
        "ranking_rules": {
            "global_feature_summary": "sorted by mean_abs_shap descending",
            "continuous_feature_primary_metric": "mean_abs_shap",
            "binary_feature_primary_metric": "mean_abs_shap_x_eq_1",
            "binary_feature_secondary_metric": "delta_mean_abs_shap_x1_minus_x0",
        },
        "important_interpretation_notes": [
            "SHAP was computed on the final refit random forest model.",
            "SHAP interpretations are conditional on the full preprocessing and top-k feature-selection pipeline.",
            "Only final selected features are included in this SHAP analysis.",
            "Continuous features are ranked by global mean(|SHAP|).",
            "Binary features are ranked separately by mean(|SHAP| | x=1).",
            "delta_mean_abs_shap_x1_minus_x0 is a secondary descriptor of presence-vs-absence contrast, not the primary importance ranking.",
            "mean_shap captures directional average contribution.",
            "This external validation workflow does not include target-based performance metrics because the external set has no target column.",
            "Exact TreeSHAP was used; approximate mode was intentionally disabled because reconstruction consistency is a concern.",
            "SHAP values were computed in parallel by splitting rows into batches and concatenating the full sample-feature matrix.",
        ],
        "timing_summary": timings,
        "output_files": {
            "shap_matrix": str(shap_matrix_file),
            "selected_feature_matrix": str(selected_feature_matrix_file),
            "feature_mean_shap_list": str(feature_mean_shap_list_file),
            "shap_feature_summary_full": str(shap_feature_summary_file),
            "continuous_feature_analysis": str(continuous_summary_file),
            "binary_feature_presence_analysis": str(binary_presence_file),
            "shap_top30_beeswarm_png": str(global_beeswarm_png),
            "shap_top30_beeswarm_pdf": str(global_beeswarm_pdf),
            "continuous_all_beeswarm_png": str(continuous_beeswarm_png),
            "binary_top20_shap_x_eq_1_boxplot_png": str(binary_boxplot_png),
            "binary_feature_top30_direction_split_xlsx": str(binary_excel_file),
        },
    }

    with open(metadata_file, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()