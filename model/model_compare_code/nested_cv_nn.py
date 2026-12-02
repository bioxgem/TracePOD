from pathlib import Path

# Paths are resolved relative to the repository root so the code runs anywhere.
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data"

import argparse
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import StratifiedKFold, train_test_split
from skopt import BayesSearchCV
from skopt.space import Categorical, Real
from torch.utils.data import DataLoader, TensorDataset

from model_common import (
    TypedFeaturePreprocessorMixin,
    build_common_arg_parser,
    build_optional_stratify_labels,
    build_prediction_dataframe,
    build_summary_metrics,
    compute_metrics,
    compute_zero_ratio,
    load_dataset_and_cv,
    log,
    make_pod_strata,
    write_common_fold_outputs,
    write_common_run_outputs,
)


MODEL_NAME = "neural_network"
DEFAULT_INPUT_FILE = Path(f"{DATA_ROOT}/train_set_feature_selection/nc_1844_old_JP.csv")
DEFAULT_OUTER_CV_FILE = Path(f"{DATA_ROOT}/train_ML_models/outer_cv_split/nc_1844/cv_indices.json")
DEFAULT_OUTPUT_DIR = Path(f"{DATA_ROOT}/train_ML_models/nested_cv_nn/nc_1844_old_JP")

TARGET_COLUMN = "log10(POD)"
EXCLUDE_COLUMNS = ["casrn", "dtxsid", "name", "count", "canonical_smiles", TARGET_COLUMN]
META_COLUMNS = ["casrn", "dtxsid", "name", "count", TARGET_COLUMN]
ZERO_RATIO_THRESHOLD = 0.995
N_INNER_SPLITS = 5
INNER_RANDOM_STATE = 42
MODEL_RANDOM_STATE = 42
SEARCH_PARAM_COUNT = 4
N_ITER = SEARCH_PARAM_COUNT * 10
SCORING = "neg_mean_absolute_error"
MAX_EPOCHS = 300
EARLY_STOPPING_PATIENCE = 25
VALIDATION_FRACTION = 0.1
HIDDEN_DIMS = (256, 128, 64)
BINARY_IMPUTE_STRATEGY = "most_frequent"
CONTINUOUS_IMPUTE_STRATEGY = "median"


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_name: str) -> str:
    if device_name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_name


class MLPNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dims=(256, 128, 64), dropout_rate: float = 0.2):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            if dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, 1))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x).squeeze(1)


class TypedZeroFilteredNNRegressor(TypedFeaturePreprocessorMixin, BaseEstimator, RegressorMixin):
    def __init__(
        self,
        zero_ratio_threshold=0.995,
        hidden_dims=(256, 128, 64),
        dropout_rate=0.2,
        learning_rate=1e-3,
        weight_decay=1e-4,
        batch_size=64,
        max_epochs=300,
        early_stopping_patience=25,
        validation_fraction=0.1,
        random_state=42,
        device="cpu",
        binary_impute_strategy="most_frequent",
        continuous_impute_strategy="median",
    ):
        self.zero_ratio_threshold = zero_ratio_threshold
        self.hidden_dims = hidden_dims
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.early_stopping_patience = early_stopping_patience
        self.validation_fraction = validation_fraction
        self.random_state = random_state
        self.device = device
        self.binary_impute_strategy = binary_impute_strategy
        self.continuous_impute_strategy = continuous_impute_strategy
        self.scale_features = True
        self.model_ = None
        self.best_val_loss_ = None
        self.n_epochs_trained_ = 0

    def _build_model(self, input_dim: int):
        return MLPNet(
            input_dim=input_dim,
            hidden_dims=self.hidden_dims,
            dropout_rate=self.dropout_rate,
        ).to(self.device)

    def fit(self, X, y):
        set_global_seed(self.random_state)
        X_processed = np.asarray(self._fit_preprocessor(self._to_dataframe(X)), dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)

        stratify_labels = build_optional_stratify_labels(
            y,
            n_bins=5,
            test_size=self.validation_fraction,
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_processed,
            y,
            test_size=self.validation_fraction,
            random_state=self.random_state,
            stratify=stratify_labels,
        )

        train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
        val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=self.batch_size, shuffle=False)

        self.model_ = self._build_model(X_processed.shape[1])
        optimizer = torch.optim.Adam(
            self.model_.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        criterion = nn.MSELoss()

        best_state = None
        best_val_loss = np.inf
        patience_counter = 0

        for epoch in range(self.max_epochs):
            self.model_.train()
            for xb, yb in train_loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                optimizer.zero_grad()
                loss = criterion(self.model_(xb), yb)
                loss.backward()
                optimizer.step()

            self.model_.eval()
            val_losses = []
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb = xb.to(self.device)
                    yb = yb.to(self.device)
                    val_losses.append(criterion(self.model_(xb), yb).item())

            mean_val_loss = float(np.mean(val_losses))
            if mean_val_loss < best_val_loss:
                best_val_loss = mean_val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in self.model_.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= self.early_stopping_patience:
                break

        if best_state is not None:
            self.model_.load_state_dict(best_state)

        self.best_val_loss_ = best_val_loss
        self.n_epochs_trained_ = epoch + 1
        return self

    def predict(self, X):
        X_processed = np.asarray(self._transform_preprocessor(self._to_dataframe(X)), dtype=np.float32)
        X_tensor = torch.from_numpy(X_processed).to(self.device)
        self.model_.eval()
        with torch.no_grad():
            return self.model_(X_tensor).detach().cpu().numpy()


def parse_args():
    parser = build_common_arg_parser(
        description="Nested CV for neural network regression on POD data.",
        default_input_file=DEFAULT_INPUT_FILE,
        default_outer_cv_file=DEFAULT_OUTER_CV_FILE,
        default_output_dir=DEFAULT_OUTPUT_DIR,
        default_target_column=TARGET_COLUMN,
        default_zero_ratio_threshold=ZERO_RATIO_THRESHOLD,
        default_n_inner_splits=N_INNER_SPLITS,
        default_inner_random_state=INNER_RANDOM_STATE,
        default_model_random_state=MODEL_RANDOM_STATE,
        default_scoring=SCORING,
        default_binary_impute_strategy=BINARY_IMPUTE_STRATEGY,
        default_continuous_impute_strategy=CONTINUOUS_IMPUTE_STRATEGY,
    )
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--early-stopping-patience", type=int, default=EARLY_STOPPING_PATIENCE)
    parser.add_argument("--validation-fraction", type=float, default=VALIDATION_FRACTION)
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    total_start_time = time.perf_counter()
    device = resolve_device(args.device)

    df, outer_cv, feature_columns = load_dataset_and_cv(
        args.input_file,
        args.outer_cv_file,
        args.target_column,
        EXCLUDE_COLUMNS,
    )

    all_fold_metrics = []
    all_predictions = []
    all_best_params = []

    for fold_name, fold_indices in outer_cv.items():
        fold_start_time = time.perf_counter()
        train_df = df.iloc[fold_indices["train_idx"]].reset_index(drop=True)
        valid_df = df.iloc[fold_indices["valid_idx"]].reset_index(drop=True)
        X_train = train_df[feature_columns].copy()
        X_valid = valid_df[feature_columns].copy()
        y_train = train_df[args.target_column].copy()
        y_valid = valid_df[args.target_column].copy()

        inner_strata = make_pod_strata(y_train, n_bins=args.n_inner_splits)
        inner_cv = StratifiedKFold(
            n_splits=args.n_inner_splits,
            shuffle=True,
            random_state=args.inner_random_state,
        )

        estimator = TypedZeroFilteredNNRegressor(
            zero_ratio_threshold=args.zero_ratio_threshold,
            hidden_dims=HIDDEN_DIMS,
            dropout_rate=0.2,
            learning_rate=1e-3,
            weight_decay=1e-4,
            batch_size=64,
            max_epochs=args.max_epochs,
            early_stopping_patience=args.early_stopping_patience,
            validation_fraction=args.validation_fraction,
            random_state=args.model_random_state,
            device=device,
            binary_impute_strategy=args.binary_impute_strategy,
            continuous_impute_strategy=args.continuous_impute_strategy,
        )

        opt = BayesSearchCV(
            estimator=estimator,
            search_spaces={
                "batch_size": Categorical([32, 64, 128]),
                "dropout_rate": Real(0.0, 0.6),
                "learning_rate": Real(3e-5, 3e-3, prior="log-uniform"),
                "weight_decay": Real(1e-6, 2e-1, prior="log-uniform"),
            },
            n_iter=N_ITER,
            scoring=args.scoring,
            cv=inner_cv.split(X_train, inner_strata),
            n_jobs=1,
            refit=True,
            random_state=args.model_random_state,
            return_train_score=False,
        )
        opt.fit(X_train, y_train)

        best_model = opt.best_estimator_
        y_pred = best_model.predict(X_valid)
        metrics = compute_metrics(y_valid, y_pred)
        metrics.update({
            "fold": fold_name,
            "n_train": int(len(train_df)),
            "n_valid": int(len(valid_df)),
            "n_features_before_filter": int(len(feature_columns)),
            "n_features_after_zero_filter": int(best_model.n_features_after_zero_filter_),
            "n_features_after_all_nan_drop": int(best_model.n_features_after_all_nan_drop_),
            "n_epochs_trained": int(best_model.n_epochs_trained_),
            "best_internal_val_loss": float(best_model.best_val_loss_),
            "fold_runtime_seconds": float(time.perf_counter() - fold_start_time),
        })
        metrics["fold_runtime_minutes"] = float(metrics["fold_runtime_seconds"] / 60.0)
        all_fold_metrics.append(metrics)

        best_params_record = {
            "fold": fold_name,
            "best_score_inner_cv_mae": float(-opt.best_score_),
            "n_features_after_zero_filter": int(best_model.n_features_after_zero_filter_),
            "n_features_after_all_nan_drop": int(best_model.n_features_after_all_nan_drop_),
            "best_params": {
                "batch_size": int(opt.best_params_["batch_size"]),
                "dropout_rate": float(opt.best_params_["dropout_rate"]),
                "learning_rate": float(opt.best_params_["learning_rate"]),
                "weight_decay": float(opt.best_params_["weight_decay"]),
            },
        }
        all_best_params.append(best_params_record)

        pred_df = build_prediction_dataframe(
            fold_name,
            fold_indices["valid_idx"],
            y_valid.values,
            y_pred,
            valid_df,
        )
        all_predictions.append(pred_df)

        zero_ratio_df = pd.DataFrame({
            "feature": best_model.zero_filtered_feature_names_,
            "zero_ratio_in_training_fold": [
                compute_zero_ratio(train_df[col]) for col in best_model.zero_filtered_feature_names_
            ],
        }).sort_values("zero_ratio_in_training_fold", ascending=False)

        write_common_fold_outputs(
            fold_dir=args.output_dir / fold_name,
            pred_df=pred_df,
            zero_ratio_df=zero_ratio_df,
            best_params_record=best_params_record,
            metrics=metrics,
            selected_features=best_model.selected_feature_names_,
        )

    metrics_df = pd.DataFrame(all_fold_metrics)
    predictions_df = pd.concat(all_predictions, ignore_index=True)
    total_elapsed_sec = time.perf_counter() - total_start_time

    run_config = {
        "model_name": MODEL_NAME,
        "input_file": str(args.input_file),
        "outer_cv_file": str(args.outer_cv_file),
        "output_dir": str(args.output_dir),
        "target_column": args.target_column,
        "exclude_columns": EXCLUDE_COLUMNS,
        "meta_columns": META_COLUMNS,
        "zero_ratio_threshold": args.zero_ratio_threshold,
        "inner_cv_method": "StratifiedKFold on log10(POD) strata",
        "n_inner_splits": args.n_inner_splits,
        "n_search_parameters": SEARCH_PARAM_COUNT,
        "bayesopt_n_iter": N_ITER,
        "scoring": args.scoring,
        "prediction_schema": "v1",
        "device": device,
        "nn_fixed_params": {
            "hidden_dims": list(HIDDEN_DIMS),
            "max_epochs": args.max_epochs,
            "early_stopping_patience": args.early_stopping_patience,
            "validation_fraction": args.validation_fraction,
            "binary_impute_strategy": args.binary_impute_strategy,
            "continuous_impute_strategy": args.continuous_impute_strategy,
        },
    }

    write_common_run_outputs(
        output_dir=args.output_dir,
        metrics_df=metrics_df,
        predictions_df=predictions_df,
        all_best_params=all_best_params,
        summary_metrics=build_summary_metrics(metrics_df, total_elapsed_sec),
        run_config=run_config,
    )
    log(f"{MODEL_NAME} nested CV finished in {total_elapsed_sec / 60.0:.2f} minutes")


if __name__ == "__main__":
    main()
