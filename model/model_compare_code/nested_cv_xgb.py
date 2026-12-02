from pathlib import Path

# Paths are resolved relative to the repository root so the code runs anywhere.
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data"

import time

import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import StratifiedKFold
from skopt import BayesSearchCV
from skopt.space import Integer, Real
from xgboost import XGBRegressor

from model_common import (
    TypedFeaturePreprocessorMixin,
    build_common_arg_parser,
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


MODEL_NAME = "xgboost"
DEFAULT_INPUT_FILE = Path(f"{DATA_ROOT}/train_set_feature_selection/nc_1844_old_JP.csv")
DEFAULT_OUTER_CV_FILE = Path(f"{DATA_ROOT}/train_ML_models/outer_cv_split/nc_1844/cv_indices.json")
DEFAULT_OUTPUT_DIR = Path(f"{DATA_ROOT}/train_ML_models/nested_cv_xgb/nc_1844_old_JP")

TARGET_COLUMN = "log10(POD)"
EXCLUDE_COLUMNS = ["casrn", "dtxsid", "name", "count", "canonical_smiles", TARGET_COLUMN]
META_COLUMNS = ["casrn", "dtxsid", "name", "count", TARGET_COLUMN]
ZERO_RATIO_THRESHOLD = 0.995
N_INNER_SPLITS = 5
INNER_RANDOM_STATE = 42
MODEL_RANDOM_STATE = 42
N_JOBS = 8
SEARCH_PARAM_COUNT = 9
N_ITER = SEARCH_PARAM_COUNT * 10
SCORING = "neg_mean_absolute_error"
BINARY_IMPUTE_STRATEGY = "most_frequent"
CONTINUOUS_IMPUTE_STRATEGY = "median"


class TypedZeroFilteredXGBRegressor(TypedFeaturePreprocessorMixin, BaseEstimator, RegressorMixin):
    def __init__(
        self,
        zero_ratio_threshold=0.995,
        n_estimators=2000,
        learning_rate=0.01,
        max_depth=8,
        min_child_weight=1,
        subsample=1.0,
        colsample_bytree=0.1,
        gamma=1e-8,
        reg_alpha=1e-8,
        reg_lambda=1.0,
        binary_impute_strategy="most_frequent",
        continuous_impute_strategy="median",
        random_state=42,
        n_jobs=8,
        tree_method="hist",
        objective="reg:squarederror",
        eval_metric="mae",
        verbosity=0,
    ):
        self.zero_ratio_threshold = zero_ratio_threshold
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.gamma = gamma
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.binary_impute_strategy = binary_impute_strategy
        self.continuous_impute_strategy = continuous_impute_strategy
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.tree_method = tree_method
        self.objective = objective
        self.eval_metric = eval_metric
        self.verbosity = verbosity
        self.scale_features = False

    def fit(self, X, y):
        X_processed = self._fit_preprocessor(self._to_dataframe(X))
        self.model_ = XGBRegressor(
            objective=self.objective,
            eval_metric=self.eval_metric,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            tree_method=self.tree_method,
            verbosity=self.verbosity,
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            min_child_weight=self.min_child_weight,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            gamma=self.gamma,
            reg_alpha=self.reg_alpha,
            reg_lambda=self.reg_lambda,
        )
        self.model_.fit(X_processed, y)
        self.feature_importances_ = self.model_.feature_importances_
        return self

    def predict(self, X):
        X_processed = self._transform_preprocessor(self._to_dataframe(X))
        return self.model_.predict(X_processed)


def parse_args():
    parser = build_common_arg_parser(
        description="Nested CV for XGBoost regression on POD data.",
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
    parser.add_argument("--xgb-n-jobs", type=int, default=N_JOBS)
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    total_start_time = time.perf_counter()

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

        estimator = TypedZeroFilteredXGBRegressor(
            zero_ratio_threshold=args.zero_ratio_threshold,
            n_estimators=2000,
            learning_rate=0.01,
            max_depth=8,
            min_child_weight=1,
            subsample=1.0,
            colsample_bytree=0.1,
            gamma=1e-8,
            reg_alpha=1e-8,
            reg_lambda=1.0,
            binary_impute_strategy=args.binary_impute_strategy,
            continuous_impute_strategy=args.continuous_impute_strategy,
            random_state=args.model_random_state,
            n_jobs=args.xgb_n_jobs,
            tree_method="hist",
            objective="reg:squarederror",
            eval_metric="mae",
            verbosity=0,
        )

        opt = BayesSearchCV(
            estimator=estimator,
            search_spaces={
                "n_estimators": Integer(1500, 4000),
                "learning_rate": Real(0.003, 0.025, prior="log-uniform"),
                "max_depth": Integer(6, 10),
                "min_child_weight": Integer(1, 6),
                "subsample": Real(0.65, 1.0),
                "colsample_bytree": Real(0.05, 0.2),
                "gamma": Real(1e-8, 0.2, prior="log-uniform"),
                "reg_alpha": Real(1e-8, 1.0, prior="log-uniform"),
                "reg_lambda": Real(1e-5, 5.0, prior="log-uniform"),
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
                "n_estimators": int(opt.best_params_["n_estimators"]),
                "learning_rate": float(opt.best_params_["learning_rate"]),
                "max_depth": int(opt.best_params_["max_depth"]),
                "min_child_weight": int(opt.best_params_["min_child_weight"]),
                "subsample": float(opt.best_params_["subsample"]),
                "colsample_bytree": float(opt.best_params_["colsample_bytree"]),
                "gamma": float(opt.best_params_["gamma"]),
                "reg_alpha": float(opt.best_params_["reg_alpha"]),
                "reg_lambda": float(opt.best_params_["reg_lambda"]),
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

        feature_importance_df = pd.DataFrame({
            "feature": best_model.selected_feature_names_,
            "importance": best_model.feature_importances_,
        }).sort_values("importance", ascending=False)

        write_common_fold_outputs(
            fold_dir=args.output_dir / fold_name,
            pred_df=pred_df,
            zero_ratio_df=zero_ratio_df,
            best_params_record=best_params_record,
            metrics=metrics,
            selected_features=best_model.selected_feature_names_,
            extra_frames={"feature_importance.csv": feature_importance_df},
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
        "xgb_fixed_params": {
            "objective": "reg:squarederror",
            "eval_metric": "mae",
            "tree_method": "hist",
            "verbosity": 0,
            "n_jobs": args.xgb_n_jobs,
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
