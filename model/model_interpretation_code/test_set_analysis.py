from pathlib import Path

# Paths are resolved relative to the repository root so the code runs anywhere.
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data"

import json
import math

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem.Draw import rdMolDraw2D


# =========================================================
# User config
# =========================================================
FEATURE_MATRIX_FILE = Path(
    f"{DATA_ROOT}/feature_generate/nc_4754_old_JP.csv"
)
OOF_PREDICTIONS_FILE = Path(
    f"{DATA_ROOT}/rf_final_model/nc_4754_oof_shap/oof_outer_predictions.csv"
)
OOF_BINARY_PRESENCE_FILE = Path(
    f"{DATA_ROOT}/rf_final_model/nc_4754_oof_shap/oof_binary_feature_presence_analysis.csv"
)

OUTPUT_DIR = Path(
    f"{DATA_ROOT}/rf_final_model/nc_4754_compound_group_analysis/MURCKO"
)

GROUP_NAME = "MURCKO"

DTXSID_LIST = [
"DTXSID7032688",
"DTXSID0024002",
"DTXSID1023998",
"DTXSID8022292",
"DTXSID8020381",
"DTXSID0024343",
]

MIN_GROUP_SIZE = 3

DTXSID_COLUMN = "dtxsid"
SMILES_COLUMN = "canonical_smiles"
META_COLUMNS = ["dtxsid", "casrn", "name", "count", "canonical_smiles"]

PREDICTION_COLUMN = "predicted_outer_cv"
PREDICTION_COLUMN_CANDIDATES_IN_OOF = [
    "predicted_outer_cv",
    "predicted_outer_cv_rebuilt",
]

TARGET_COLUMN_CANDIDATES = [
    "log10(POD)",
    "observed_log10_pod",
]

EXCLUDED_BINARY_FEATURES = {"Ro5_Pass"}

APPLY_FEATURE_COVERAGE_FILTER = True
MIN_N_X_EQ_1 = 3
MIN_OOF_ROW_COVERAGE_FRACTION = 0.0

MOLECULES_PER_ROW = 6
MOLECULE_SUBIMG_SIZE = (340, 310)
SCATTER_FIGSIZE = (8.8, 6.6)
PLOT_DPI = 300
COUNT_CMAP = "viridis"


# =========================================================
# Helpers
# =========================================================
def ensure_required_columns(df, required, label):
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{label} missing required columns: {missing}")


def resolve_first_existing_column(df, candidates, label):
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(f"{label} not found. Tried: {candidates}")


def safe_mean(values):
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.mean(arr)) if arr.size > 0 else np.nan


def safe_sum(values):
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.sum(arr)) if arr.size > 0 else np.nan


def rankdata_average(values):
    s = pd.Series(np.asarray(values, dtype=float))
    return s.rank(method="average").to_numpy(dtype=float)


def compute_pearson(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]

    if len(x) < 2:
        return np.nan

    x_std = np.std(x, ddof=1)
    y_std = np.std(y, ddof=1)
    if x_std == 0 or y_std == 0:
        return np.nan

    return float(np.corrcoef(x, y)[0, 1])


def compute_spearman(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]

    if len(x) < 2:
        return np.nan

    rx = rankdata_average(x)
    ry = rankdata_average(y)
    return compute_pearson(rx, ry)


def normal_two_sided_p_from_r(r, n):
    if not np.isfinite(r) or n < 4:
        return np.nan
    if abs(r) >= 1.0:
        return 0.0
    z = 0.5 * np.log((1 + r) / (1 - r)) * math.sqrt(max(n - 3, 1))
    phi = 0.5 * (1.0 + math.erf(abs(z) / math.sqrt(2.0)))
    p = 2.0 * (1.0 - phi)
    return float(max(min(p, 1.0), 0.0))


def format_p_value(p):
    if not np.isfinite(p):
        return "NA"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def fit_simple_line(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]

    if len(x) < 2:
        return None
    if np.allclose(x, x[0]):
        return None

    slope, intercept = np.polyfit(x, y, 1)
    return float(slope), float(intercept)


def serialize_feature_list(values):
    return json.dumps(sorted(values), ensure_ascii=False)


def build_molecule_grid_png(group_df, prediction_column, output_png):
    plot_df = group_df.copy()
    plot_df["_prediction_sort"] = pd.to_numeric(plot_df[prediction_column], errors="coerce")
    plot_df = plot_df.sort_values("_prediction_sort", ascending=True, na_position="last").reset_index(drop=True)

    mols = []
    legends = []

    for _, row in plot_df.iterrows():
        smiles = str(row[SMILES_COLUMN]) if pd.notna(row[SMILES_COLUMN]) else ""
        dtxsid = str(row[DTXSID_COLUMN])
        pred = pd.to_numeric(row[prediction_column], errors="coerce")

        mol = Chem.MolFromSmiles(smiles) if smiles else None
        mols.append(mol)

        if pd.notna(pred):
            legend = f"{dtxsid}\n{prediction_column} = {float(pred):.3f}"
        else:
            legend = f"{dtxsid}\n{prediction_column} = NA"
        legends.append(legend)

    draw_options = rdMolDraw2D.MolDrawOptions()
    draw_options.legendFontSize = 20
    draw_options.padding = 0.06
    draw_options.bondLineWidth = 2.0

    img = Draw.MolsToGridImage(
        mols,
        molsPerRow=MOLECULES_PER_ROW,
        subImgSize=MOLECULE_SUBIMG_SIZE,
        legends=legends,
        useSVG=False,
        drawOptions=draw_options,
    )
    img.save(output_png)


def draw_scatter_with_regression(
    df,
    x_col,
    y_col,
    color_col,
    title,
    x_label,
    y_label,
    output_png,
):
    plot_df = pd.DataFrame({
        "_x": pd.to_numeric(df[x_col], errors="coerce"),
        "_y": pd.to_numeric(df[y_col], errors="coerce"),
        "_c": pd.to_numeric(df[color_col], errors="coerce"),
        "_id": df[DTXSID_COLUMN].astype(str),
    })

    plot_df = plot_df.replace([np.inf, -np.inf], np.nan)
    plot_df = plot_df.dropna(subset=["_x", "_y", "_c"])

    fig, ax = plt.subplots(figsize=SCATTER_FIGSIZE)

    if plot_df.empty:
        ax.text(0.5, 0.5, "No valid points", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        plt.tight_layout()
        plt.savefig(output_png, dpi=PLOT_DPI, bbox_inches="tight")
        plt.close(fig)
        return {
            "n_points": 0,
            "pearson_r": np.nan,
            "pearson_p_approx": np.nan,
            "spearman_rho": np.nan,
            "spearman_p_approx": np.nan,
        }

    scatter = ax.scatter(
        plot_df["_x"].values,
        plot_df["_y"].values,
        c=plot_df["_c"].values,
        cmap=COUNT_CMAP,
        s=90,
        alpha=0.9,
        edgecolors="white",
        linewidths=0.8,
    )

    fit = fit_simple_line(plot_df["_x"].values, plot_df["_y"].values)
    if fit is not None:
        slope, intercept = fit
        x_vals = np.linspace(plot_df["_x"].min(), plot_df["_x"].max(), 200)
        y_vals = slope * x_vals + intercept
        ax.plot(x_vals, y_vals, color="#2b6cb0", linewidth=2.2)

    pearson_r = compute_pearson(plot_df["_x"].values, plot_df["_y"].values)
    spearman_rho = compute_spearman(plot_df["_x"].values, plot_df["_y"].values)
    n_points = int(len(plot_df))
    pearson_p = normal_two_sided_p_from_r(pearson_r, n_points)
    spearman_p = normal_two_sided_p_from_r(spearman_rho, n_points)

    stats_text = (
        f"n = {n_points}\n"
        f"Pearson r = {pearson_r:.3f}, p ≈ {format_p_value(pearson_p)}\n"
        f"Spearman ρ = {spearman_rho:.3f}, p ≈ {format_p_value(spearman_p)}"
        if np.isfinite(pearson_r) and np.isfinite(spearman_rho)
        else f"n = {n_points}\nCorrelation unavailable"
    )

    ax.text(
        0.02,
        0.98,
        stats_text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.95, "edgecolor": "#bbbbbb"},
    )

    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label(color_col)

    ax.axhline(0.0, color="gray", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.axvline(0.0, color="gray", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(True, linestyle=":", alpha=0.25)

    plt.tight_layout()
    plt.savefig(output_png, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)

    return {
        "n_points": n_points,
        "pearson_r": float(pearson_r) if np.isfinite(pearson_r) else np.nan,
        "pearson_p_approx": float(pearson_p) if np.isfinite(pearson_p) else np.nan,
        "spearman_rho": float(spearman_rho) if np.isfinite(spearman_rho) else np.nan,
        "spearman_p_approx": float(spearman_p) if np.isfinite(spearman_p) else np.nan,
    }


# =========================================================
# Main
# =========================================================
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    feature_matrix_df = pd.read_csv(FEATURE_MATRIX_FILE)
    oof_predictions_df = pd.read_csv(OOF_PREDICTIONS_FILE)
    binary_presence_df = pd.read_csv(OOF_BINARY_PRESENCE_FILE)

    ensure_required_columns(
        feature_matrix_df,
        [DTXSID_COLUMN, SMILES_COLUMN],
        "feature matrix",
    )
    ensure_required_columns(
        oof_predictions_df,
        [DTXSID_COLUMN],
        "oof_outer_predictions.csv",
    )
    ensure_required_columns(
        binary_presence_df,
        [
            "feature",
            "feature_type",
            "n_x_eq_1",
            "oof_row_coverage_fraction",
            "mean_shap_x_eq_1",
            "mean_abs_shap_x_eq_1",
            "selected_in_n_outer_folds",
            "selected_in_outer_fold_fraction",
            "binary_rank_by_mean_abs_shap_x_eq_1",
        ],
        "oof_binary_feature_presence_analysis.csv",
    )

    oof_prediction_source_col = resolve_first_existing_column(
        oof_predictions_df,
        PREDICTION_COLUMN_CANDIDATES_IN_OOF,
        "OOF prediction column",
    )

    target_column = None
    for candidate in TARGET_COLUMN_CANDIDATES:
        if candidate in feature_matrix_df.columns:
            target_column = candidate
            break
        if candidate in oof_predictions_df.columns:
            target_column = candidate
            break

    prediction_keep_cols = [DTXSID_COLUMN, oof_prediction_source_col]
    if target_column is not None and target_column in oof_predictions_df.columns:
        prediction_keep_cols.append(target_column)

    prediction_df = oof_predictions_df[prediction_keep_cols].copy()
    prediction_df = prediction_df.drop_duplicates(subset=[DTXSID_COLUMN]).copy()
    prediction_df[DTXSID_COLUMN] = prediction_df[DTXSID_COLUMN].astype(str)
    prediction_df = prediction_df.rename(columns={oof_prediction_source_col: PREDICTION_COLUMN})

    feature_matrix_df[DTXSID_COLUMN] = feature_matrix_df[DTXSID_COLUMN].astype(str)

    merged_feature_df = feature_matrix_df.merge(
        prediction_df,
        on=DTXSID_COLUMN,
        how="inner",
    )

    binary_presence_df["feature_type"] = binary_presence_df["feature_type"].astype(str).str.lower()
    binary_presence_df["feature"] = binary_presence_df["feature"].astype(str)

    binary_reference_df = binary_presence_df[
        (binary_presence_df["feature_type"] == "binary") &
        (~binary_presence_df["feature"].isin(EXCLUDED_BINARY_FEATURES))
    ].copy()

    binary_features = [
        feature for feature in binary_reference_df["feature"].tolist()
        if feature in merged_feature_df.columns
    ]
    if not binary_features:
        raise ValueError(
            "No usable binary feature columns from oof_binary_feature_presence_analysis.csv were found in the feature matrix."
        )

    binary_reference_lookup = binary_reference_df.set_index("feature")

    requested_set = {str(x) for x in DTXSID_LIST}
    group_df = merged_feature_df[
        merged_feature_df[DTXSID_COLUMN].astype(str).isin(requested_set)
    ].copy()

    found_dtxsid = group_df[DTXSID_COLUMN].astype(str).tolist()
    missing_dtxsid = [str(x) for x in DTXSID_LIST if str(x) not in found_dtxsid]

    if len(group_df) < MIN_GROUP_SIZE:
        raise ValueError(
            f"Found only {len(group_df)} compounds from DTXSID_LIST, below MIN_GROUP_SIZE={MIN_GROUP_SIZE}. "
            f"Missing: {missing_dtxsid}"
        )

    group_df = group_df.drop_duplicates(subset=[DTXSID_COLUMN]).copy()
    group_df[DTXSID_COLUMN] = group_df[DTXSID_COLUMN].astype(str)

    binary_group_df = group_df[binary_features].apply(pd.to_numeric, errors="coerce")
    binary_present_df = (binary_group_df == 1)

    binary_union_features = sorted([
        feature for feature in binary_features
        if bool(binary_present_df[feature].fillna(False).any())
    ])
    binary_intersection_features = sorted([
        feature for feature in binary_union_features
        if bool(binary_present_df[feature].fillna(False).all())
    ])

    if APPLY_FEATURE_COVERAGE_FILTER:
        eligible_feature_set = {
            feature for feature in binary_union_features
            if pd.notna(binary_reference_lookup.loc[feature, "mean_shap_x_eq_1"])
            and float(binary_reference_lookup.loc[feature, "n_x_eq_1"]) >= MIN_N_X_EQ_1
            and float(binary_reference_lookup.loc[feature, "oof_row_coverage_fraction"]) > MIN_OOF_ROW_COVERAGE_FRACTION
        }
    else:
        eligible_feature_set = {
            feature for feature in binary_union_features
            if pd.notna(binary_reference_lookup.loc[feature, "mean_shap_x_eq_1"])
        }

    summary_rows = []
    nonshared_detail_rows = []
    group_feature_rows = []
    excluded_zero_nonshared = []
    excluded_zero_eligible = []

    for feature in binary_union_features:
        present_mask = binary_present_df[feature].fillna(False)
        group_feature_rows.append({
            "feature": feature,
            "present_count_in_group": int(present_mask.sum()),
            "present_fraction_in_group": float(present_mask.mean()),
            "is_group_union_feature": True,
            "is_group_intersection_feature": bool(feature in binary_intersection_features),
            "passes_feature_coverage_filter": bool(feature in eligible_feature_set),
            "n_x_eq_1": binary_reference_lookup.loc[feature, "n_x_eq_1"],
            "n_x_eq_0": binary_reference_lookup.loc[feature, "n_x_eq_0"] if "n_x_eq_0" in binary_reference_lookup.columns else np.nan,
            "prevalence_x_eq_1": binary_reference_lookup.loc[feature, "prevalence_x_eq_1"] if "prevalence_x_eq_1" in binary_reference_lookup.columns else np.nan,
            "selected_in_n_outer_folds": binary_reference_lookup.loc[feature, "selected_in_n_outer_folds"],
            "selected_in_outer_fold_fraction": binary_reference_lookup.loc[feature, "selected_in_outer_fold_fraction"],
            "oof_row_coverage_fraction": binary_reference_lookup.loc[feature, "oof_row_coverage_fraction"],
            "mean_shap_x_eq_1": binary_reference_lookup.loc[feature, "mean_shap_x_eq_1"],
            "mean_abs_shap_x_eq_1": binary_reference_lookup.loc[feature, "mean_abs_shap_x_eq_1"],
            "global_mean_shap": binary_reference_lookup.loc[feature, "global_mean_shap"] if "global_mean_shap" in binary_reference_lookup.columns else np.nan,
            "global_mean_abs_shap": binary_reference_lookup.loc[feature, "global_mean_abs_shap"] if "global_mean_abs_shap" in binary_reference_lookup.columns else np.nan,
            "sign_consistency_x_eq_1": binary_reference_lookup.loc[feature, "sign_consistency_x_eq_1"] if "sign_consistency_x_eq_1" in binary_reference_lookup.columns else np.nan,
            "binary_rank_by_mean_abs_shap_x_eq_1": binary_reference_lookup.loc[feature, "binary_rank_by_mean_abs_shap_x_eq_1"],
        })

    for _, row in group_df.iterrows():
        dtxsid = str(row[DTXSID_COLUMN])

        present_binary_features = [
            feature for feature in binary_union_features
            if pd.to_numeric(row[feature], errors="coerce") == 1
        ]

        nonshared_present_features = sorted(
            list(set(present_binary_features) - set(binary_intersection_features))
        )

        eligible_nonshared_present_features = sorted(
            [feature for feature in nonshared_present_features if feature in eligible_feature_set]
        )

        feature_scores = [
            float(binary_reference_lookup.loc[feature, "mean_shap_x_eq_1"])
            for feature in eligible_nonshared_present_features
        ]

        feature_abs_scores = [
            float(binary_reference_lookup.loc[feature, "mean_abs_shap_x_eq_1"])
            for feature in eligible_nonshared_present_features
        ]

        if len(nonshared_present_features) == 0:
            excluded_zero_nonshared.append(dtxsid)

        if len(eligible_nonshared_present_features) == 0:
            excluded_zero_eligible.append(dtxsid)

        summary_row = {
            DTXSID_COLUMN: dtxsid,
            SMILES_COLUMN: row.get(SMILES_COLUMN, np.nan),
            "prediction": float(row[PREDICTION_COLUMN]),
            "n_present_binary_features": int(len(present_binary_features)),
            "n_nonshared_present_features": int(len(nonshared_present_features)),
            "n_eligible_nonshared_present_features": int(len(eligible_nonshared_present_features)),
            "present_binary_features": serialize_feature_list(present_binary_features),
            "nonshared_present_features": serialize_feature_list(nonshared_present_features),
            "eligible_nonshared_present_features": serialize_feature_list(eligible_nonshared_present_features),
            "mean_nonshared_feature_mean_shap_x_eq_1": safe_mean(feature_scores),
            "sum_nonshared_feature_mean_shap_x_eq_1": safe_sum(feature_scores),
            "mean_nonshared_feature_mean_abs_shap_x_eq_1": safe_mean(feature_abs_scores),
        }

        for meta_col in META_COLUMNS:
            if meta_col in row.index and meta_col not in summary_row:
                summary_row[meta_col] = row[meta_col]

        if target_column is not None:
            if target_column in row.index:
                summary_row[target_column] = row[target_column]
            else:
                summary_row[target_column] = np.nan

        summary_rows.append(summary_row)

        for feature in nonshared_present_features:
            passes_filter = feature in eligible_feature_set
            nonshared_detail_rows.append({
                DTXSID_COLUMN: dtxsid,
                "feature": feature,
                "feature_value": 1,
                "is_group_intersection_feature": bool(feature in binary_intersection_features),
                "is_nonshared_feature": True,
                "passes_feature_coverage_filter": passes_filter,
                "mean_shap_x_eq_1": binary_reference_lookup.loc[feature, "mean_shap_x_eq_1"],
                "mean_abs_shap_x_eq_1": binary_reference_lookup.loc[feature, "mean_abs_shap_x_eq_1"],
                "global_mean_shap": binary_reference_lookup.loc[feature, "global_mean_shap"] if "global_mean_shap" in binary_reference_lookup.columns else np.nan,
                "global_mean_abs_shap": binary_reference_lookup.loc[feature, "global_mean_abs_shap"] if "global_mean_abs_shap" in binary_reference_lookup.columns else np.nan,
                "n_x_eq_1": binary_reference_lookup.loc[feature, "n_x_eq_1"],
                "prevalence_x_eq_1": binary_reference_lookup.loc[feature, "prevalence_x_eq_1"] if "prevalence_x_eq_1" in binary_reference_lookup.columns else np.nan,
                "selected_in_n_outer_folds": binary_reference_lookup.loc[feature, "selected_in_n_outer_folds"],
                "selected_in_outer_fold_fraction": binary_reference_lookup.loc[feature, "selected_in_outer_fold_fraction"],
                "oof_row_coverage_fraction": binary_reference_lookup.loc[feature, "oof_row_coverage_fraction"],
                "sign_consistency_x_eq_1": binary_reference_lookup.loc[feature, "sign_consistency_x_eq_1"] if "sign_consistency_x_eq_1" in binary_reference_lookup.columns else np.nan,
                "binary_rank_by_mean_abs_shap_x_eq_1": binary_reference_lookup.loc[feature, "binary_rank_by_mean_abs_shap_x_eq_1"],
            })

    summary_df = pd.DataFrame(summary_rows).sort_values("prediction", ascending=True).reset_index(drop=True)
    nonshared_detail_df = pd.DataFrame(nonshared_detail_rows)
    group_feature_df = pd.DataFrame(group_feature_rows)

    plot_df = summary_df[
        summary_df["n_eligible_nonshared_present_features"] > 0
    ].copy()

    molecule_grid_file = OUTPUT_DIR / f"{GROUP_NAME}_compound_grid.png"
    scatter_file = OUTPUT_DIR / f"{GROUP_NAME}_nonshared_feature_mean_shap_xeq1_vs_prediction.png"
    xlsx_file = OUTPUT_DIR / f"{GROUP_NAME}_analysis.xlsx"

    build_molecule_grid_png(summary_df, "prediction", molecule_grid_file)

    correlation_summary = draw_scatter_with_regression(
        df=plot_df,
        x_col="mean_nonshared_feature_mean_shap_x_eq_1",
        y_col="prediction",
        color_col="n_nonshared_present_features",
        title=f"{GROUP_NAME}: OOF feature-level mean SHAP vs prediction",
        x_label="Mean(nonshared feature mean_shap_x_eq_1)",
        y_label="predicted_outer_cv",
        output_png=scatter_file,
    )

    requested_compounds_df = pd.DataFrame({
        "requested_dtxsid": [str(x) for x in DTXSID_LIST],
        "found_in_feature_matrix_and_prediction": [str(x) in set(found_dtxsid) for x in DTXSID_LIST],
    })

    parameter_df = pd.DataFrame([
        {"parameter": "group_name", "value": GROUP_NAME},
        {"parameter": "prediction_column_used", "value": PREDICTION_COLUMN},
        {"parameter": "prediction_source_column_original", "value": oof_prediction_source_col},
        {"parameter": "target_column_used", "value": target_column if target_column is not None else ""},
        {"parameter": "apply_feature_coverage_filter", "value": APPLY_FEATURE_COVERAGE_FILTER},
        {"parameter": "min_n_x_eq_1", "value": MIN_N_X_EQ_1},
        {"parameter": "min_oof_row_coverage_fraction_gt", "value": MIN_OOF_ROW_COVERAGE_FRACTION},
        {"parameter": "excluded_binary_features", "value": ",".join(sorted(EXCLUDED_BINARY_FEATURES))},
        {"parameter": "binary_union_feature_count", "value": len(binary_union_features)},
        {"parameter": "binary_intersection_feature_count", "value": len(binary_intersection_features)},
        {"parameter": "paper_like_plot_n_points", "value": len(plot_df)},
        {"parameter": "excluded_due_to_zero_nonshared_features", "value": len(excluded_zero_nonshared)},
        {"parameter": "excluded_due_to_zero_eligible_nonshared_features", "value": len(excluded_zero_eligible)},
    ])

    with pd.ExcelWriter(xlsx_file) as writer:
        requested_compounds_df.to_excel(writer, sheet_name="requested_compounds", index=False)
        summary_df.to_excel(writer, sheet_name="compound_summary", index=False)
        nonshared_detail_df.to_excel(writer, sheet_name="nonshared_feature_detail", index=False)
        group_feature_df.to_excel(writer, sheet_name="group_feature_reference", index=False)
        binary_reference_df.to_excel(writer, sheet_name="binary_feature_reference", index=False)
        parameter_df.to_excel(writer, sheet_name="parameters", index=False)

    print(json.dumps({
        "group_name": GROUP_NAME,
        "prediction_column_used": PREDICTION_COLUMN,
        "prediction_source_column_original": oof_prediction_source_col,
        "target_column_used": target_column,
        "n_requested_compounds": len(DTXSID_LIST),
        "n_found_compounds": len(group_df),
        "missing_dtxsid": missing_dtxsid,
        "excluded_binary_features": sorted(EXCLUDED_BINARY_FEATURES),
        "binary_union_feature_count": len(binary_union_features),
        "binary_intersection_feature_count": len(binary_intersection_features),
        "paper_like_plot_n_points": int(len(plot_df)),
        "correlation_summary": correlation_summary,
        "output_files": {
            "compound_grid_png": str(molecule_grid_file),
            "nonshared_feature_mean_shap_xeq1_vs_prediction_png": str(scatter_file),
            "analysis_xlsx": str(xlsx_file),
        },
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()