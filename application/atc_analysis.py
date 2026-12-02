from __future__ import annotations

from pathlib import Path

# Paths are resolved relative to the repository root so the code runs anywhere.
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"

import json

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import kruskal, mannwhitneyu


SHAP_MATRIX_PATH = Path(
    f"{DATA_ROOT}/validation_drugbank/"
    "4754_nested_model_validation/shap_matrix.csv"
)
ATC_CLASS_PATH = Path(
    f"{DATA_ROOT}/validation_drugbank/"
    "drugbank_result_ana/drugbank_ATC_class.csv"
)
DIOXIN_PCBS_PATH = Path(
    f"{DATA_ROOT}/validation_drugbank/"
    "drugbank_result_ana/ex_4754_predictions_dioxin.csv"
)
OUTPUT_DIR = Path(
    f"{DATA_ROOT}/validation_drugbank/"
    "drugbank_prediction_ana_4754/atc_pred_pod_relationship"
)

CONTROL_GROUP = "Nutraceutical"
DIOXIN_PCBS_GROUP = "dioxin"

# dioxin/PCBs are placed at the far right
PLOT_GROUP_ORDER = [
    "Nutraceutical",
    "A",
    "C",
    "N",
    "L",
    "D",
    "dioxin",
]

MIN_GROUP_SIZE = 5
RANDOM_STATE = 42
MAX_POINTS_PER_GROUP = 70

GROUP_COLORS = {
    "Nutraceutical": "#DB5629",
    "A": "#9BBCE3",
    "C": "#9BBCE3",
    "N": "#9BBCE3",
    "L": "#9BBCE3",
    "D": "#9BBCE3",
    "dioxin": "#2F5D8A",
}

DIOXIN_PREDICTION_COLUMN_CANDIDATES = [
    "predicted_outer_cv",
]


def ensure_columns(
    df: pd.DataFrame,
    required: list[str],
    name: str,
) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(
            f"{name} is missing required columns: {missing}. "
            f"Available columns: {df.columns.tolist()}"
        )


def find_prediction_column(df: pd.DataFrame, name: str) -> str:
    """
    Find the predicted POD column, ignoring case.
    """
    normalized_columns = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    for candidate in DIOXIN_PREDICTION_COLUMN_CANDIDATES:
        matched_column = normalized_columns.get(candidate.lower())
        if matched_column is not None:
            return matched_column

    raise ValueError(
        f"Cannot find the predicted POD column in {name}. "
        f"Expected one of {DIOXIN_PREDICTION_COLUMN_CANDIDATES}. "
        f"Available columns: {df.columns.tolist()}"
    )


def bh_fdr(p_values: pd.Series) -> pd.Series:
    valid = p_values.dropna().sort_values()

    if valid.empty:
        return pd.Series(
            np.nan,
            index=p_values.index,
            dtype=float,
        )

    adjusted = pd.Series(index=valid.index, dtype=float)
    m = len(valid)
    previous_adjusted_p = 1.0

    for reverse_rank, (idx, p_value) in enumerate(
        valid.sort_values(ascending=False).items(),
        start=1,
    ):
        rank = m - reverse_rank + 1
        adjusted_p = min(
            previous_adjusted_p,
            p_value * m / rank,
        )
        adjusted.loc[idx] = adjusted_p
        previous_adjusted_p = adjusted_p

    return adjusted.reindex(p_values.index)


def p_to_star(p_value: float) -> str:
    if pd.isna(p_value):
        return "ns"
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "ns"


def assign_plot_group(row: pd.Series) -> str | None:
    if row["Nutraceutical"] == 1:
        return CONTROL_GROUP

    major = row["primary_atc_major_from_code"]

    if major in {"A", "C", "N", "L", "D"}:
        return major

    return None


def load_drugbank_analysis_data() -> pd.DataFrame:
    """
    Load DrugBank predictions and ATC classes, and build the six
    groups: Nutraceutical, A, C, N, L and D.
    """
    shap_df = pd.read_csv(SHAP_MATRIX_PATH)
    atc_df = pd.read_csv(ATC_CLASS_PATH)

    ensure_columns(
        shap_df,
        ["DrugBank_ID", "Name", "casrn", "model_prediction"],
        "shap_matrix.csv",
    )
    ensure_columns(
        atc_df,
        ["DrugBank_ID", "Name", "primary_ATC", "Nutraceutical"],
        "drugbank_ATC_class.csv",
    )

    shap_core = shap_df.loc[
        :,
        [
            column
            for column in [
                "DrugBank_ID",
                "Name",
                "casrn",
                "canonical_smiles",
                "model_prediction",
            ]
            if column in shap_df.columns
        ],
    ].copy()

    shap_core = shap_core.rename(
        columns={"model_prediction": "pred_pod"}
    )

    atc_core = atc_df.loc[
        :,
        [
            column
            for column in [
                "DrugBank_ID",
                "Name",
                "casrn",
                "canonical_smiles",
                "ATC_Codes",
                "ATC_list",
                "primary_ATC",
                "ATC_major_list",
                "multi_ATC_major_count",
                "is_multi_ATC_major",
                "ATC_A",
                "ATC_B",
                "ATC_C",
                "ATC_D",
                "ATC_G",
                "ATC_H",
                "ATC_J",
                "ATC_L",
                "ATC_M",
                "ATC_N",
                "ATC_P",
                "ATC_R",
                "ATC_S",
                "ATC_V",
                "Nutraceutical",
            ]
            if column in atc_df.columns
        ],
    ].copy()

    merged_df = shap_core.merge(
        atc_core,
        on="DrugBank_ID",
        how="inner",
        suffixes=("_shap", "_atc"),
    )

    if (
        "Name_shap" in merged_df.columns
        or "Name_atc" in merged_df.columns
    ):
        shap_names = merged_df.get(
            "Name_shap",
            pd.Series(pd.NA, index=merged_df.index),
        )
        atc_names = merged_df.get(
            "Name_atc",
            pd.Series(pd.NA, index=merged_df.index),
        )
        merged_df["Name"] = shap_names.combine_first(atc_names)

    merged_df["pred_pod"] = pd.to_numeric(
        merged_df["pred_pod"],
        errors="coerce",
    )
    merged_df["Nutraceutical"] = (
        pd.to_numeric(
            merged_df["Nutraceutical"],
            errors="coerce",
        )
        .fillna(0)
        .astype(int)
    )
    merged_df["primary_ATC"] = (
        merged_df["primary_ATC"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
    )
    merged_df["primary_atc_major_from_code"] = (
        merged_df["primary_ATC"].str[:1]
    )
    merged_df["plot_group"] = merged_df.apply(
        assign_plot_group,
        axis=1,
    )

    return merged_df.loc[
        merged_df["plot_group"].isin(PLOT_GROUP_ORDER)
        & merged_df["pred_pod"].notna()
    ].copy()


def load_dioxin_pcbs_data() -> pd.DataFrame:
    """
    Load dioxin/PCB predictions and convert them to the same
    pred_pod / plot_group format used for the DrugBank data.
    """
    dioxin_df = pd.read_csv(DIOXIN_PCBS_PATH)

    prediction_column = find_prediction_column(
        dioxin_df,
        DIOXIN_PCBS_PATH.name,
    )

    output_df = pd.DataFrame(index=dioxin_df.index)

    # Keep compound identifier columns when present
    for column in [
        "DrugBank_ID",
        "Name",
        "name",
        "casrn",
        "CASRN",
        "canonical_smiles",
        "SMILES",
    ]:
        if column in dioxin_df.columns:
            output_df[column] = dioxin_df[column]

    output_df["pred_pod"] = pd.to_numeric(
        dioxin_df[prediction_column],
        errors="coerce",
    )
    output_df["plot_group"] = DIOXIN_PCBS_GROUP

    return output_df.loc[
        output_df["pred_pod"].notna()
    ].copy()


def load_analysis_data() -> pd.DataFrame:
    """
    Merge the DrugBank ATC data with the dioxin/PCB data.
    """
    drugbank_df = load_drugbank_analysis_data()
    dioxin_df = load_dioxin_pcbs_data()

    analysis_df = pd.concat(
        [drugbank_df, dioxin_df],
        ignore_index=True,
        sort=False,
    )

    analysis_df["plot_group"] = pd.Categorical(
        analysis_df["plot_group"],
        categories=PLOT_GROUP_ORDER,
        ordered=True,
    )

    analysis_df["data_source"] = np.where(
        analysis_df["plot_group"] == DIOXIN_PCBS_GROUP,
        DIOXIN_PCBS_PATH.name,
        SHAP_MATRIX_PATH.name,
    )

    return analysis_df


def build_group_summary(
    analysis_df: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for group_name in PLOT_GROUP_ORDER:
        group = analysis_df.loc[
            analysis_df["plot_group"] == group_name,
            "pred_pod",
        ].dropna()

        if group.empty:
            continue

        rows.append(
            {
                "plot_group": group_name,
                "n": int(group.shape[0]),
                "mean_pred_pod": float(group.mean()),
                "median_pred_pod": float(group.median()),
                "std_pred_pod": float(group.std(ddof=1)),
                "q25_pred_pod": float(group.quantile(0.25)),
                "q75_pred_pod": float(group.quantile(0.75)),
                "min_pred_pod": float(group.min()),
                "max_pred_pod": float(group.max()),
            }
        )

    return pd.DataFrame(rows)


def build_pairwise_stats(
    analysis_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Run Mann-Whitney U tests of Nutraceutical against each other group only.

    BH-FDR corrects only the comparisons below:
    Nutraceutical vs A
    Nutraceutical vs C
    Nutraceutical vs N
    Nutraceutical vs L
    Nutraceutical vs D
    Nutraceutical vs dioxin/PCBs
    """
    result_columns = [
        "group1",
        "group2",
        "n_group1",
        "n_group2",
        "mannwhitney_pvalue",
        "mannwhitney_fdr_bh",
        "significance",
    ]

    control_scores = analysis_df.loc[
        analysis_df["plot_group"] == CONTROL_GROUP,
        "pred_pod",
    ].dropna().astype(float)

    rows = []

    for comparison_group in PLOT_GROUP_ORDER:
        if comparison_group == CONTROL_GROUP:
            continue

        comparison_scores = analysis_df.loc[
            analysis_df["plot_group"] == comparison_group,
            "pred_pod",
        ].dropna().astype(float)

        # Skip groups that contain no data
        if comparison_scores.empty:
            continue

        if (
            len(control_scores) < MIN_GROUP_SIZE
            or len(comparison_scores) < MIN_GROUP_SIZE
        ):
            p_value = np.nan
        else:
            p_value = mannwhitneyu(
                control_scores,
                comparison_scores,
                alternative="two-sided",
            ).pvalue

        rows.append(
            {
                "group1": CONTROL_GROUP,
                "group2": comparison_group,
                "n_group1": int(control_scores.shape[0]),
                "n_group2": int(comparison_scores.shape[0]),
                "mannwhitney_pvalue": p_value,
            }
        )

    if not rows:
        return pd.DataFrame(columns=result_columns)

    pairwise_df = pd.DataFrame(rows)
    pairwise_df["mannwhitney_fdr_bh"] = bh_fdr(
        pairwise_df["mannwhitney_pvalue"]
    )
    pairwise_df["significance"] = (
        pairwise_df["mannwhitney_fdr_bh"].apply(p_to_star)
    )

    return pairwise_df.sort_values(
        ["mannwhitney_fdr_bh", "mannwhitney_pvalue"],
        na_position="last",
    ).reset_index(drop=True)


def build_omnibus_stats(
    analysis_df: pd.DataFrame,
) -> dict[str, object]:
    groups = []
    tested_group_names = []
    nonempty_group_count = 0

    for group_name in PLOT_GROUP_ORDER:
        scores = analysis_df.loc[
            analysis_df["plot_group"] == group_name,
            "pred_pod",
        ].dropna().astype(float)

        if not scores.empty:
            nonempty_group_count += 1

        if len(scores) >= MIN_GROUP_SIZE:
            groups.append(scores.to_numpy(dtype=float))
            tested_group_names.append(group_name)

    result = {
        "target_groups": PLOT_GROUP_ORDER,
        "tested_groups": tested_group_names,
        "n_groups_with_data": int(nonempty_group_count),
        "n_groups_tested": int(len(groups)),
        "kruskal_statistic": np.nan,
        "kruskal_pvalue": np.nan,
    }

    if len(groups) >= 2:
        kruskal_result = kruskal(*groups)
        result["kruskal_statistic"] = float(
            kruskal_result.statistic
        )
        result["kruskal_pvalue"] = float(
            kruskal_result.pvalue
        )

    return result


def add_significance_brackets(
    ax: plt.Axes,
    plot_df: pd.DataFrame,
    pairwise_df: pd.DataFrame,
    order: list[str],
) -> None:
    """
    Plot only the Nutraceutical-vs-other comparisons that stay
    significant (p < 0.05) after BH-FDR.
    """
    sig_df = pairwise_df.loc[
        pairwise_df["mannwhitney_fdr_bh"].notna()
        & (pairwise_df["mannwhitney_fdr_bh"] < 0.05)
        & (
            (pairwise_df["group1"] == CONTROL_GROUP)
            | (pairwise_df["group2"] == CONTROL_GROUP)
        )
    ].copy()

    if sig_df.empty:
        return

    group_to_x = {
        group: index
        for index, group in enumerate(order)
    }

    sig_df["x1"] = sig_df["group1"].map(group_to_x)
    sig_df["x2"] = sig_df["group2"].map(group_to_x)
    sig_df = sig_df.dropna(subset=["x1", "x2"]).copy()

    if sig_df.empty:
        return

    sig_df["left"] = sig_df[["x1", "x2"]].min(axis=1)
    sig_df["right"] = sig_df[["x1", "x2"]].max(axis=1)
    sig_df["span"] = sig_df["right"] - sig_df["left"]

    # Draw shorter brackets first so longer ones stack above them
    sig_df = sig_df.sort_values(
        ["span", "mannwhitney_fdr_bh"],
        ascending=[True, True],
    ).reset_index(drop=True)

    upper_candidates = []

    for group_name in order:
        scores = plot_df.loc[
            plot_df["plot_group"] == group_name,
            "pred_pod",
        ].dropna().astype(float)

        if scores.empty:
            continue

        q1 = scores.quantile(0.25)
        q3 = scores.quantile(0.75)
        iqr = q3 - q1
        upper_whisker = min(
            scores.max(),
            q3 + 1.5 * iqr,
        )
        upper_candidates.append(upper_whisker)

    anchor_y = (
        max(upper_candidates)
        if upper_candidates
        else float(plot_df["pred_pod"].max())
    )
    y_min = float(plot_df["pred_pod"].min())

    base_y = anchor_y + 0.06
    step_y = 0.12
    tip_height = 0.04
    text_padding = 0.01

    for index, row in sig_df.iterrows():
        x1 = float(row["left"])
        x2 = float(row["right"])
        y = base_y + index * step_y

        ax.plot(
            [x1, x1, x2, x2],
            [y, y + tip_height, y + tip_height, y],
            linewidth=1.4,
            color="#2f2f2f",
            solid_capstyle="butt",
        )
        ax.text(
            (x1 + x2) / 2,
            y + tip_height + text_padding,
            row["significance"],
            horizontalalignment="center",
            verticalalignment="bottom",
            fontsize=14,
            fontweight="bold",
            color="#1f1f1f",
        )

    ax.set_ylim(
        y_min - 0.05,
        base_y + len(sig_df) * step_y + 0.08,
    )


def sample_points_for_stripplot(
    plot_df: pd.DataFrame,
) -> pd.DataFrame:
    sampled_parts = []

    for _, group_df in plot_df.groupby(
        "plot_group",
        observed=True,
    ):
        sampled_parts.append(
            group_df.sample(
                n=min(
                    len(group_df),
                    MAX_POINTS_PER_GROUP,
                ),
                random_state=RANDOM_STATE,
            )
        )

    if not sampled_parts:
        return plot_df.iloc[0:0].copy()

    return pd.concat(
        sampled_parts,
        ignore_index=True,
    )


def save_boxplot(
    analysis_df: pd.DataFrame,
    pairwise_df: pd.DataFrame,
    out_path: Path,
) -> None:
    available_groups = set(
        analysis_df["plot_group"]
        .dropna()
        .astype(str)
        .unique()
    )

    # Ordered by PLOT_GROUP_ORDER, so dioxin/PCBs stays at the far right
    order = [
        group_name
        for group_name in PLOT_GROUP_ORDER
        if group_name in available_groups
    ]

    plot_df = analysis_df.loc[
        analysis_df["plot_group"].isin(order)
    ].copy()

    sampled_df = sample_points_for_stripplot(plot_df)

    plt.figure(figsize=(14, 10.5))
    ax = plt.gca()

    sns.boxplot(
        data=plot_df,
        x="plot_group",
        y="pred_pod",
        order=order,
        hue="plot_group",
        hue_order=order,
        palette=GROUP_COLORS,
        legend=False,
        width=0.54,
        showfliers=False,
        linewidth=1.7,
        boxprops={
            "alpha": 0.88,
            "edgecolor": "#3a3a3a",
        },
        whiskerprops={
            "color": "#3a3a3a",
            "linewidth": 1.5,
        },
        capprops={
            "color": "#3a3a3a",
            "linewidth": 1.5,
        },
        medianprops={
            "color": "#111111",
            "linewidth": 2.2,
        },
        ax=ax,
    )

    sns.stripplot(
        data=sampled_df,
        x="plot_group",
        y="pred_pod",
        order=order,
        color="#5f6b7a",
        alpha=0.20,
        size=3.0,
        jitter=0.16,
        ax=ax,
    )

    add_significance_brackets(
        ax=ax,
        plot_df=plot_df,
        pairwise_df=pairwise_df,
        order=order,
    )

    ax.set_title(
        "POD Distribution by Drug Group",
        fontsize=20,
        fontweight="bold",
        pad=16,
    )
    ax.set_ylabel(
        "Predicted POD [log(mg/kg-d)]",
        fontsize=19,
    )
    ax.set_xlabel("")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order)

    ax.yaxis.set_major_locator(MultipleLocator(0.5))

    ax.tick_params(
        axis="x",
        labelsize=18,
        width=1.3,
        length=6,
    )
    ax.tick_params(
        axis="y",
        labelsize=18,
        width=1.3,
        length=6,
    )

    ax.set_axisbelow(True)
    ax.grid(
        True,
        axis="both",
        color="#bfc7d5",
        alpha=0.25,
        linewidth=1.0,
    )

    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
        spine.set_color("#4a4a4a")

    plt.tight_layout()
    plt.savefig(
        out_path,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def main() -> None:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    analysis_df = load_analysis_data()
    group_summary = build_group_summary(analysis_df)
    pairwise_df = build_pairwise_stats(analysis_df)
    omnibus_stats = build_omnibus_stats(analysis_df)

    save_boxplot(
        analysis_df=analysis_df,
        pairwise_df=pairwise_df,
        out_path=(
            OUTPUT_DIR
            / "acnld_nutraceutical_dioxin_pcbs_pred_pod_boxplot.png"
        ),
    )

    group_summary.to_csv(
        OUTPUT_DIR
        / "acnld_nutraceutical_dioxin_pcbs_group_summary.csv",
        index=False,
    )

    pairwise_df.to_csv(
        OUTPUT_DIR
        / "nutraceutical_reference_pairwise_significance.csv",
        index=False,
    )

    metadata = {
        "shap_matrix_path": str(SHAP_MATRIX_PATH),
        "atc_class_path": str(ATC_CLASS_PATH),
        "dioxin_pcbs_path": str(DIOXIN_PCBS_PATH),
        "output_dir": str(OUTPUT_DIR),
        "plot_group_order": PLOT_GROUP_ORDER,
        "control_group": CONTROL_GROUP,
        "group_assignment_rule": {
            "Nutraceutical": (
                "If Nutraceutical == 1, assign to Nutraceutical "
                "and exclude from A/C/N/L/D."
            ),
            "ATC_major": (
                "Otherwise use the first character of primary_ATC "
                "and keep only A/C/N/L/D."
            ),
            "dioxin/PCBs": (
                "All valid predicted POD values from "
                "ex_4754_predictions_dioxin_PCBs.csv."
            ),
        },
        "pairwise_test": "Two-sided Mann-Whitney U test",
        "multiple_testing_correction": "Benjamini-Hochberg FDR",
        "pairwise_comparison_rule": (
            "Only compare Nutraceutical against each other group."
        ),
        "display_rule_for_significance": (
            "Display only Nutraceutical comparisons with "
            "BH-FDR-adjusted p-value < 0.05."
        ),
        "minimum_group_size": MIN_GROUP_SIZE,
        "max_points_per_group_for_stripplot": (
            MAX_POINTS_PER_GROUP
        ),
        "n_compounds_in_plot": int(analysis_df.shape[0]),
        "n_compounds_by_group": {
            str(group): int(count)
            for group, count in analysis_df.groupby(
                "plot_group",
                observed=True,
            ).size().items()
        },
        "omnibus_stats": omnibus_stats,
    }

    (
        OUTPUT_DIR
        / "acnld_nutraceutical_dioxin_pcbs_analysis_metadata.json"
    ).write_text(
        json.dumps(
            metadata,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    sns.set_theme(
        style="whitegrid",
        context="talk",
    )
    main()