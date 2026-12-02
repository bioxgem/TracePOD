# supportive gain
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

# Paths are resolved relative to the repository root so the code runs anywhere.
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data"

from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler


# =========================================================
# Global font settings
# =========================================================
FONT_SIZE = 18
TITLE_SIZE = 20

plt.rcParams.update(
    {
        "font.size": FONT_SIZE,
        "axes.labelsize": FONT_SIZE,
        "axes.titlesize": TITLE_SIZE,
        "axes.titleweight": "bold",
        "xtick.labelsize": FONT_SIZE,
        "ytick.labelsize": FONT_SIZE,
        "legend.fontsize": FONT_SIZE,
        "figure.titlesize": TITLE_SIZE,
        "figure.titleweight": "bold",
    }
)


# =========================================================
# Input/output settings
# =========================================================
DEFAULT_DB_PATH = (
    f"{DATA_ROOT}/AD_analysis/"
    "db_2166_old_all.csv"
)

DEFAULT_NC1844_PATH = (
    f"{DATA_ROOT}/AD_analysis/"
    "nc_1844_old_all.csv"
)

DEFAULT_NC4754_PATH = (
    f"{DATA_ROOT}/AD_analysis/"
    "nc_4754_old_all.csv"
)

DEFAULT_OUTPUT_DIR = (
    f"{DATA_ROOT}/AD_analysis/"
    "ad_support_outputs_label_2166"
)


NON_FEATURE_COLUMNS = {
    "casrn",
    "dtxsid",
    "DrugBank_ID",
    "name",
    "Name",
    "canonical_smiles",
    "count",
    "log10(POD)",
}


OUTPUT_METADATA_COLUMNS = [
    "casrn",
    "dtxsid",
    "DrugBank_ID",
    "name",
    "Name",
    "canonical_smiles",
    "count",
    "log10(POD)",
]


COLOR_GAIN = "#e15759"


# Compounds labeled in the compound-wise support comparison plot.
# Only the DrugBank ID is shown, not the compound name.
TARGET_COMPOUND_IDS = (
    "DB09460",
"DB14509",
"DB15926",
"DB15555",
"DB00225",
"DB11233",
#"DB13231",
#"DB14515",
#"DB13962",
#"DB06784",
)


@dataclass
class CoverageResult:
    reference_name: str
    query_name: str
    query_scores: pd.DataFrame


# =========================================================
# Arguments
# =========================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "AD-only support analysis for DB_2166 against "
            "BS_1844 and EX_4754."
        )
    )

    parser.add_argument(
        "--db-path",
        default=DEFAULT_DB_PATH,
        help="Path to DB_2166 CSV.",
    )

    parser.add_argument(
        "--nc1844-path",
        default=DEFAULT_NC1844_PATH,
        help="Path to BS_1844 CSV.",
    )

    parser.add_argument(
        "--nc4754-path",
        default=DEFAULT_NC4754_PATH,
        help="Path to EX_4754 CSV.",
    )

    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for output files.",
    )

    parser.add_argument(
        "--quasi-constant-threshold",
        type=float,
        default=0.995,
        help=(
            "Threshold for removing quasi-constant "
            "binary features."
        ),
    )

    parser.add_argument(
        "--knn-k",
        type=int,
        default=15,
        help="Number of nearest neighbors.",
    )

    parser.add_argument(
        "--support-gain-cutoff",
        type=float,
        default=0.15,
        help=(
            "Only compounds with support_gain_expand "
            "greater than or equal to this value are "
            "written to Excel."
        ),
    )

    args, _ = parser.parse_known_args()
    return args


# =========================================================
# Data utilities
# =========================================================
def read_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(
        path,
        low_memory=False,
    )


def metadata_subset(
    frame: pd.DataFrame,
    columns: Sequence[str],
) -> pd.DataFrame:
    """
    Select the requested metadata columns.

    Columns missing from the input are created and filled with NaN so that
    the output column structure stays fixed.
    """
    subset = frame.reindex(
        columns=list(columns)
    ).copy()

    subset["query_row_index"] = np.arange(
        len(frame)
    )

    return subset


def normalize_smiles(
    series: pd.Series,
) -> pd.Series:
    normalized = (
        series
        .fillna("")
        .astype(str)
        .str.strip()
    )

    normalized = normalized.replace(
        {
            "nan": "",
            "None": "",
            "none": "",
            "NaN": "",
        }
    )

    return normalized


def normalize_drugbank_ids(
    series: pd.Series,
) -> pd.Series:
    """
    Normalize DrugBank ID case and strip surrounding whitespace.
    """
    return (
        series
        .fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
    )


def build_delta_set(
    nc1844_frame: pd.DataFrame,
    nc4754_frame: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build the set of compounds added in EX_4754 relative to BS_1844.

    delta_set definition:
    canonical_smiles present in EX_4754
    but absent from BS_1844.
    """
    required_column = "canonical_smiles"

    if (
        required_column not in nc1844_frame.columns
        or required_column not in nc4754_frame.columns
    ):
        raise ValueError(
            "Both BS_1844 and EX_4754 must contain "
            "'canonical_smiles'."
        )

    nc1844 = nc1844_frame.copy()
    nc4754 = nc4754_frame.copy()

    nc1844["_canonical_smiles_norm"] = normalize_smiles(
        nc1844["canonical_smiles"]
    )

    nc4754["_canonical_smiles_norm"] = normalize_smiles(
        nc4754["canonical_smiles"]
    )

    nc1844_smiles = {
        smiles
        for smiles in nc1844["_canonical_smiles_norm"]
        if smiles != ""
    }

    delta_mask = (
        nc4754["_canonical_smiles_norm"].ne("")
        & ~nc4754["_canonical_smiles_norm"].isin(
            nc1844_smiles
        )
    )

    delta_frame = nc4754.loc[
        delta_mask
    ].copy()

    return delta_frame.drop(
        columns=["_canonical_smiles_norm"]
    )


def coerce_numeric(
    frame: pd.DataFrame,
    columns: Sequence[str],
) -> pd.DataFrame:
    numeric = frame.copy()

    for column in columns:
        numeric[column] = pd.to_numeric(
            numeric[column],
            errors="coerce",
        )

    return numeric


def identify_common_feature_columns(
    *frames: pd.DataFrame,
) -> List[str]:
    if not frames:
        return []

    common = set(
        frames[0].columns
    )

    for frame in frames[1:]:
        common &= set(
            frame.columns
        )

    return sorted(
        column
        for column in common
        if column not in NON_FEATURE_COLUMNS
    )


def split_binary_and_continuous(
    frames: Sequence[pd.DataFrame],
    feature_columns: Sequence[str],
) -> Tuple[List[str], List[str]]:
    combined = pd.concat(
        [
            frame.loc[:, feature_columns]
            for frame in frames
        ],
        axis=0,
        ignore_index=True,
    )

    binary_columns: List[str] = []
    continuous_columns: List[str] = []

    binary_values = {
        0,
        1,
        0.0,
        1.0,
        False,
        True,
    }

    for column in feature_columns:
        unique_values = set(
            combined[column]
            .dropna()
            .unique()
            .tolist()
        )

        if unique_values.issubset(
            binary_values
        ):
            binary_columns.append(
                column
            )
        else:
            continuous_columns.append(
                column
            )

    return (
        binary_columns,
        continuous_columns,
    )


def constant_ratio_report(
    series: pd.Series,
) -> Tuple[float, float]:
    values = series.dropna()

    if values.empty:
        return 1.0, 1.0

    zero_ratio = float(
        values.eq(0).mean()
    )

    one_ratio = float(
        values.eq(1).mean()
    )

    return (
        zero_ratio,
        one_ratio,
    )


def filter_binary_features(
    nc1844_frame: pd.DataFrame,
    delta_frame: pd.DataFrame,
    binary_columns: Sequence[str],
    continuous_columns: Sequence[str],
    threshold: float,
) -> List[str]:
    """
    Drop a binary feature only when it is near-constant in both BS_1844
    and the delta set.
    """
    kept_binary: List[str] = []

    for column in binary_columns:
        (
            nc1844_zero,
            nc1844_one,
        ) = constant_ratio_report(
            nc1844_frame[column]
        )

        (
            delta_zero,
            delta_one,
        ) = constant_ratio_report(
            delta_frame[column]
        )

        nc1844_is_quasi_constant = (
            nc1844_zero > threshold
            or nc1844_one > threshold
        )

        delta_is_quasi_constant = (
            delta_zero > threshold
            or delta_one > threshold
        )

        remove = (
            nc1844_is_quasi_constant
            and delta_is_quasi_constant
        )

        if not remove:
            kept_binary.append(
                column
            )

    return (
        kept_binary
        + list(continuous_columns)
    )


# =========================================================
# Feature matrices
# =========================================================
def prepare_binary_matrix(
    frame: pd.DataFrame,
    binary_columns: Sequence[str],
) -> np.ndarray:
    if not binary_columns:
        return np.zeros(
            (len(frame), 0),
            dtype=bool,
        )

    matrix = (
        frame.loc[:, binary_columns]
        .fillna(0)
        .to_numpy(dtype=float)
    )

    return np.where(
        matrix >= 0.5,
        1,
        0,
    ).astype(bool)


def fit_transform_continuous(
    train_frame: pd.DataFrame,
    query_frame: pd.DataFrame,
    continuous_columns: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray]:
    if not continuous_columns:
        return (
            np.zeros(
                (len(train_frame), 0),
                dtype=float,
            ),
            np.zeros(
                (len(query_frame), 0),
                dtype=float,
            ),
        )

    train_values = train_frame.loc[
        :,
        continuous_columns,
    ].copy()

    query_values = query_frame.loc[
        :,
        continuous_columns,
    ].copy()

    # Missing values are imputed with the median of the reference training data.
    medians = train_values.median(
        axis=0
    )

    train_values = train_values.fillna(
        medians
    )

    query_values = query_values.fillna(
        medians
    )

    scaler = RobustScaler()

    train_matrix = scaler.fit_transform(
        train_values
    )

    query_matrix = scaler.transform(
        query_values
    )

    return (
        train_matrix,
        query_matrix,
    )


# =========================================================
# KNN distances
# =========================================================
def knn_reference_distances(
    train_matrix: np.ndarray,
    k: int,
    metric: str,
) -> np.ndarray:
    n_samples = train_matrix.shape[0]

    if n_samples == 0:
        return np.zeros(
            0,
            dtype=float,
        )

    if n_samples == 1:
        return np.zeros(
            1,
            dtype=float,
        )

    # Ask for one extra neighbour, because the first neighbour is the sample itself.
    n_neighbors = min(
        k + 1,
        n_samples,
    )

    model = NearestNeighbors(
        metric=metric,
        algorithm="brute",
        n_neighbors=n_neighbors,
    )

    model.fit(
        train_matrix
    )

    distances, _ = model.kneighbors(
        train_matrix
    )

    # Drop the first column, the distance from the sample to itself.
    return distances[:, 1:].mean(
        axis=1
    )


def knn_query_distances(
    train_matrix: np.ndarray,
    query_matrix: np.ndarray,
    k: int,
    metric: str,
) -> np.ndarray:
    if len(query_matrix) == 0:
        return np.zeros(
            0,
            dtype=float,
        )

    if train_matrix.shape[0] == 0:
        return np.ones(
            len(query_matrix),
            dtype=float,
        )

    n_neighbors = min(
        k,
        train_matrix.shape[0],
    )

    model = NearestNeighbors(
        metric=metric,
        algorithm="brute",
        n_neighbors=n_neighbors,
    )

    model.fit(
        train_matrix
    )

    distances, _ = model.kneighbors(
        query_matrix
    )

    return distances.mean(
        axis=1
    )


def empirical_percentiles(
    reference: np.ndarray,
    query: np.ndarray,
) -> np.ndarray:
    if reference.size == 0:
        return np.zeros_like(
            query,
            dtype=float,
        )

    sorted_reference = np.sort(
        reference
    )

    ranks = np.searchsorted(
        sorted_reference,
        query,
        side="right",
    )

    return ranks / float(
        sorted_reference.size
    )


def combine_support_score(
    p_bin: np.ndarray,
    p_cont: np.ndarray,
    has_binary: bool,
    has_continuous: bool,
) -> np.ndarray:
    """
    A higher support score means the query compound is better supported
    by the reference chemical space.
    """
    parts: List[np.ndarray] = []

    if has_binary:
        parts.append(
            p_bin
        )

    if has_continuous:
        parts.append(
            p_cont
        )

    if not parts:
        return np.zeros(
            len(p_bin),
            dtype=float,
        )

    stacked = np.vstack(
        parts
    )

    return 1.0 - stacked.mean(
        axis=0
    )


# =========================================================
# Coverage analysis
# =========================================================
def compute_coverage_against_reference(
    reference_name: str,
    train_frame: pd.DataFrame,
    query_name: str,
    query_frame: pd.DataFrame,
    query_metadata_columns: Sequence[str],
    binary_columns: Sequence[str],
    continuous_columns: Sequence[str],
    k: int,
) -> CoverageResult:
    train_binary = prepare_binary_matrix(
        train_frame,
        binary_columns,
    )

    query_binary = prepare_binary_matrix(
        query_frame,
        binary_columns,
    )

    (
        train_continuous,
        query_continuous,
    ) = fit_transform_continuous(
        train_frame,
        query_frame,
        continuous_columns,
    )

    has_binary = (
        len(binary_columns) > 0
    )

    has_continuous = (
        len(continuous_columns) > 0
    )

    if has_binary:
        binary_reference_distances = (
            knn_reference_distances(
                train_binary,
                k=k,
                metric="jaccard",
            )
        )

        d_bin = knn_query_distances(
            train_binary,
            query_binary,
            k=k,
            metric="jaccard",
        )

        p_bin = empirical_percentiles(
            binary_reference_distances,
            d_bin,
        )

    else:
        d_bin = np.zeros(
            len(query_frame),
            dtype=float,
        )

        p_bin = np.zeros(
            len(query_frame),
            dtype=float,
        )

    if has_continuous:
        continuous_reference_distances = (
            knn_reference_distances(
                train_continuous,
                k=k,
                metric="manhattan",
            )
        )

        d_cont = knn_query_distances(
            train_continuous,
            query_continuous,
            k=k,
            metric="manhattan",
        )

        p_cont = empirical_percentiles(
            continuous_reference_distances,
            d_cont,
        )

    else:
        d_cont = np.zeros(
            len(query_frame),
            dtype=float,
        )

        p_cont = np.zeros(
            len(query_frame),
            dtype=float,
        )

    query_scores = metadata_subset(
        query_frame,
        query_metadata_columns,
    )

    query_scores[
        "reference_name"
    ] = reference_name

    query_scores[
        "query_name"
    ] = query_name

    query_scores["d_bin"] = d_bin
    query_scores["d_cont"] = d_cont
    query_scores["p_bin"] = p_bin
    query_scores["p_cont"] = p_cont

    query_scores["support_score"] = (
        combine_support_score(
            p_bin=p_bin,
            p_cont=p_cont,
            has_binary=has_binary,
            has_continuous=has_continuous,
        )
    )

    return CoverageResult(
        reference_name=reference_name,
        query_name=query_name,
        query_scores=query_scores,
    )


def build_db_paired_support_frame(
    db_frame: pd.DataFrame,
    nc1844_to_db: CoverageResult,
    nc4754_to_db: CoverageResult,
) -> pd.DataFrame:
    """
    Merge the support scores of each DB_2166 compound under the BS_1844
    and EX_4754 references into one row.
    """
    base = metadata_subset(
        db_frame,
        OUTPUT_METADATA_COLUMNS,
    )

    nc1844_scores = (
        nc1844_to_db.query_scores.loc[
            :,
            [
                "query_row_index",
                "support_score",
                "p_bin",
                "p_cont",
                "d_bin",
                "d_cont",
            ],
        ]
        .rename(
            columns={
                "support_score": (
                    "support_score_nc1844"
                ),
                "p_bin": "p_bin_nc1844",
                "p_cont": "p_cont_nc1844",
                "d_bin": "d_bin_nc1844",
                "d_cont": "d_cont_nc1844",
            }
        )
    )

    nc4754_scores = (
        nc4754_to_db.query_scores.loc[
            :,
            [
                "query_row_index",
                "support_score",
                "p_bin",
                "p_cont",
                "d_bin",
                "d_cont",
            ],
        ]
        .rename(
            columns={
                "support_score": (
                    "support_score_nc4754"
                ),
                "p_bin": "p_bin_nc4754",
                "p_cont": "p_cont_nc4754",
                "d_bin": "d_bin_nc4754",
                "d_cont": "d_cont_nc4754",
            }
        )
    )

    paired = base.merge(
        nc1844_scores,
        on="query_row_index",
        how="left",
        validate="one_to_one",
    )

    paired = paired.merge(
        nc4754_scores,
        on="query_row_index",
        how="left",
        validate="one_to_one",
    )

    # A positive value means support increased when going from
    # BS_1844 to EX_4754.
    paired["support_gain_expand"] = (
        paired["support_score_nc4754"]
        - paired["support_score_nc1844"]
    )

    paired["gain_direction"] = np.select(
        [
            paired[
                "support_gain_expand"
            ] > 0,
            paired[
                "support_gain_expand"
            ] < 0,
        ],
        [
            "improved",
            "worsened",
        ],
        default="unchanged",
    )

    return paired


# =========================================================
# Plot formatting
# =========================================================
def style_axis(
    ax: plt.Axes,
) -> None:
    ax.grid(
        True,
        alpha=0.18,
        zorder=1,
    )

    ax.set_frame_on(
        True
    )

    for side in [
        "left",
        "right",
        "top",
        "bottom",
    ]:
        ax.spines[
            side
        ].set_visible(
            True
        )

        ax.spines[
            side
        ].set_linewidth(
            1.2
        )

        ax.spines[
            side
        ].set_color(
            "black"
        )

    # Set the x/y tick label font size explicitly to 18.
    ax.tick_params(
        axis="both",
        which="both",
        labelsize=FONT_SIZE,
    )

    ax.set_axisbelow(
        True
    )


# =========================================================
# Compound labels
# =========================================================
def add_target_compound_labels(
    ax: plt.Axes,
    paired_frame: pd.DataFrame,
) -> Tuple[List[str], List[str]]:
    """
    Label the given DrugBank IDs in the empty negative-x area left of the scatter.

    Labeling rules:
    1. Show the DrugBank ID only.
    2. Do not show the compound name.
    3. Do not use a text box or background.
    4. Place labels in the negative-x area, which holds no data points.
    5. Connect each label to its data point with a thin leader line.
    """
    labeled_ids: List[str] = []
    missing_ids: List[str] = []

    if "DrugBank_ID" not in paired_frame.columns:
        return (
            labeled_ids,
            list(TARGET_COMPOUND_IDS),
        )

    plot_frame = paired_frame.copy()

    plot_frame[
        "_drugbank_id_normalized"
    ] = normalize_drugbank_ids(
        plot_frame["DrugBank_ID"]
    )

    target_records: List[
        Dict[str, object]
    ] = []

    for drugbank_id in TARGET_COMPOUND_IDS:
        target_rows = plot_frame.loc[
            plot_frame[
                "_drugbank_id_normalized"
            ].eq(drugbank_id)
        ].copy()

        target_rows[
            "support_score_nc1844"
        ] = pd.to_numeric(
            target_rows[
                "support_score_nc1844"
            ],
            errors="coerce",
        )

        target_rows[
            "support_score_nc4754"
        ] = pd.to_numeric(
            target_rows[
                "support_score_nc4754"
            ],
            errors="coerce",
        )

        target_rows = target_rows.dropna(
            subset=[
                "support_score_nc1844",
                "support_score_nc4754",
            ]
        )

        if target_rows.empty:
            missing_ids.append(
                drugbank_id
            )
            continue

        # When the same DrugBank ID appears more than once,
        # use the first row with valid coordinates.
        target_row = target_rows.iloc[0]

        target_records.append(
            {
                "drugbank_id": drugbank_id,
                "x": float(
                    target_row[
                        "support_score_nc1844"
                    ]
                ),
                "y": float(
                    target_row[
                        "support_score_nc4754"
                    ]
                ),
            }
        )

        labeled_ids.append(
            drugbank_id
        )

    if not target_records:
        return (
            labeled_ids,
            missing_ids,
        )

    # Sort by the y coordinate of the target point, highest first,
    # to reduce crossing leader lines.
    target_records.sort(
        key=lambda record: float(
            record["y"]
        ),
        reverse=True,
    )

    current_left, current_right = (
        ax.get_xlim()
    )

    current_bottom, current_top = (
        ax.get_ylim()
    )

    x_range = (
        current_right
        - current_left
    )

    y_range = (
        current_top
        - current_bottom
    )

    # The support score is never below 0 in principle.
    # Extend the left x limit into negative values as a label-only area.
    new_left = min(
        current_left,
        -0.14 * x_range,
    )

    ax.set_xlim(
        left=new_left,
        right=current_right,
    )

    extended_x_range = (
        current_right
        - new_left
    )

    label_x = (
        new_left
        + 0.012 * extended_x_range
    )

    target_y_values = np.array(
        [
            float(record["y"])
            for record in target_records
        ],
        dtype=float,
    )

    label_top = min(
        current_top
        - 0.04 * y_range,
        float(
            target_y_values.max()
        )
        + 0.08 * y_range,
    )

    label_bottom = max(
        current_bottom
        + 0.04 * y_range,
        float(
            target_y_values.min()
        )
        - 0.08 * y_range,
    )

    minimum_label_span = (
        0.055
        * y_range
        * max(
            len(target_records) - 1,
            1,
        )
    )

    if (
        label_top - label_bottom
        < minimum_label_span
    ):
        center_y = float(
            target_y_values.mean()
        )

        label_top = min(
            current_top
            - 0.04 * y_range,
            center_y
            + minimum_label_span / 2,
        )

        label_bottom = max(
            current_bottom
            + 0.04 * y_range,
            label_top
            - minimum_label_span,
        )

        if (
            label_top - label_bottom
            < minimum_label_span
        ):
            label_top = min(
                current_top
                - 0.04 * y_range,
                label_bottom
                + minimum_label_span,
            )

    label_y_positions = np.linspace(
        label_top,
        label_bottom,
        num=len(target_records),
    )

    for record, label_y in zip(
        target_records,
        label_y_positions,
    ):
        drugbank_id = str(
            record["drugbank_id"]
        )

        point_x = float(
            record["x"]
        )

        point_y = float(
            record["y"]
        )

        ax.annotate(
            drugbank_id,
            xy=(
                point_x,
                point_y,
            ),
            xytext=(
                label_x,
                float(label_y),
            ),
            textcoords="data",
            ha="left",
            va="center",
            fontsize=FONT_SIZE,
            fontweight="normal",
            color="#222222",
            arrowprops={
                "arrowstyle": "-",
                "color": "#666666",
                "linewidth": 0.65,
                "alpha": 0.75,
                "shrinkA": 3,
                "shrinkB": 3,
                "connectionstyle": (
                    "arc3,rad=0"
                ),
            },
            annotation_clip=False,
            zorder=6,
        )

    return (
        labeled_ids,
        missing_ids,
    )


# =========================================================
# Scatter plot
# =========================================================
def save_support_scatter_plot(
    paired_frame: pd.DataFrame,
    output_dir: Path,
) -> Tuple[Path, List[str], List[str]]:
    fig, ax = plt.subplots(
        figsize=(11.5, 8.5)
    )

    scatter = ax.scatter(
        paired_frame[
            "support_score_nc1844"
        ],
        paired_frame[
            "support_score_nc4754"
        ],
        c=paired_frame[
            "support_gain_expand"
        ],
        cmap="coolwarm",
        alpha=0.72,
        s=24,
        edgecolors="none",
        zorder=3,
    )

    min_val = float(
        np.nanmin(
            [
                paired_frame[
                    "support_score_nc1844"
                ].min(),
                paired_frame[
                    "support_score_nc4754"
                ].min(),
            ]
        )
    )

    max_val = float(
        np.nanmax(
            [
                paired_frame[
                    "support_score_nc1844"
                ].max(),
                paired_frame[
                    "support_score_nc4754"
                ].max(),
            ]
        )
    )

    ax.plot(
        [min_val, max_val],
        [min_val, max_val],
        linestyle="--",
        color="black",
        linewidth=1.8,
        zorder=2,
    )

    ax.set_xlabel(
        "Support score under BS_1844",
        fontsize=FONT_SIZE,
    )

    ax.set_ylabel(
        "Support score under EX_4754",
        fontsize=FONT_SIZE,
    )

    ax.set_title(
        "Compound-wise support comparison",
        fontsize=TITLE_SIZE,
        fontweight="bold",
    )

    style_axis(
        ax
    )

    (
        labeled_ids,
        missing_ids,
    ) = add_target_compound_labels(
        ax=ax,
        paired_frame=paired_frame,
    )

    colorbar = plt.colorbar(
        scatter,
        ax=ax,
        pad=0.02,
    )

    colorbar.set_label(
        "Support gain: EX_4754 - BS_1844",
        fontsize=FONT_SIZE,
    )

    # Colorbar tick font size set explicitly to 18.
    colorbar.ax.tick_params(
        axis="both",
        which="both",
        labelsize=FONT_SIZE,
    )

    plt.tight_layout()

    figure_path = (
        output_dir
        / "compound_wise_support_comparison.png"
    )

    plt.savefig(
        figure_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(
        fig
    )

    return (
        figure_path,
        labeled_ids,
        missing_ids,
    )


# =========================================================
# Histogram
# =========================================================
def save_support_gain_histogram(
    paired_frame: pd.DataFrame,
    output_dir: Path,
) -> Path:
    fig, ax = plt.subplots(
        figsize=(9.5, 7.8)
    )

    gains = (
        paired_frame[
            "support_gain_expand"
        ]
        .dropna()
        .to_numpy(dtype=float)
    )

    ax.hist(
        gains,
        bins=40,
        color=COLOR_GAIN,
        alpha=0.82,
        edgecolor="white",
        zorder=3,
    )

    ax.axvline(
        0.0,
        linestyle="--",
        color="black",
        linewidth=1.8,
        zorder=4,
    )

    ax.axvline(
        0.15,
        linestyle=":",
        color="#2f4b7c",
        linewidth=2.0,
        label="Excel cutoff = 0.15",
        zorder=4,
    )

    ax.set_xlabel(
        "Support gain after expansion "
        "(EX_4754 - BS_1844)",
        fontsize=FONT_SIZE,
    )

    ax.set_ylabel(
        "Number of DB_2166 compounds",
        fontsize=FONT_SIZE,
    )

    ax.set_title(
        "Support Improvement",
        fontsize=TITLE_SIZE,
        fontweight="bold",
    )

    ax.legend(
        fontsize=FONT_SIZE,
    )

    style_axis(
        ax
    )

    plt.tight_layout()

    figure_path = (
        output_dir
        / "support_gain_histogram.png"
    )

    plt.savefig(
        figure_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(
        fig
    )

    return figure_path


# =========================================================
# Excel output
# =========================================================
def save_support_gain_excel(
    paired_frame: pd.DataFrame,
    output_dir: Path,
    cutoff: float = 0.15,
) -> Tuple[Path, int]:
    """
    Keep rows with support_gain_expand >= cutoff, sort by
    support_gain_expand in descending order and write an Excel file.
    """
    excel_columns = (
        OUTPUT_METADATA_COLUMNS
        + [
            "support_score_nc1844",
            "support_score_nc4754",
            "support_gain_expand",
        ]
    )

    export_frame = paired_frame.copy()

    export_frame[
        "support_gain_expand"
    ] = pd.to_numeric(
        export_frame[
            "support_gain_expand"
        ],
        errors="coerce",
    )

    export_frame = export_frame.loc[
        export_frame[
            "support_gain_expand"
        ].ge(cutoff)
    ].copy()

    # mergesort is a stable sort.
    export_frame = export_frame.sort_values(
        by="support_gain_expand",
        ascending=False,
        na_position="last",
        kind="mergesort",
    )

    export_frame = export_frame.reindex(
        columns=excel_columns
    )

    cutoff_text = format(
        cutoff,
        "g",
    ).replace(
        ".",
        "p",
    )

    excel_path = (
        output_dir
        / (
            "db2166_support_gains_ge_"
            f"{cutoff_text}.xlsx"
        )
    )

    with pd.ExcelWriter(
        excel_path,
        engine="openpyxl",
    ) as writer:
        export_frame.to_excel(
            writer,
            sheet_name="support_gain",
            index=False,
        )

        worksheet = writer.sheets[
            "support_gain"
        ]

        worksheet.freeze_panes = "A2"

        worksheet.auto_filter.ref = (
            worksheet.dimensions
        )

        for column_cells in worksheet.columns:
            column_letter = (
                column_cells[
                    0
                ].column_letter
            )

            max_length = max(
                len(
                    str(cell.value)
                    if cell.value is not None
                    else ""
                )
                for cell in column_cells
            )

            worksheet.column_dimensions[
                column_letter
            ].width = min(
                max(
                    max_length + 2,
                    12,
                ),
                60,
            )

        score_start_column = (
            len(OUTPUT_METADATA_COLUMNS)
            + 1
        )

        score_end_column = len(
            excel_columns
        )

        for row in worksheet.iter_rows(
            min_row=2,
            min_col=score_start_column,
            max_col=score_end_column,
        ):
            for cell in row:
                cell.number_format = (
                    "0.000000"
                )

    return (
        excel_path,
        len(export_frame),
    )


# =========================================================
# JSON output
# =========================================================
def write_json(
    path: Path,
    payload: Dict[str, object],
) -> None:
    path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


# =========================================================
# Main
# =========================================================
def main() -> None:
    args = parse_args()

    output_dir = Path(
        args.output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    db_raw = read_csv(
        args.db_path
    )

    nc1844_raw = read_csv(
        args.nc1844_path
    )

    nc4754_raw = read_csv(
        args.nc4754_path
    )

    delta_raw = build_delta_set(
        nc1844_raw,
        nc4754_raw,
    )

    if delta_raw.empty:
        raise ValueError(
            "Delta set is empty after "
            "canonical_smiles difference filtering."
        )

    common_feature_columns = (
        identify_common_feature_columns(
            db_raw,
            nc1844_raw,
            nc4754_raw,
        )
    )

    if not common_feature_columns:
        raise ValueError(
            "No common feature columns were found "
            "across BS_1844, EX_4754, and DB_2166."
        )

    db_numeric = coerce_numeric(
        db_raw,
        common_feature_columns,
    )

    nc1844_numeric = coerce_numeric(
        nc1844_raw,
        common_feature_columns,
    )

    nc4754_numeric = coerce_numeric(
        nc4754_raw,
        common_feature_columns,
    )

    delta_numeric = coerce_numeric(
        delta_raw,
        common_feature_columns,
    )

    (
        binary_columns_all,
        continuous_columns_all,
    ) = split_binary_and_continuous(
        [
            db_numeric,
            nc1844_numeric,
            nc4754_numeric,
        ],
        common_feature_columns,
    )

    kept_feature_columns = (
        filter_binary_features(
            nc1844_frame=nc1844_numeric,
            delta_frame=delta_numeric,
            binary_columns=(
                binary_columns_all
            ),
            continuous_columns=(
                continuous_columns_all
            ),
            threshold=(
                args.quasi_constant_threshold
            ),
        )
    )

    binary_columns = [
        column
        for column in kept_feature_columns
        if column in binary_columns_all
    ]

    continuous_columns = [
        column
        for column in kept_feature_columns
        if column in continuous_columns_all
    ]

    nc1844_frame = nc1844_raw.copy()
    nc4754_frame = nc4754_raw.copy()
    db_frame = db_raw.copy()

    for column in kept_feature_columns:
        nc1844_frame[
            column
        ] = pd.to_numeric(
            nc1844_frame[column],
            errors="coerce",
        )

        nc4754_frame[
            column
        ] = pd.to_numeric(
            nc4754_frame[column],
            errors="coerce",
        )

        db_frame[
            column
        ] = pd.to_numeric(
            db_frame[column],
            errors="coerce",
        )

    nc1844_to_db = (
        compute_coverage_against_reference(
            reference_name="BS_1844",
            train_frame=nc1844_frame,
            query_name="DB_2166",
            query_frame=db_frame,
            query_metadata_columns=(
                OUTPUT_METADATA_COLUMNS
            ),
            binary_columns=binary_columns,
            continuous_columns=(
                continuous_columns
            ),
            k=args.knn_k,
        )
    )

    nc4754_to_db = (
        compute_coverage_against_reference(
            reference_name="EX_4754",
            train_frame=nc4754_frame,
            query_name="DB_2166",
            query_frame=db_frame,
            query_metadata_columns=(
                OUTPUT_METADATA_COLUMNS
            ),
            binary_columns=binary_columns,
            continuous_columns=(
                continuous_columns
            ),
            k=args.knn_k,
        )
    )

    paired_frame = (
        build_db_paired_support_frame(
            db_frame=db_frame,
            nc1844_to_db=nc1844_to_db,
            nc4754_to_db=nc4754_to_db,
        )
    )

    (
        scatter_png,
        labeled_compound_ids,
        missing_compound_ids,
    ) = save_support_scatter_plot(
        paired_frame=paired_frame,
        output_dir=output_dir,
    )

    histogram_png = (
        save_support_gain_histogram(
            paired_frame=paired_frame,
            output_dir=output_dir,
        )
    )

    (
        support_gain_excel,
        exported_row_count,
    ) = save_support_gain_excel(
        paired_frame=paired_frame,
        output_dir=output_dir,
        cutoff=args.support_gain_cutoff,
    )

    saved_files: Dict[str, str] = {
        "compound_wise_support_comparison": str(
            scatter_png
        ),
        "support_gain_histogram": str(
            histogram_png
        ),
        "support_gain_excel": str(
            support_gain_excel
        ),
    }

    manifest = {
        "db_path": args.db_path,
        "nc1844_path": args.nc1844_path,
        "nc4754_path": args.nc4754_path,
        "output_dir": args.output_dir,
        "analysis_type": (
            "AD-only support comparison "
            "with Excel output"
        ),
        "delta_definition_for_feature_filtering": (
            "delta_set = rows in EX_4754 whose "
            "canonical_smiles are not present "
            "in BS_1844"
        ),
        "common_feature_count_before_filter": int(
            len(common_feature_columns)
        ),
        "feature_count_after_filter": int(
            len(kept_feature_columns)
        ),
        "binary_feature_count": int(
            len(binary_columns)
        ),
        "continuous_feature_count": int(
            len(continuous_columns)
        ),
        "support_score_definition": (
            "1 - mean("
            "empirical_percentile_of_binary_knn_distance, "
            "empirical_percentile_of_continuous_knn_distance"
            "); higher is better"
        ),
        "support_gain_definition": (
            "support_score_nc4754 "
            "- support_score_nc1844"
        ),
        "support_gain_cutoff": float(
            args.support_gain_cutoff
        ),
        "excel_sort_order": (
            "support_gain_expand descending"
        ),
        "excel_exported_row_count": int(
            exported_row_count
        ),
        "excel_columns": (
            OUTPUT_METADATA_COLUMNS
            + [
                "support_score_nc1844",
                "support_score_nc4754",
                "support_gain_expand",
            ]
        ),
        "plot_font_settings": {
            "general_font_size": FONT_SIZE,
            "title_font_size": TITLE_SIZE,
            "title_fontweight": "bold",
            "axis_tick_font_size": FONT_SIZE,
            "colorbar_tick_font_size": FONT_SIZE,
            "legend_font_size": FONT_SIZE,
            "annotation_font_size": FONT_SIZE,
        },
        "scatter_label_method": (
            "DrugBank ID only; no compound name; "
            "no label box; labels placed in the "
            "negative-x empty region with leader lines"
        ),
        "requested_compound_labels": list(
            TARGET_COMPOUND_IDS
        ),
        "successfully_labeled_drugbank_ids": (
            labeled_compound_ids
        ),
        "missing_label_drugbank_ids": (
            missing_compound_ids
        ),
        "saved_files": saved_files,
    }

    write_json(
        output_dir / "run_manifest.json",
        manifest,
    )


if __name__ == "__main__":
    main()