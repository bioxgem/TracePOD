# PCA + t-SNE pairwise plots
from __future__ import annotations

import argparse
import json
from pathlib import Path

# Paths are resolved relative to the repository root so the code runs anywhere.
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data"

from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.impute import SimpleImputer
from sklearn.manifold import TSNE
from sklearn.preprocessing import RobustScaler, StandardScaler


BASE_DIR = Path(f"{DATA_ROOT}/AD_analysis")
DEFAULT_DB_PATH = BASE_DIR / "db_2166_old_all.csv"
DEFAULT_NC1844_PATH = BASE_DIR / "nc_1844_old_all.csv"
DEFAULT_NC4754_PATH = BASE_DIR / "nc_4754_old_all.csv"
DEFAULT_OUTPUT_DIR = BASE_DIR / "pca_tsne_outputs_label_2166"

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

METADATA_COLUMNS = [
    "casrn",
    "dtxsid",
    "DrugBank_ID",
    "name",
    "Name",
    "canonical_smiles",
]

DATASET_COLORS = {
    "BS_1844": "#4e79a7",
    "EX_4754": "#59a14f",
    "delta_set": "#76b7b2",
    "DB_2166": "#f28e2b",
}

PLOT_FONT_SIZE = 18
PLOT_TITLE_SIZE = 20

TARGET_DRUGBANK_IDS = [
    "DB11233",
    "DB15926",
    "DB15555",
    "DB09460",
    "DB14509",
    "DB00225"
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Standalone PCA and t-SNE pairwise analysis for "
            "BS_1844, EX_4754, delta_set, and DB_2166."
        )
    )

    parser.add_argument(
        "--db-path",
        default=str(DEFAULT_DB_PATH),
    )
    parser.add_argument(
        "--nc1844-path",
        default=str(DEFAULT_NC1844_PATH),
    )
    parser.add_argument(
        "--nc4754-path",
        default=str(DEFAULT_NC4754_PATH),
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
    )
    parser.add_argument(
        "--binary-quasi-constant-threshold",
        type=float,
        default=0.995,
    )
    parser.add_argument(
        "--svd-components",
        type=int,
        default=50,
    )
    parser.add_argument(
        "--pca-components",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--tsne-perplexity",
        type=float,
        default=30.0,
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--skip-quasi-constant-filter",
        action="store_true",
        help=(
            "Keep all common binary features instead of removing "
            "quasi-constant training-set features."
        ),
    )

    args, _ = parser.parse_known_args()
    return args


def read_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(
        path,
        low_memory=False,
    )


def metadata_subset(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    available_columns = [
        column
        for column in METADATA_COLUMNS
        if column in frame.columns
    ]

    return frame[
        available_columns
    ].copy()


def identify_common_feature_columns(
    frames: Sequence[pd.DataFrame],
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


def coerce_numeric(
    frame: pd.DataFrame,
    columns: Sequence[str],
) -> pd.DataFrame:
    numeric_frame = frame.copy()

    for column in columns:
        numeric_frame[column] = pd.to_numeric(
            numeric_frame[column],
            errors="coerce",
        )

    return numeric_frame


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

    for column in feature_columns:
        unique_values = set(
            combined[column]
            .dropna()
            .unique()
            .tolist()
        )

        if unique_values.issubset(
            {
                0,
                1,
                0.0,
                1.0,
                False,
                True,
            }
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
    non_missing = series.dropna()

    if non_missing.empty:
        return 1.0, 1.0

    zero_ratio = float(
        non_missing.eq(0).mean()
    )
    one_ratio = float(
        non_missing.eq(1).mean()
    )

    return (
        zero_ratio,
        one_ratio,
    )


def filter_quasi_constant_binary_features(
    nc1844_frame: pd.DataFrame,
    nc4754_frame: pd.DataFrame,
    binary_columns: Sequence[str],
    threshold: float,
) -> Tuple[List[str], pd.DataFrame]:
    kept_binary: List[str] = []
    records: List[Dict[str, object]] = []

    for column in binary_columns:
        nc1844_zero, nc1844_one = (
            constant_ratio_report(
                nc1844_frame[column]
            )
        )

        nc4754_zero, nc4754_one = (
            constant_ratio_report(
                nc4754_frame[column]
            )
        )

        remove = (
            (
                nc1844_zero > threshold
                or nc1844_one > threshold
            )
            and (
                nc4754_zero > threshold
                or nc4754_one > threshold
            )
        )

        if not remove:
            kept_binary.append(
                column
            )

        records.append(
            {
                "feature": column,
                "feature_type": "binary",
                "nc1844_zero_ratio": nc1844_zero,
                "nc1844_one_ratio": nc1844_one,
                "nc4754_zero_ratio": nc4754_zero,
                "nc4754_one_ratio": nc4754_one,
                "status": (
                    "removed_quasi_constant_in_both_training_sets"
                    if remove
                    else "kept"
                ),
            }
        )

    return (
        kept_binary,
        pd.DataFrame(records),
    )


def normalize_canonical_smiles(
    series: pd.Series,
) -> pd.Series:
    normalized = (
        series
        .astype("string")
        .str.strip()
    )

    normalized = normalized.mask(
        normalized.eq("")
    )

    return normalized


def build_delta_set(
    nc4754_frame: pd.DataFrame,
    nc1844_frame: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if (
        "canonical_smiles"
        not in nc4754_frame.columns
        or "canonical_smiles"
        not in nc1844_frame.columns
    ):
        raise KeyError(
            "Both EX_4754 and BS_1844 must contain "
            "the canonical_smiles column."
        )

    nc1844_smiles = normalize_canonical_smiles(
        nc1844_frame["canonical_smiles"]
    )

    nc4754_smiles = normalize_canonical_smiles(
        nc4754_frame["canonical_smiles"]
    )

    nc1844_smiles_set = set(
        nc1844_smiles
        .dropna()
        .tolist()
    )

    overlap_mask = (
        nc4754_smiles.notna()
        & nc4754_smiles.isin(
            nc1844_smiles_set
        )
    )

    delta_frame = (
        nc4754_frame
        .loc[~overlap_mask]
        .copy()
        .reset_index(drop=True)
    )

    delta_smiles = normalize_canonical_smiles(
        delta_frame["canonical_smiles"]
    )

    summary = pd.DataFrame(
        [
            {
                "source_dataset": "EX_4754",
                "total_rows": len(
                    nc4754_frame
                ),
                "rows_removed_due_to_overlap_with_BS_1844": int(
                    overlap_mask.sum()
                ),
                "rows_retained_in_delta_set": len(
                    delta_frame
                ),
                "rows_with_missing_canonical_smiles_retained": int(
                    (
                        ~overlap_mask
                        & nc4754_smiles.isna()
                    ).sum()
                ),
                "BS_1844_unique_canonical_smiles": int(
                    nc1844_smiles.nunique(
                        dropna=True
                    )
                ),
                "overlap_unique_canonical_smiles": int(
                    nc4754_smiles[
                        overlap_mask
                    ].nunique(
                        dropna=True
                    )
                ),
                "delta_set_unique_canonical_smiles": int(
                    delta_smiles.nunique(
                        dropna=True
                    )
                ),
            }
        ]
    )

    return (
        delta_frame,
        summary,
    )


def prepare_binary_matrices(
    frames: Sequence[pd.DataFrame],
    binary_columns: Sequence[str],
    svd_components: int,
    random_state: int,
) -> Tuple[List[np.ndarray], int]:
    if not binary_columns:
        empty_matrices = [
            np.zeros(
                (len(frame), 0),
                dtype=float,
            )
            for frame in frames
        ]

        return (
            empty_matrices,
            0,
        )

    matrices = [
        np.where(
            frame.loc[:, binary_columns]
            .fillna(0)
            .to_numpy(dtype=float)
            >= 0.5,
            1.0,
            0.0,
        )
        for frame in frames
    ]

    stacked = np.vstack(
        matrices
    )

    n_components = min(
        svd_components,
        stacked.shape[0] - 1,
        stacked.shape[1] - 1,
    )

    if n_components < 1:
        return (
            matrices,
            stacked.shape[1],
        )

    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
    )

    stacked_reduced = svd.fit_transform(
        stacked
    )

    reduced_matrices: List[np.ndarray] = []
    start = 0

    for matrix in matrices:
        stop = start + len(matrix)

        reduced_matrices.append(
            stacked_reduced[start:stop]
        )

        start = stop

    return (
        reduced_matrices,
        n_components,
    )


def prepare_continuous_matrices(
    frames: Sequence[pd.DataFrame],
    continuous_columns: Sequence[str],
) -> List[np.ndarray]:
    if not continuous_columns:
        return [
            np.zeros(
                (len(frame), 0),
                dtype=float,
            )
            for frame in frames
        ]

    combined = pd.concat(
        [
            frame.loc[:, continuous_columns]
            for frame in frames
        ],
        axis=0,
        ignore_index=True,
    )

    imputer = SimpleImputer(
        strategy="median"
    )

    scaler = RobustScaler()

    combined_imputed = (
        imputer.fit_transform(
            combined
        )
    )

    combined_scaled = (
        scaler.fit_transform(
            combined_imputed
        )
    )

    matrices: List[np.ndarray] = []
    start = 0

    for frame in frames:
        stop = start + len(frame)

        matrices.append(
            combined_scaled[start:stop]
        )

        start = stop

    return matrices


def combine_feature_blocks(
    binary_matrices: Sequence[np.ndarray],
    continuous_matrices: Sequence[np.ndarray],
) -> Tuple[List[np.ndarray], np.ndarray]:
    combined_matrices = [
        np.hstack(
            [
                binary_matrix,
                continuous_matrix,
            ]
        )
        for binary_matrix, continuous_matrix in zip(
            binary_matrices,
            continuous_matrices,
        )
    ]

    stacked = np.vstack(
        combined_matrices
    )

    if stacked.shape[1] == 0:
        stacked = np.zeros(
            (
                stacked.shape[0],
                2,
            ),
            dtype=float,
        )

        combined_matrices = [
            np.zeros(
                (
                    len(matrix),
                    2,
                ),
                dtype=float,
            )
            for matrix in combined_matrices
        ]

    standardized = (
        StandardScaler()
        .fit_transform(stacked)
    )

    return (
        combined_matrices,
        standardized,
    )


def build_coordinates_frame(
    standardized_matrix: np.ndarray,
    dataset_frames: Sequence[pd.DataFrame],
    dataset_names: Sequence[str],
    pca_components: int,
    tsne_perplexity: float,
    random_state: int,
) -> Tuple[pd.DataFrame, PCA]:
    if standardized_matrix.shape[0] < 2:
        raise ValueError(
            "At least 2 samples are required "
            "to compute PCA/t-SNE."
        )

    if standardized_matrix.shape[1] < 2:
        padding = np.zeros(
            (
                standardized_matrix.shape[0],
                2 - standardized_matrix.shape[1],
            ),
            dtype=float,
        )

        standardized_matrix = np.hstack(
            [
                standardized_matrix,
                padding,
            ]
        )

    max_pca_components = min(
        pca_components,
        standardized_matrix.shape[0],
        standardized_matrix.shape[1],
    )

    max_pca_components = max(
        2,
        max_pca_components,
    )

    pca = PCA(
        n_components=max_pca_components,
        random_state=random_state,
    )

    pca_scores = pca.fit_transform(
        standardized_matrix
    )

    n_samples = (
        standardized_matrix.shape[0]
    )

    max_allowed_perplexity = max(
        1.0,
        float(n_samples - 1),
    )

    heuristic_perplexity = (
        max(
            5.0,
            (n_samples - 1) / 3.0,
        )
        if n_samples > 3
        else 1.0
    )

    adjusted_perplexity = min(
        tsne_perplexity,
        heuristic_perplexity,
        max_allowed_perplexity,
    )

    adjusted_perplexity = (
        max(
            2.0,
            adjusted_perplexity,
        )
        if n_samples > 2
        else 1.0
    )

    tsne = TSNE(
        n_components=2,
        perplexity=adjusted_perplexity,
        init="pca",
        learning_rate="auto",
        random_state=random_state,
    )

    tsne_scores = tsne.fit_transform(
        standardized_matrix
    )

    rows: List[pd.DataFrame] = []
    start = 0

    for frame, dataset_name in zip(
        dataset_frames,
        dataset_names,
    ):
        stop = start + len(frame)

        meta = metadata_subset(
            frame
        )

        meta["dataset"] = dataset_name

        meta["PCA1"] = pca_scores[
            start:stop,
            0,
        ]

        meta["PCA2"] = pca_scores[
            start:stop,
            1,
        ]

        for component_idx in range(
            2,
            max_pca_components,
        ):
            meta[
                f"PCA{component_idx + 1}"
            ] = pca_scores[
                start:stop,
                component_idx,
            ]

        meta["TSNE1"] = tsne_scores[
            start:stop,
            0,
        ]

        meta["TSNE2"] = tsne_scores[
            start:stop,
            1,
        ]

        rows.append(meta)
        start = stop

    coordinates = pd.concat(
        rows,
        axis=0,
        ignore_index=True,
    )

    return (
        coordinates,
        pca,
    )


def distribute_label_positions(
    desired_positions: Sequence[float],
    minimum_position: float,
    maximum_position: float,
    minimum_gap: float = 0.10,
) -> List[float]:
    """
    Adjust axes-relative label positions so that adjacent labels
    maintain a minimum vertical distance.
    """
    if not desired_positions:
        return []

    adjusted = sorted(
        float(
            np.clip(
                position,
                minimum_position,
                maximum_position,
            )
        )
        for position in desired_positions
    )

    for index in range(
        1,
        len(adjusted),
    ):
        required_position = (
            adjusted[index - 1]
            + minimum_gap
        )

        if adjusted[index] < required_position:
            adjusted[index] = required_position

    upper_overflow = (
        adjusted[-1]
        - maximum_position
    )

    if upper_overflow > 0:
        adjusted = [
            position - upper_overflow
            for position in adjusted
        ]

    for index in range(
        len(adjusted) - 2,
        -1,
        -1,
    ):
        required_position = (
            adjusted[index + 1]
            - minimum_gap
        )

        if adjusted[index] > required_position:
            adjusted[index] = required_position

    lower_overflow = (
        minimum_position
        - adjusted[0]
    )

    if lower_overflow > 0:
        adjusted = [
            position + lower_overflow
            for position in adjusted
        ]

    return adjusted


def annotate_target_compounds(
    ax: plt.Axes,
    coordinates: pd.DataFrame,
    x_column: str,
    y_column: str,
) -> None:
    """
    Place selected DrugBank ID labels outside the plotting area.

    Labels are placed outside the left or right border, so the text
    cannot cover scatter points. Vertical positions are adjusted to
    prevent labels from overlapping each other.
    """
    if "DrugBank_ID" not in coordinates.columns:
        return

    normalized_ids = (
        coordinates["DrugBank_ID"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    target_records: List[Dict[str, object]] = []

    for drugbank_id in TARGET_DRUGBANK_IDS:
        target_rows = coordinates.loc[
            normalized_ids.eq(
                drugbank_id
            )
        ]

        if target_rows.empty:
            continue

        for _, row in target_rows.iterrows():
            x_value = row[x_column]
            y_value = row[y_column]

            if (
                pd.isna(x_value)
                or pd.isna(y_value)
            ):
                continue

            target_records.append(
                {
                    "label": drugbank_id,
                    "x": float(x_value),
                    "y": float(y_value),
                }
            )

    if not target_records:
        return

    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()

    x_midpoint = (
        x_min + x_max
    ) / 2.0

    y_range = y_max - y_min

    if y_range == 0:
        y_range = 1.0

    left_records: List[Dict[str, object]] = []
    right_records: List[Dict[str, object]] = []

    for record in target_records:
        desired_y = (
            float(record["y"]) - y_min
        ) / y_range

        record["desired_y"] = float(
            np.clip(
                desired_y,
                0.08,
                0.92,
            )
        )

        if float(record["x"]) < x_midpoint:
            left_records.append(
                record
            )
        else:
            right_records.append(
                record
            )

    for side, records in [
        ("left", left_records),
        ("right", right_records),
    ]:
        if not records:
            continue

        records.sort(
            key=lambda item: float(
                item["desired_y"]
            )
        )

        adjusted_positions = (
            distribute_label_positions(
                desired_positions=[
                    float(record["desired_y"])
                    for record in records
                ],
                minimum_position=0.08,
                maximum_position=0.92,
                minimum_gap=0.10,
            )
        )

        for record, label_y in zip(
            records,
            adjusted_positions,
        ):
            if side == "left":
                label_x = -0.04
                horizontal_alignment = "right"
            else:
                label_x = 1.04
                horizontal_alignment = "left"

            ax.annotate(
                str(record["label"]),
                xy=(
                    float(record["x"]),
                    float(record["y"]),
                ),
                xycoords="data",
                xytext=(
                    label_x,
                    label_y,
                ),
                textcoords="axes fraction",
                ha=horizontal_alignment,
                va="center",
                fontsize=PLOT_FONT_SIZE,
                fontweight="normal",
                color="black",
                arrowprops={
                    "arrowstyle": "-",
                    "color": "black",
                    "linewidth": 0.8,
                    "shrinkA": 2,
                    "shrinkB": 1,
                    "connectionstyle": "arc3,rad=0",
                },
                annotation_clip=False,
                clip_on=False,
                zorder=21,
            )


def plot_pairwise_panel(
    coordinates: pd.DataFrame,
    x_column: str,
    y_column: str,
    output_path: Path,
    title_prefix: str,
) -> None:
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(18, 6.5),
        sharex=True,
        sharey=True,
    )

    pair_configs = [
        (
            "BS_1844",
            "DB_2166",
        ),
        (
            "EX_4754",
            "DB_2166",
        ),
    ]

    for ax, (
        reference_name,
        external_name,
    ) in zip(
        axes,
        pair_configs,
    ):
        subset = coordinates[
            coordinates["dataset"].isin(
                [
                    reference_name,
                    external_name,
                ]
            )
        ]

        draw_order = [
            external_name,
            reference_name,
        ]

        for draw_idx, dataset_name in enumerate(
            draw_order,
            start=1,
        ):
            group = subset[
                subset["dataset"]
                == dataset_name
            ]

            if group.empty:
                continue

            ax.scatter(
                group[x_column],
                group[y_column],
                s=18,
                alpha=0.65,
                label=dataset_name,
                color=DATASET_COLORS.get(
                    dataset_name
                ),
                zorder=draw_idx,
            )

        ax.set_title(
            f"{reference_name} vs {external_name}",
            fontsize=PLOT_TITLE_SIZE,
            fontweight="bold",
        )
        ax.set_xlabel(
            x_column,
            fontsize=PLOT_FONT_SIZE,
        )
        ax.set_ylabel(
            y_column,
            fontsize=PLOT_FONT_SIZE,
        )
        ax.tick_params(
            axis="both",
            which="major",
            labelsize=PLOT_FONT_SIZE,
        )

        ax.legend(
            loc="upper right",
            fontsize=PLOT_FONT_SIZE,
        )

        annotate_target_compounds(
            ax=ax,
            coordinates=subset,
            x_column=x_column,
            y_column=y_column,
        )

    fig.suptitle(
        title_prefix,
        y=0.97,
        fontsize=PLOT_TITLE_SIZE,
        fontweight="bold",
    )

    fig.subplots_adjust(
        left=0.08,
        right=0.92,
        bottom=0.12,
        top=0.86,
        wspace=0.38,
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
        pad_inches=0.25,
    )

    plt.close(fig)


def write_json(
    path: Path,
    payload: Dict[str, object],
) -> None:
    path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=True,
        ),
        encoding="utf-8",
    )


def build_summary_frame(
    dataset_frames: Sequence[pd.DataFrame],
    dataset_names: Sequence[str],
    kept_feature_columns: Sequence[str],
    kept_binary_columns: Sequence[str],
    continuous_columns: Sequence[str],
    binary_embedding_dimension: int,
) -> pd.DataFrame:
    summary = pd.DataFrame(
        [
            {
                "dataset": dataset_name,
                "n_samples": len(frame),
            }
            for frame, dataset_name in zip(
                dataset_frames,
                dataset_names,
            )
        ]
    )

    summary["n_features_used"] = len(
        kept_feature_columns
    )

    summary["n_binary_features"] = len(
        kept_binary_columns
    )

    summary["n_continuous_features"] = len(
        continuous_columns
    )

    summary["binary_embedding_dimension"] = (
        binary_embedding_dimension
    )

    return summary


def run_projection(
    dataset_frames: Sequence[pd.DataFrame],
    dataset_names: Sequence[str],
    kept_binary_columns: Sequence[str],
    continuous_columns: Sequence[str],
    pca_components: int,
    tsne_perplexity: float,
    svd_components: int,
    random_state: int,
) -> Tuple[pd.DataFrame, PCA, int]:
    (
        binary_matrices,
        binary_embedding_dimension,
    ) = prepare_binary_matrices(
        frames=dataset_frames,
        binary_columns=kept_binary_columns,
        svd_components=svd_components,
        random_state=random_state,
    )

    continuous_matrices = (
        prepare_continuous_matrices(
            frames=dataset_frames,
            continuous_columns=continuous_columns,
        )
    )

    _, standardized_matrix = (
        combine_feature_blocks(
            binary_matrices,
            continuous_matrices,
        )
    )

    coordinates, pca = (
        build_coordinates_frame(
            standardized_matrix=standardized_matrix,
            dataset_frames=dataset_frames,
            dataset_names=dataset_names,
            pca_components=pca_components,
            tsne_perplexity=tsne_perplexity,
            random_state=random_state,
        )
    )

    return (
        coordinates,
        pca,
        binary_embedding_dimension,
    )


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

    (
        delta_set_raw,
        delta_filter_summary,
    ) = build_delta_set(
        nc4754_raw,
        nc1844_raw,
    )

    if delta_set_raw.empty:
        raise ValueError(
            "delta_set is empty after removing EX_4754 rows "
            "whose canonical_smiles overlap with BS_1844."
        )

    common_feature_columns = (
        identify_common_feature_columns(
            [
                db_raw,
                nc1844_raw,
                nc4754_raw,
            ]
        )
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

    (
        binary_columns_all,
        continuous_columns,
    ) = split_binary_and_continuous(
        [
            db_numeric,
            nc1844_numeric,
            nc4754_numeric,
        ],
        common_feature_columns,
    )

    if args.skip_quasi_constant_filter:
        kept_binary_columns = (
            binary_columns_all
        )

        binary_manifest = pd.DataFrame(
            {
                "feature": binary_columns_all,
                "feature_type": "binary",
                "status": "kept_without_filter",
            }
        )
    else:
        (
            kept_binary_columns,
            binary_manifest,
        ) = filter_quasi_constant_binary_features(
            nc1844_frame=nc1844_numeric,
            nc4754_frame=nc4754_numeric,
            binary_columns=binary_columns_all,
            threshold=(
                args.binary_quasi_constant_threshold
            ),
        )

    kept_feature_columns = (
        kept_binary_columns
        + continuous_columns
    )

    feature_manifest = pd.concat(
        [
            binary_manifest,
            pd.DataFrame(
                {
                    "feature": continuous_columns,
                    "feature_type": "continuous",
                    "status": "kept",
                }
            ),
        ],
        axis=0,
        ignore_index=True,
    )

    feature_manifest = (
        feature_manifest
        .sort_values(
            [
                "feature_type",
                "feature",
            ]
        )
        .reset_index(drop=True)
    )

    feature_manifest_path = (
        output_dir
        / "feature_filter_manifest.csv"
    )

    feature_manifest.to_csv(
        feature_manifest_path,
        index=False,
    )

    for frame in [
        db_raw,
        nc1844_raw,
        nc4754_raw,
        delta_set_raw,
    ]:
        for column in kept_feature_columns:
            frame[column] = pd.to_numeric(
                frame[column],
                errors="coerce",
            )

    full_dataset_frames = [
        nc1844_raw,
        nc4754_raw,
        db_raw,
    ]

    full_dataset_names = [
        "BS_1844",
        "EX_4754",
        "DB_2166",
    ]

    (
        full_coordinates,
        _full_pca,
        full_binary_embedding_dimension,
    ) = run_projection(
        dataset_frames=full_dataset_frames,
        dataset_names=full_dataset_names,
        kept_binary_columns=kept_binary_columns,
        continuous_columns=continuous_columns,
        pca_components=args.pca_components,
        tsne_perplexity=args.tsne_perplexity,
        svd_components=args.svd_components,
        random_state=args.random_state,
    )

    full_coordinates_path = (
        output_dir
        / "pca_tsne_coordinates.csv"
    )

    full_coordinates.to_csv(
        full_coordinates_path,
        index=False,
    )

    full_summary = build_summary_frame(
        dataset_frames=full_dataset_frames,
        dataset_names=full_dataset_names,
        kept_feature_columns=kept_feature_columns,
        kept_binary_columns=kept_binary_columns,
        continuous_columns=continuous_columns,
        binary_embedding_dimension=(
            full_binary_embedding_dimension
        ),
    )

    full_summary_path = (
        output_dir
        / "pca_tsne_summary.csv"
    )

    full_summary.to_csv(
        full_summary_path,
        index=False,
    )

    delta_dataset_frames = [
        nc1844_raw,
        delta_set_raw,
        db_raw,
    ]

    delta_dataset_names = [
        "BS_1844",
        "delta_set",
        "DB_2166",
    ]

    (
        delta_coordinates,
        _delta_pca,
        delta_binary_embedding_dimension,
    ) = run_projection(
        dataset_frames=delta_dataset_frames,
        dataset_names=delta_dataset_names,
        kept_binary_columns=kept_binary_columns,
        continuous_columns=continuous_columns,
        pca_components=args.pca_components,
        tsne_perplexity=args.tsne_perplexity,
        svd_components=args.svd_components,
        random_state=args.random_state,
    )

    delta_set_path = (
        output_dir
        / "delta_set_from_nc4754_excluding_nc1844.csv"
    )

    delta_set_raw.to_csv(
        delta_set_path,
        index=False,
    )

    delta_filter_summary_path = (
        output_dir
        / "delta_set_filter_summary.csv"
    )

    delta_filter_summary.to_csv(
        delta_filter_summary_path,
        index=False,
    )

    delta_coordinates_path = (
        output_dir
        / "pca_tsne_coordinates_delta_set.csv"
    )

    delta_coordinates.to_csv(
        delta_coordinates_path,
        index=False,
    )

    delta_summary = build_summary_frame(
        dataset_frames=delta_dataset_frames,
        dataset_names=delta_dataset_names,
        kept_feature_columns=kept_feature_columns,
        kept_binary_columns=kept_binary_columns,
        continuous_columns=continuous_columns,
        binary_embedding_dimension=(
            delta_binary_embedding_dimension
        ),
    )

    delta_summary_path = (
        output_dir
        / "pca_tsne_summary_delta_set.csv"
    )

    delta_summary.to_csv(
        delta_summary_path,
        index=False,
    )

    # Only these two pairwise images are generated.
    pca_pairwise_path = (
        output_dir
        / "pca_pairwise_vs_db2166.png"
    )

    tsne_pairwise_path = (
        output_dir
        / "tsne_pairwise_vs_db2166.png"
    )

    plot_pairwise_panel(
        coordinates=full_coordinates,
        x_column="PCA1",
        y_column="PCA2",
        output_path=pca_pairwise_path,
        title_prefix=(
            "PCA pairwise comparison with DB_2166"
        ),
    )

    plot_pairwise_panel(
        coordinates=full_coordinates,
        x_column="TSNE1",
        y_column="TSNE2",
        output_path=tsne_pairwise_path,
        title_prefix=(
            "t-SNE pairwise comparison with DB_2166"
        ),
    )

    manifest = {
        "db_path": args.db_path,
        "nc1844_path": args.nc1844_path,
        "nc4754_path": args.nc4754_path,
        "output_dir": str(output_dir),
        "common_feature_count_before_filter": len(
            common_feature_columns
        ),
        "feature_count_after_filter": len(
            kept_feature_columns
        ),
        "binary_feature_count": len(
            kept_binary_columns
        ),
        "continuous_feature_count": len(
            continuous_columns
        ),
        "delta_set_rows": len(
            delta_set_raw
        ),
        "labeled_drugbank_ids": (
            TARGET_DRUGBANK_IDS
        ),
        "label_fontsize": PLOT_FONT_SIZE,
        "title_fontsize": PLOT_TITLE_SIZE,
        "title_fontweight": "bold",
        "saved_files": {
            "feature_manifest": str(
                feature_manifest_path
            ),
            "full_coordinates_csv": str(
                full_coordinates_path
            ),
            "full_summary_csv": str(
                full_summary_path
            ),
            "delta_set_csv": str(
                delta_set_path
            ),
            "delta_filter_summary_csv": str(
                delta_filter_summary_path
            ),
            "delta_coordinates_csv": str(
                delta_coordinates_path
            ),
            "delta_summary_csv": str(
                delta_summary_path
            ),
            "pairwise_plots": [
                str(pca_pairwise_path),
                str(tsne_pairwise_path),
            ],
        },
    }

    write_json(
        output_dir / "run_manifest.json",
        manifest,
    )


if __name__ == "__main__":
    main()
