# SHAP beeswarm for manually selected features
"""
Ranking and plot order:
    mean_abs_shap_nonzero
    = sum(abs(SHAP) where feature is non-missing and != 0)
      / number of compounds meeting that condition

Plot:
    1. Candidate features are specified with PLOT_FEATURES.
    2. The number of plotted features is controlled by N_FEATURES.
    3. Plot order follows mean_abs_shap_nonzero from high to low.
    4. All non-missing feature values are plotted, including 0.

Labels:
    feature_name (n = number of non-missing, nonzero compounds)

Colors:
    1. Each feature is normalized independently.
    2. Low is defined by that feature's lower percentile.
    3. High is defined by that feature's upper percentile.
    4. Values outside the percentile range are clipped.
    5. Other features do not affect the color normalization.
"""

from pathlib import Path

# Paths are resolved relative to the repository root so the code runs anywhere.
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data"


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable


# =========================================================
# Paths
# =========================================================
BASE_DIR = Path(
    f"{DATA_ROOT}/rf_final_model/nc_4754_oof_shap"
)

FEATURE_MATRIX_CSV = (
    BASE_DIR
    / "oof_selected_feature_matrix.csv"
)

SHAP_MATRIX_CSV = (
    BASE_DIR
    / "oof_shap_matrix.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "oof_shap_summary_graphs"
)


# =========================================================
# Settings
# =========================================================

# Number of features to plot.
N_FEATURES = 18

# Features to plot.
# The input order does not affect the plot order;
# features are sorted by mean_abs_shap_nonzero, largest first.
PLOT_FEATURES = [
"193_1688374977",
#"192_984189120",
"116_1026928756",
"AC_S_total",
"AC_P_total",
#"97_1026654305",
"Ro5_MolWt",
"#PUBCHEM_61",
"AC_X_total",
"AC_O_on_other",
"#CHECKMOL_61",
"Ro5_LogP",
"#CHECKMOL_32",
"#CHECKMOL_29",
"#CHECKMOL_75",
"#CHECKMOL_161",
"#RING_8",
"#PUBCHEM_40",
"#PUBCHEM_107",
"#PUBCHEM_49"
]

RANDOM_SEED = 42
SWARM_BINS = 80

# Each feature uses its own 5th and 95th percentile for coloring.
COLOR_PERCENTILE_LOW = 5.0
COLOR_PERCENTILE_HIGH = 95.0

OUTPUT_FIGURE = (
    OUTPUT_DIR
    / f"oof_shap_beeswarm_selected_{N_FEATURES}_features.png"
)

OUTPUT_RANKING = (
    OUTPUT_DIR
    / "oof_shap_ranking_nonzero.csv"
)

NON_FEATURE_COLUMNS = {
    "casrn",
    "dtxsid",
    "name",
    "count",
    "log10(POD)",
    "observed_log10_pod",
    "predicted_outer_cv",
    "outer_fold",
}

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 24,
    "axes.titlesize": 18,
    "axes.labelsize": 18,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "axes.grid": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


# =========================================================
# Helper functions
# =========================================================
def normalize_feature_name(value):
    """
    Clean up a feature name:

    1. Strip surrounding whitespace.
    2. Remove the shap__ prefix.
    3. Remove every # character.
    """
    name = str(value).strip()

    if name.startswith("shap__"):
        name = name[len("shap__"):]

    return name.replace("#", "").strip()


def prepare_shap_matrix(path, feature_names):
    """
    Supports two SHAP CSV layouts.

    Layout A:
        One row per compound, one column per feature.

    Layout B:
        First column holds feature names, the rest are compounds.
    """
    raw = pd.read_csv(path)

    raw.columns = [
        str(column).strip()
        for column in raw.columns
    ]

    # Layout A: one row per compound, one column per feature.
    candidate_a = raw.rename(
        columns=normalize_feature_name
    )

    overlap_a = set(
        candidate_a.columns
    ).intersection(
        feature_names
    )

    # Layout B: first column is the feature, the rest are compounds.
    raw_indexed = pd.read_csv(
        path,
        index_col=0,
    )

    raw_indexed.index = [
        normalize_feature_name(value)
        for value in raw_indexed.index
    ]

    candidate_b = raw_indexed.T

    overlap_b = set(
        candidate_b.columns
    ).intersection(
        feature_names
    )

    if not overlap_a and not overlap_b:
        raise ValueError(
            "SHAP matrix cannot be matched to the feature names."
        )

    if len(overlap_b) > len(overlap_a):
        candidate = candidate_b
    else:
        candidate = candidate_a

    selected_columns = [
        column
        for column in candidate.columns
        if column in feature_names
    ]

    result = candidate.loc[
        :,
        selected_columns,
    ].copy()

    if result.columns.duplicated().any():
        duplicated_names = (
            result.columns[
                result.columns.duplicated()
            ]
            .unique()
            .tolist()
        )

        raise ValueError(
            "After stripping # and shap__, the SHAP matrix "
            "contains duplicate feature names: "
            f"{duplicated_names}"
        )

    return result.reset_index(drop=True)


def beeswarm_offsets(
    values,
    bin_edges,
    rng,
    max_width=0.32,
):
    """
    Bin the SHAP values and stack the points vertically within each bin.

    Only the vertical position changes; the SHAP values are unchanged.
    """
    bin_ids = np.searchsorted(
        bin_edges[1:-1],
        values,
        side="right",
    )

    offsets = np.zeros(
        len(values),
        dtype=float,
    )

    for bin_id in np.unique(bin_ids):
        indices = np.flatnonzero(
            bin_ids == bin_id
        )

        rng.shuffle(indices)

        # Stacking order:
        # 0, +1, -1, +2, -2, ...
        order = np.arange(
            len(indices)
        )

        layers = np.ceil(
            order / 2
        )

        layers[
            order % 2 == 0
        ] *= -1

        offsets[indices] = layers

    max_layer = np.abs(
        offsets
    ).max()

    if max_layer > 0:
        offsets *= min(
            0.08,
            max_width / max_layer,
        )

    return offsets


def normalize_feature_colors(values):
    """
    Scale colors per feature using that feature's own percentiles.

    COLOR_PERCENTILE_LOW:
        Maps to Low on the color bar, i.e. 0.

    COLOR_PERCENTILE_HIGH:
        Maps to High on the color bar, i.e. 1.

    Values below the lower percentile are clipped to 0.
    Values above the upper percentile are clipped to 1.

    If the two percentiles are equal, the feature's own minimum and maximum
    are used instead, which keeps 0 = Low and 1 = High for sparse binary
    features.

    If the feature is constant, the mid color 0.5 is used.
    """
    values = np.asarray(
        values,
        dtype=float,
    )

    if values.size == 0:
        raise ValueError(
            "Cannot compute colors for empty feature values."
        )

    if not np.isfinite(values).all():
        raise ValueError(
            "Color normalization received missing or infinite values."
        )

    color_low = float(
        np.percentile(
            values,
            COLOR_PERCENTILE_LOW,
        )
    )

    color_high = float(
        np.percentile(
            values,
            COLOR_PERCENTILE_HIGH,
        )
    )

    # Sparse binary features, or highly concentrated ones, can make the
    # 5th and 95th percentiles equal. Fall back to the feature's own
    # min-max in that case.
    if color_high <= color_low:
        color_low = float(
            values.min()
        )

        color_high = float(
            values.max()
        )

    # The feature is constant, so there is no relative High or Low.
    if color_high <= color_low:
        return np.full(
            len(values),
            0.5,
            dtype=float,
        )

    clipped_values = np.clip(
        values,
        color_low,
        color_high,
    )

    normalized_values = (
        clipped_values - color_low
    ) / (
        color_high - color_low
    )

    return normalized_values


# =========================================================
# Validate settings
# =========================================================
if not isinstance(N_FEATURES, int) or N_FEATURES < 1:
    raise ValueError(
        "N_FEATURES must be an integer greater than or equal to 1."
    )

if not (
    0 <= COLOR_PERCENTILE_LOW
    < COLOR_PERCENTILE_HIGH
    <= 100
):
    raise ValueError(
        "Color percentiles must satisfy: "
        "0 <= COLOR_PERCENTILE_LOW "
        "< COLOR_PERCENTILE_HIGH <= 100."
    )

PLOT_FEATURES = [
    normalize_feature_name(feature)
    for feature in PLOT_FEATURES
]

if len(PLOT_FEATURES) != N_FEATURES:
    raise ValueError(
        "PLOT_FEATURES must have the same length as N_FEATURES. "
        f"N_FEATURES = {N_FEATURES}, "
        f"but {len(PLOT_FEATURES)} features were given."
    )

if any(
    not feature
    for feature in PLOT_FEATURES
):
    raise ValueError(
        "PLOT_FEATURES must not contain empty names."
    )

duplicated_mask = (
    pd.Index(PLOT_FEATURES)
    .duplicated()
)

if duplicated_mask.any():
    duplicated_names = (
        pd.Index(PLOT_FEATURES)[
            duplicated_mask
        ]
        .unique()
        .tolist()
    )

    raise ValueError(
        "After stripping #, PLOT_FEATURES contains duplicate names: "
        f"{duplicated_names}"
    )


# =========================================================
# Read feature matrix
# =========================================================
feature_df = pd.read_csv(
    FEATURE_MATRIX_CSV
)

feature_df.columns = [
    normalize_feature_name(column)
    for column in feature_df.columns
]

if feature_df.columns.duplicated().any():
    duplicated_names = (
        feature_df.columns[
            feature_df.columns.duplicated()
        ]
        .unique()
        .tolist()
    )

    raise ValueError(
        "After stripping #, the feature matrix has duplicate column names: "
        f"{duplicated_names}"
    )

feature_names = {
    column
    for column in feature_df.columns
    if column not in NON_FEATURE_COLUMNS
    and not column.startswith("Unnamed:")
}


# =========================================================
# Read SHAP matrix
# =========================================================
shap_df = prepare_shap_matrix(
    SHAP_MATRIX_CSV,
    feature_names,
)

if len(feature_df) != len(shap_df):
    raise ValueError(
        "Feature matrix and SHAP matrix have different row counts: "
        f"{len(feature_df)} vs {len(shap_df)}."
        "Check that the compounds match in number and order."
    )

shared_features = sorted(
    feature_names.intersection(
        shap_df.columns
    )
)

if not shared_features:
    raise ValueError(
        "Feature matrix and SHAP matrix share "
        "no common feature."
    )

missing_plot_features = [
    feature
    for feature in PLOT_FEATURES
    if feature not in shared_features
]

if missing_plot_features:
    raise ValueError(
        "The following features were not found in both the "
        "feature matrix and the SHAP matrix: "
        f"{missing_plot_features}"
    )


# =========================================================
# Convert values to numeric
# =========================================================
x_df = (
    feature_df.loc[
        :,
        shared_features,
    ]
    .apply(
        pd.to_numeric,
        errors="raise",
    )
    .reset_index(drop=True)
)

s_df = (
    shap_df.loc[
        :,
        shared_features,
    ]
    .apply(
        pd.to_numeric,
        errors="raise",
    )
    .reset_index(drop=True)
)


# =========================================================
# Calculate ranking and prepare plot data
# =========================================================
ranking_rows = []
plot_data = {}

for feature in shared_features:
    x = x_df[
        feature
    ].to_numpy(
        dtype=float
    )

    s = s_df[
        feature
    ].to_numpy(
        dtype=float
    )

    if np.isinf(x).any():
        raise ValueError(
            f"{feature}: feature contains infinite values; fix the input first."
        )

    # Plots include feature = 0 but exclude missing values.
    plot_mask = np.isfinite(x)

    # Ranking and the n shown in labels use non-zero features only.
    mean_mask = (
        plot_mask
        & (x != 0)
    )

    n_nonzero = int(
        mean_mask.sum()
    )

    n_zero = int(
        (
            plot_mask
            & (x == 0)
        ).sum()
    )

    n_missing = int(
        np.isnan(x).sum()
    )

    n_plot = int(
        plot_mask.sum()
    )

    # Every plotted compound must have a valid SHAP value.
    invalid_shap = (
        plot_mask
        & ~np.isfinite(s)
    )

    if invalid_shap.any():
        n_bad_nonzero = int(
            (
                invalid_shap
                & mean_mask
            ).sum()
        )

        n_bad_zero = int(
            (
                invalid_shap
                & (x == 0)
            ).sum()
        )

        raise ValueError(
            f"{feature}: SHAP value missing or infinite. "
            f"Non-zero feature compounds: {n_bad_nonzero}; "
            f"zero feature compounds: {n_bad_zero}. "
            "Values are never filled with 0 or dropped automatically."
        )

    if n_nonzero > 0:
        sum_abs_shap = float(
            np.abs(
                s[mean_mask]
            ).sum()
        )

        mean_abs_shap = (
            sum_abs_shap
            / n_nonzero
        )

    else:
        sum_abs_shap = 0.0
        mean_abs_shap = np.nan

    if n_plot > 0:
        plot_data[feature] = {
            "feature_values": x[plot_mask],
            "shap_values": s[plot_mask],
        }

    ranking_rows.append({
        "feature": feature,
        "n_compounds_total": len(x),
        "n_feature_missing": n_missing,
        "n_feature_zero": n_zero,
        "n_feature_nonzero": n_nonzero,
        "n_compounds_for_plot": n_plot,
        "sum_abs_shap_nonzero": sum_abs_shap,
        "mean_abs_shap_nonzero": mean_abs_shap,
    })


# =========================================================
# Create complete ranking table
# =========================================================
ranking_df = (
    pd.DataFrame(ranking_rows)
    .sort_values(
        [
            "mean_abs_shap_nonzero",
            "feature",
        ],
        ascending=[
            False,
            True,
        ],
        na_position="last",
    )
    .reset_index(drop=True)
)

ranking_df.insert(
    0,
    "rank",
    ranking_df[
        "mean_abs_shap_nonzero"
    ]
    .rank(
        method="first",
        ascending=False,
    )
    .astype("Int64"),
)


# =========================================================
# Select and reorder manually specified features
# =========================================================
selected_df = (
    ranking_df[
        ranking_df["feature"].isin(
            PLOT_FEATURES
        )
    ]
    .sort_values(
        [
            "mean_abs_shap_nonzero",
            "feature",
        ],
        ascending=[
            False,
            True,
        ],
        na_position="last",
    )
    .reset_index(drop=True)
)

if len(selected_df) != N_FEATURES:
    raise ValueError(
        "The number of selected features does not equal N_FEATURES: "
        f"{len(selected_df)} vs {N_FEATURES}."
    )

features_without_plot_data = [
    feature
    for feature in selected_df["feature"]
    if feature not in plot_data
]

if features_without_plot_data:
    raise ValueError(
        "Every value is missing for the following features, "
        "so there is nothing to plot: "
        f"{features_without_plot_data}"
    )


# =========================================================
# Create beeswarm figure
# =========================================================
rng = np.random.default_rng(
    RANDOM_SEED
)

cmap = plt.get_cmap(
    "coolwarm"
)

fig, ax = plt.subplots(
    figsize=(
        13,
        max(
            5,
            0.43 * N_FEATURES + 2.2,
        ),
    )
)

all_shap_values = np.concatenate([
    plot_data[feature]["shap_values"]
    for feature in selected_df["feature"]
])

shap_min = float(
    all_shap_values.min()
)

shap_max = float(
    all_shap_values.max()
)

if shap_min == shap_max:
    padding = max(
        abs(shap_min) * 0.05,
        0.01,
    )

    shap_min -= padding
    shap_max += padding

bin_edges = np.linspace(
    shap_min,
    shap_max,
    SWARM_BINS + 1,
)

labels = []

for position, row in enumerate(
    selected_df.itertuples(index=False)
):
    data = plot_data[
        row.feature
    ]

    shap_values = data[
        "shap_values"
    ]

    feature_values = data[
        "feature_values"
    ]

    offsets = beeswarm_offsets(
        shap_values,
        bin_edges,
        rng,
    )

    # Every feature is colored using only its own percentiles.
    colors = normalize_feature_colors(
        feature_values
    )

    draw_order = rng.permutation(
        len(shap_values)
    )

    ax.scatter(
        shap_values[draw_order],
        (
            position
            + offsets
        )[draw_order],
        c=colors[draw_order],
        cmap=cmap,
        vmin=0,
        vmax=1,
        s=12,
        alpha=0.70,
        edgecolors="none",
        rasterized=True,
    )

    labels.append(
        f"{row.feature} "
        f"(n = {row.n_feature_nonzero})"
    )


# =========================================================
# Format axes
# =========================================================
ax.axvline(
    0,
    color="#888888",
    linewidth=1,
    linestyle="--",
    zorder=0,
)

ax.set_yticks(
    np.arange(
        len(labels)
    )
)

ax.set_yticklabels(
    labels
)

# The feature with the largest mean_abs_shap_nonzero is shown at the top.
ax.set_ylim(
    len(labels) - 0.5,
    -0.5,
)

ax.set_xlabel(
    "SHAP value"
)

ax.set_title(
    f"Selected {N_FEATURES} features",
    pad=16,
    weight="bold",
)

ax.spines[
    "top"
].set_visible(True)

ax.spines[
    "right"
].set_visible(True)


# =========================================================
# Color bar
# =========================================================
colorbar = fig.colorbar(
    ScalarMappable(
        norm=Normalize(
            0,
            1,
        ),
        cmap=cmap,
    ),
    ax=ax,
    pad=0.03,
    fraction=0.035,
)

colorbar.set_ticks(
    [0, 1]
)

colorbar.set_ticklabels(
    ["Low", "High"]
)

colorbar.set_label(
    "Feature value"
)

fig.tight_layout()


# =========================================================
# Save outputs
# =========================================================
OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

fig.savefig(
    OUTPUT_FIGURE,
    bbox_inches="tight",
    pad_inches=0.2,
)

plt.close(fig)

ranking_df.to_csv(
    OUTPUT_RANKING,
    index=False,
)

print(
    f"Number of selected features: {N_FEATURES}"
)

print(
    "Plot order: "
    f"{selected_df['feature'].tolist()}"
)

print(
    "Color normalization: "
    f"each feature's {COLOR_PERCENTILE_LOW:g}th–"
    f"{COLOR_PERCENTILE_HIGH:g}th percentiles"
)

print(
    f"Figure saved: {OUTPUT_FIGURE}"
)

print(
    f"Ranking saved: {OUTPUT_RANKING}"
)