# -*- coding: utf-8 -*-
"""
t-SNE embedding + plot colored by model_prediction.

Pipeline: binary -> TruncatedSVD, continuous -> RobustScaler,
          combined -> StandardScaler, PCA -> t-SNE

Input : selected_feature_matrix.csv
Output: feature_tsne_embedding_pca_svd.csv
        model_prediction_tsne_pca_svd.png
"""

from pathlib import Path

# Paths are resolved relative to the repository root so the code runs anywhere.
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.impute import SimpleImputer
from sklearn.manifold import TSNE
from sklearn.preprocessing import RobustScaler, StandardScaler


# The input is what `python application/model_prediction.py --set marketed`
# writes. The path used to be data/validation_db_marketed/4754_nested_model_
# validation/, which no script in this repository writes any more; it is the
# marketed set's output directory in model_prediction.py SETS, and the two
# must stay in step.
BASE_DIR = Path(f"{DATA_ROOT}/validation_marketed")
INPUT_CSV = BASE_DIR / '4754_nested_model_validation_market_126034/selected_feature_matrix.csv'
OUTPUT_DIR = BASE_DIR / 'tsne_plot/pca_svd'
OUTPUT_EMBEDDING_CSV = OUTPUT_DIR / 'feature_tsne_embedding_pca_svd.csv'
OUTPUT_TSNE_PNG = OUTPUT_DIR / 'model_prediction_tsne_pca_svd.png'

# Every identifier column the marketed feature tables carry, so that none of
# them is mistaken for a feature. It matches SETS["marketed"]["id_cols"] in
# model_prediction.py, which decides what that file's leading columns are.
ID_COLUMNS = ['DrugBank_ID', 'Name', 'db_casrn', 'db_canonical_smiles',
              'PREFERRED_NAME', 'IUPAC_NAME', 'casrn', 'canonical_smiles']
TARGET_COLUMN = 'model_prediction'
RANDOM_STATE = 42
TSNE_PERPLEXITY = 30
BINARY_SVD_COMPONENTS = 50
PCA_COMPONENTS_FOR_TSNE = 30

# ---- toxicity bins & colors ----
TOX_BINS = [-10.0, 0.0, 0.5, 1.0, 1.5, 2.0, 10.0]
TOX_LABELS = [  # low to high, matching TOX_BINS
    '(-10.0, 0.0]',
    '(0.0, 0.5]',
    '(0.5, 1.0]',
    '(1.0, 1.5]',
    '(1.5, 2.0]',
    '(2.0, 10.0]',
]
TOX_DRAW_ORDER = TOX_LABELS[::-1]  # draw low toxicity (high POD) first so high toxicity ends on top
TOX_COLOR_MAP = {
    '(2.0, 10.0]': '#118da0',
    '(1.5, 2.0]': '#5cafb9',
    '(1.0, 1.5]': '#bddfe6',
    '(0.5, 1.0]': '#edd7c1',
    '(0.0, 0.5]': '#d69a59',
    '(-10.0, 0.0]': '#c56a00',
}


# ================= Embedding =================
def is_binary_series(series):
    numeric = pd.to_numeric(series, errors='coerce').dropna()
    if numeric.empty:
        return False
    return set(numeric.unique().tolist()).issubset({0.0, 1.0})


def detect_feature_columns(df):
    excluded = set(ID_COLUMNS + [TARGET_COLUMN])
    numeric_cols = [
        col for col in df.columns
        if col not in excluded and pd.to_numeric(df[col], errors='coerce').notna().any()
    ]
    binary_cols = [col for col in numeric_cols if is_binary_series(df[col])]
    continuous_cols = [col for col in numeric_cols if col not in binary_cols]
    return binary_cols, continuous_cols


def prepare_binary_block(df, binary_cols):
    if not binary_cols:
        return np.zeros((len(df), 0), dtype=float)

    binary_matrix = (
        df[binary_cols]
        .apply(pd.to_numeric, errors='coerce')
        .fillna(0.0)
        .to_numpy(dtype=float)
    )
    binary_matrix = np.where(binary_matrix >= 0.5, 1.0, 0.0)

    n_components = min(BINARY_SVD_COMPONENTS, binary_matrix.shape[0] - 1, binary_matrix.shape[1] - 1)
    if n_components < 1:
        return binary_matrix

    return TruncatedSVD(n_components=n_components, random_state=RANDOM_STATE).fit_transform(binary_matrix)


def prepare_continuous_block(df, continuous_cols):
    if not continuous_cols:
        return np.zeros((len(df), 0), dtype=float)

    frame = df[continuous_cols].apply(pd.to_numeric, errors='coerce')
    imputed = SimpleImputer(strategy='median').fit_transform(frame)
    return RobustScaler().fit_transform(imputed)


def compute_tsne(df):
    binary_cols, continuous_cols = detect_feature_columns(df)
    feature_matrix = np.hstack([
        prepare_binary_block(df, binary_cols),
        prepare_continuous_block(df, continuous_cols),
    ])
    if feature_matrix.shape[1] == 0:
        raise ValueError('No usable numeric feature columns were found.')

    standardized = StandardScaler().fit_transform(feature_matrix)
    if standardized.shape[1] < 2:
        padding = np.zeros((standardized.shape[0], 2 - standardized.shape[1]), dtype=float)
        standardized = np.hstack([standardized, padding])

    pca_dim = max(2, min(PCA_COMPONENTS_FOR_TSNE, standardized.shape[0], standardized.shape[1]))
    pca_scores = PCA(n_components=pca_dim, random_state=RANDOM_STATE).fit_transform(standardized)

    perplexity = max(2, min(TSNE_PERPLEXITY, len(df) - 1))
    tsne_scores = TSNE(
        n_components=2,
        perplexity=perplexity,
        init='pca',
        learning_rate='auto',
        random_state=RANDOM_STATE,
    ).fit_transform(pca_scores)

    print(f'binary features: {len(binary_cols)}, continuous features: {len(continuous_cols)}, '
          f'PCA dim: {pca_dim}, perplexity: {perplexity}')
    return tsne_scores


# ================= Plot =================
def assign_tox_bin(df):
    result = df.copy()
    result[TARGET_COLUMN] = pd.to_numeric(result[TARGET_COLUMN], errors='coerce')
    result['tox_bin'] = pd.cut(
        result[TARGET_COLUMN],
        bins=TOX_BINS,
        labels=TOX_LABELS,
        include_lowest=True,
    ).astype(str)
    return result


def plot_tsne_by_toxicity(df, out_png, title='t-SNE colored by model_prediction'):
    fig, ax = plt.subplots(figsize=(12, 9))
    for tox_bin in TOX_DRAW_ORDER:
        sub = df[df['tox_bin'] == tox_bin]
        if sub.empty:
            continue
        ax.scatter(
            sub['tsne_1'],
            sub['tsne_2'],
            s=9,
            c=TOX_COLOR_MAP[tox_bin],
            alpha=0.78,
            linewidths=0,
        )

    ax.set_title(title, fontsize=18, weight='bold', pad=16)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    handles = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=TOX_COLOR_MAP[b], markersize=9, label=b)
        for b in TOX_DRAW_ORDER
    ]
    legend = ax.legend(
        handles=handles,
        title='toxicity (POD)\n[log(mg/kg-d)]',
        loc='center left',
        bbox_to_anchor=(1.02, 0.5),
        frameon=True,
        fontsize=10,
        title_fontsize=12,
    )
    legend.get_frame().set_facecolor('#f5f5f5')
    legend.get_frame().set_alpha(0.95)

    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    plt.close(fig)


# ================= Main =================
def main():
    df = pd.read_csv(INPUT_CSV)
    if len(df) < 3:
        raise ValueError('t-SNE needs at least 3 rows.')
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f'Missing required column: {TARGET_COLUMN}')

    tsne_scores = compute_tsne(df)

    embedding_df = df.copy()
    embedding_df['tsne_1'] = tsne_scores[:, 0]
    embedding_df['tsne_2'] = tsne_scores[:, 1]
    embedding_df = assign_tox_bin(embedding_df)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    embedding_df.to_csv(OUTPUT_EMBEDDING_CSV, index=False, encoding='utf-8-sig')
    plot_tsne_by_toxicity(embedding_df, OUTPUT_TSNE_PNG)

    print('[DONE]')
    print(f'Saved: {OUTPUT_EMBEDDING_CSV}')
    print(f'Saved: {OUTPUT_TSNE_PNG}')


if __name__ == '__main__':
    main()