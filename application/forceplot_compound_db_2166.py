from pathlib import Path

# Paths are resolved relative to the repository root so the code runs anywhere.
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"

from functools import lru_cache
import ast
import json
import math
import re

import shap
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D


# =========================================================
# Config
# =========================================================
DATA_DIR = Path(f"{DATA_ROOT}/validation_drugbank")
SCRIPT_DIR = Path(f"{DATA_ROOT}/validation_drugbank/db_2166_example_compound_graph")
FEATURE_MEANING_DIR = SCRIPT_DIR / "feature_meaning"
MODEL_OUTPUT_DIR = DATA_DIR / "4754_nested_model_validation_db_2166"
FEATURE_TABLE_PATH = MODEL_OUTPUT_DIR / "selected_feature_matrix.csv"
SHAP_MATRIX_PATH = MODEL_OUTPUT_DIR / "shap_matrix.csv"
CANDIDATE_XLSX_PATH = MODEL_OUTPUT_DIR / "success_candidates.xlsx"
RAWBIT_DETAIL_XLSX_PATH = FEATURE_MEANING_DIR / "rawbits_nc_4754_0.99_summary_2166.xlsx"
CHECKMOL_KEY_ATOMS_JSONL_PATH = FEATURE_MEANING_DIR / "checkmol_feature_key_atoms_2166.jsonl"
OUTPUT_ROOT = SCRIPT_DIR / "forceplot_compound_output_db_2166"

IDENTIFIER_COLUMN = "DrugBank_ID"
TARGET_DRUGBANK_ID = "DB14482"

CONTRIBUTION_THRESHOLD = 0.04

# Atom indices in CHECKMOL key_atoms_0based that must not be highlighted (original JSONL numbering)
CHECKMOL_EXCLUDED_ATOM_INDICES = {0}

# Highlight a feature only when the compound actually has it (value > 0).
# For value = 0 the SHAP value reflects absence of the substructure, so no atom can be marked.
HIGHLIGHT_ONLY_PRESENT_FEATURES = True

# Original SHAP force plot colors
RED_HEX = "#FF0D57"
BLUE_HEX = "#1E88E5"

RED_RGB = (1.0, 0.05, 0.34)
BLUE_RGB = (0.12, 0.53, 0.90)

# Light colors for compound highlighting
# SHAP > 0: light red
POSITIVE_HIGHLIGHT_HEX = "#F7A6B8"
POSITIVE_HIGHLIGHT_RGB = (247 / 255, 166 / 255, 184 / 255)

# SHAP < 0: light blue
NEGATIVE_HIGHLIGHT_HEX = "#9ACCF8"
NEGATIVE_HIGHLIGHT_RGB = (154 / 255, 204 / 255, 248 / 255)

AXIS_GREY = "#A9A9A9"
TEXT_GREY = "#6F6F6F"

FINGERPRINT_SIZES = {
    "pubchem": 168,
    "ring": 147,
}

FEATURE_FOLDERS = {
    "pubchem": "PCFP_168",
    "ring": "RD_147",
}


# =========================================================
# Basic utilities
# =========================================================
def sanitize_filename(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("_")


def normalize_text(value) -> str:
    if value is None:
        return ""

    if isinstance(value, float) and math.isnan(value):
        return ""

    text = str(value).strip()

    if text.lower() in {"nan", "none"}:
        return ""

    return text


def normalize_feature_name(feature_name: str) -> str:
    feature_name = normalize_text(feature_name)

    if feature_name.startswith("shap__"):
        feature_name = feature_name[len("shap__"):]

    return feature_name


def normalize_identifier(value) -> str:
    return normalize_text(value).upper()


def normalize_smiles(value) -> str:
    return normalize_text(value)


@lru_cache(maxsize=None)
def canonicalize_smiles(smiles: str) -> str:
    """Return the RDKit canonical SMILES, or an empty string if parsing fails."""
    if not smiles:
        return ""

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return ""

    return Chem.MolToSmiles(mol)


def split_pipe_values(text) -> list[str]:
    text = normalize_text(text)

    if text == "":
        return []

    return [value.strip() for value in text.split("|") if value.strip()]


def parse_index_text(text) -> list[int]:
    value = normalize_text(text)

    if value == "":
        return []

    if value.startswith("[") and value.endswith("]"):
        try:
            values = ast.literal_eval(value)
            return [int(item) for item in values]
        except Exception:
            return []

    for separator in ("|", ",", ";", " "):
        if separator in value:
            return [
                int(float(item.strip()))
                for item in value.split(separator)
                if item.strip()
            ]

    try:
        return [int(float(value))]
    except ValueError:
        return []


def unique_keep_order(values):
    seen = set()
    result = []

    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)

    return result


def format_feature_value(value) -> str:
    if pd.isna(value):
        return "NA"

    if isinstance(value, (int, np.integer)):
        return str(int(value))

    if isinstance(value, (float, np.floating)):
        return f"{float(value):.6g}"

    return str(value)


def to_numeric_value(value) -> float:
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]

    if pd.isna(numeric):
        return 0.0

    return float(numeric)


def get_feature_value(feature_row: pd.Series, feature_name: str):
    """Try feature_name, then the name without '#', then with '#'."""
    name = normalize_text(feature_name)
    stripped = name.lstrip("#")

    for candidate in (name, stripped, f"#{stripped}"):
        if candidate in feature_row.index:
            return feature_row[candidate]

    return np.nan


def locate_single_row(
    df: pd.DataFrame,
    id_column: str,
    target_id: str,
    label: str,
) -> pd.Series:
    if id_column not in df.columns:
        raise ValueError(f"{label}: column '{id_column}' not found")

    mask = (
        df[id_column].astype(str).str.strip().str.casefold()
        == str(target_id).strip().casefold()
    )

    matches = df.loc[mask]

    if matches.empty:
        raise ValueError(f"{label}: cannot find {id_column}={target_id}")

    if len(matches) > 1:
        print(
            f"[WARN] {label}: {len(matches)} rows match "
            f"{id_column}={target_id}; using the first one."
        )

    return matches.iloc[0].copy()


def extract_local_shap_series(target_shap_row: pd.Series) -> pd.Series:
    shap_values = {}

    for column_name, value in target_shap_row.items():
        if not str(column_name).startswith("shap__"):
            continue

        numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]

        if pd.isna(numeric):
            continue

        shap_values[normalize_feature_name(column_name)] = float(numeric)

    return pd.Series(shap_values, dtype=float)


def infer_feature_family(feature_name: str) -> str:
    feature_name = normalize_text(feature_name)

    if feature_name.startswith("BRICS_"):
        return "BRICS"

    if feature_name.startswith("MURCKO_"):
        return "Murcko"

    if feature_name.startswith("#CHECKMOL_"):
        return "CHECKMOL descriptor"

    if feature_name.startswith("#PUBCHEM_") or feature_name.startswith("PUBCHEM_"):
        return "PubChem descriptor"

    if feature_name.startswith("#RING_") or feature_name.startswith("RING_"):
        return "Ring descriptor"

    if feature_name.startswith("Ro5_"):
        return "Ro5 descriptor"

    if feature_name.startswith("AC_"):
        return "Atom-count descriptor"

    if feature_name.startswith("Metal_"):
        return "Metal descriptor"

    if re.match(r"^#?\d+_\d+$", feature_name):
        return "Rawbit fragment"

    return "Unknown"


def force_hex_from_shap(shap_value: float) -> str:
    """Light red for SHAP > 0, light blue for SHAP <= 0."""
    return POSITIVE_HIGHLIGHT_HEX if shap_value > 0 else NEGATIVE_HIGHLIGHT_HEX


def force_rgb_from_shap(shap_value: float) -> tuple[float, float, float]:
    """Return the 0-1 RGB tuple expected by RDKit."""
    return POSITIVE_HIGHLIGHT_RGB if shap_value > 0 else NEGATIVE_HIGHLIGHT_RGB


def force_direction_label(shap_value: float) -> str:
    if shap_value > 0:
        return "higher"

    if shap_value < 0:
        return "lower"

    return "neutral"


def unmapped_result(source: str, pattern: str, notes: str) -> dict:
    return {
        "mapped": False,
        "source": source,
        "pattern": pattern,
        "atoms": [],
        "bonds": [],
        "notes": notes,
    }


# =========================================================
# Force plot
# =========================================================
def extract_forceplot_labeled_features(ax, feature_names: list[str]) -> list[str]:
    feature_name_set = set(feature_names)
    labeled_features = []

    for text_object in ax.texts:
        raw_text = text_object.get_text().strip()

        # shap labels have the form "feature = value"; with an empty value only the feature name remains
        feature_name = raw_text.split(" = ", 1)[0].strip()

        if feature_name in feature_name_set and feature_name not in labeled_features:
            labeled_features.append(feature_name)

    return labeled_features


def save_shap_forceplot_and_get_labeled_features(
    base_value: float,
    shap_values: np.ndarray,
    x_row: pd.Series,
    output_png_path: Path,
    contribution_threshold: float,
) -> tuple[float, list[str]]:
    prediction_value = float(base_value + shap_values.sum())

    # Note: the shap matplotlib force plot creates its own figure, so calling
    # plt.figure() beforehand only leaves an unclosed empty figure behind.
    returned = shap.plots.force(
        base_value,
        shap_values,
        x_row,
        matplotlib=True,
        show=False,
        figsize=(20, 3),
        contribution_threshold=contribution_threshold,
    )

    fig = returned if isinstance(returned, plt.Figure) else plt.gcf()
    ax = fig.gca()

    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    for spine in ax.spines.values():
        spine.set_color(AXIS_GREY)
        spine.set_linewidth(0.8)

    ax.tick_params(axis="x", colors=AXIS_GREY, labelcolor=TEXT_GREY)
    ax.tick_params(axis="y", colors=AXIS_GREY, labelcolor=TEXT_GREY)

    fx_text = None
    base_text = None
    prediction_candidates = []
    prediction_label = f"{prediction_value:.2f}"

    for text_object in ax.texts:
        raw_text = text_object.get_text().strip()
        content = raw_text.lower()

        if content == "f(x)":
            fx_text = text_object
            text_object.set_color(TEXT_GREY)

        elif content == "base value":
            base_text = text_object
            text_object.set_color(TEXT_GREY)

        elif raw_text == prediction_label:
            prediction_candidates.append(text_object)

    prediction_text = None

    if prediction_candidates:
        prediction_text = max(
            prediction_candidates,
            key=lambda item: item.get_position()[1],
        )

        for text_object in prediction_candidates:
            if text_object is not prediction_text:
                text_object.set_visible(False)

    if prediction_text is not None:
        x_prediction, y_prediction = prediction_text.get_position()

        prediction_text.set_position((x_prediction, y_prediction - 0.003))
        prediction_text.set_ha("center")
        prediction_text.set_va("top")
        prediction_text.set_color("black")
        prediction_text.set_fontweight("bold")
        prediction_text.set_bbox(None)

        if fx_text is not None:
            fx_text.set_position((x_prediction, y_prediction + 0.045))
            fx_text.set_ha("center")
            fx_text.set_va("bottom")
            fx_text.set_color(TEXT_GREY)
            fx_text.set_bbox(None)

    if base_text is not None:
        base_text.set_color(TEXT_GREY)
        base_text.set_bbox(None)

    for line in ax.lines:
        try:
            y_data = np.asarray(line.get_ydata(), dtype=float)
        except Exception:
            continue

        if len(y_data) >= 2 and np.nanmax(np.abs(np.diff(y_data))) < 1e-10:
            line.set_color(AXIS_GREY)
            line.set_linewidth(0.8)

    labeled_features = extract_forceplot_labeled_features(ax, list(x_row.index))

    fig.savefig(
        output_png_path,
        dpi=220,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    return prediction_value, labeled_features


# =========================================================
# Feature mapping
# =========================================================
def make_substructure_query(mol: Chem.Mol | None):
    """
    Convert dummy atoms (BRICS [1*], [16*], or R / * in mol files) into query
    atoms that match any atom.

    In SMARTS, [16*] means "any atom with isotope 16", so passing the pattern
    straight to MolFromSmarts would never match a BRICS fragment.

    Returns (query_mol, dummy_query_indices). Dummy atoms represent the atoms
    next to the broken bond, are not part of the fragment, and are not highlighted.
    """
    if mol is None:
        return None, set()

    dummy_indices = {
        atom.GetIdx()
        for atom in mol.GetAtoms()
        if atom.GetAtomicNum() == 0
    }

    if not dummy_indices:
        return mol, set()

    rw_mol = Chem.RWMol(mol)

    for atom_index in dummy_indices:
        rw_mol.GetAtomWithIdx(atom_index).SetIsotope(0)

    params = Chem.AdjustQueryParameters.NoAdjustments()
    params.makeDummiesQueries = True

    query_mol = Chem.AdjustQueryProperties(rw_mol.GetMol(), params)

    return query_mol, dummy_indices


def parse_query_mol(pattern: str):
    pattern = normalize_text(pattern)

    if pattern == "":
        return None, set()

    # The BRICS / Murcko mapping files store SMILES, so parse as SMILES first
    # and fall back to SMARTS.
    mol = Chem.MolFromSmiles(pattern)

    if mol is None:
        mol = Chem.MolFromSmiles(pattern, sanitize=False)

        if mol is not None:
            try:
                mol.UpdatePropertyCache(strict=False)
                Chem.FastFindRings(mol)
            except Exception:
                mol = None

    if mol is not None:
        return make_substructure_query(mol)

    smarts_mol = Chem.MolFromSmarts(pattern)

    if smarts_mol is None:
        return None, set()

    return smarts_mol, set()


def get_indexed_mol_files(feature_meaning_dir: Path, feature_type: str) -> list[Path]:
    folder = feature_meaning_dir / "generate" / FEATURE_FOLDERS[feature_type]

    mol_files = sorted(folder.glob("*.mol"))
    expected_count = FINGERPRINT_SIZES[feature_type]

    if len(mol_files) != expected_count:
        raise ValueError(
            f"{feature_type} mol file count mismatch in {folder}. "
            f"Expected {expected_count}, found {len(mol_files)}."
        )

    return mol_files


def load_indexed_fragment_records(feature_meaning_dir: Path, feature_type: str) -> dict:
    mol_files = get_indexed_mol_files(feature_meaning_dir, feature_type)

    feature_maps = {}

    for feature_id, mol_path in enumerate(mol_files, start=1):
        canonical_name = f"#{feature_type.upper()}_{feature_id}"
        alias_name = canonical_name.lstrip("#")

        fragment_mol = Chem.MolFromMolFile(
            str(mol_path),
            sanitize=True,
            removeHs=False,
        )

        if fragment_mol is None:
            # Some fragments cannot be sanitized (e.g. non-Kekule aromatic rings); read without sanitizing
            fragment_mol = Chem.MolFromMolFile(
                str(mol_path),
                sanitize=False,
                removeHs=False,
            )

            if fragment_mol is not None:
                fragment_mol.UpdatePropertyCache(strict=False)
                Chem.FastFindRings(fragment_mol)

        if fragment_mol is None:
            raise ValueError(f"Cannot parse mol fragment: {mol_path}")

        query_mol, dummy_indices = make_substructure_query(fragment_mol)

        record = {
            "source": f"{feature_type.upper()} fragment mol",
            "pattern": str(mol_path.name),
            "query_mol": query_mol,
            "dummy_indices": dummy_indices,
            "notes": (
                f"Mapped from generate/{FEATURE_FOLDERS[feature_type]}/"
                f"{mol_path.name}. Feature id uses sorted file order in that folder."
            ),
        }

        feature_maps[canonical_name] = record
        feature_maps[alias_name] = record

    return feature_maps


def resolve_feature_mapping(feature_name: str, feature_maps: dict):
    if feature_name in feature_maps:
        return feature_maps[feature_name]

    if feature_name.startswith("#"):
        alternative_name = feature_name.lstrip("#")
    else:
        alternative_name = f"#{feature_name}"

    return feature_maps.get(alternative_name)


def load_rawbit_detail_df(rawbit_detail_xlsx_path: Path) -> pd.DataFrame:
    dataframe = pd.read_excel(
        rawbit_detail_xlsx_path,
        sheet_name="rawbit_fragment_detail",
        usecols=[
            "feature",
            "fragment_smiles",
            "center_atom_idx",
            "radius",
            "env_atom_indices",
            "env_bond_indices",
            "dtxsid_list",
            "parent_canonical_smiles_list",
        ],
    ).copy()

    dataframe["feature_clean"] = dataframe["feature"].apply(
        lambda value: normalize_text(value).lstrip("#")
    )

    dataframe["id_list_norm"] = dataframe["dtxsid_list"].apply(
        lambda value: [normalize_identifier(item) for item in split_pipe_values(value)]
    )

    dataframe["parent_smiles_list_norm"] = dataframe[
        "parent_canonical_smiles_list"
    ].apply(
        lambda value: [normalize_smiles(item) for item in split_pipe_values(value)]
    )

    return dataframe


def load_feature_maps(feature_meaning_dir: Path) -> dict:
    feature_maps = {}

    for source, file_name, note in (
        ("BRICS", "brics_mapping_4754.csv", "Exact BRICS fragment from brics_mapping_4754.csv"),
        ("Murcko", "murcko_mapping_4754.csv", "Exact Murcko scaffold fragment from murcko_mapping_4754.csv"),
    ):
        dataframe = pd.read_csv(feature_meaning_dir / file_name)

        for _, row in dataframe.iterrows():
            feature_name = normalize_text(row["feature_name"])
            fragment_smiles = normalize_text(row["fragment_smiles"])

            query_mol, dummy_indices = parse_query_mol(fragment_smiles)

            record = {
                "source": source,
                "pattern": fragment_smiles,
                "query_mol": query_mol,
                "dummy_indices": dummy_indices,
                "notes": note,
            }

            feature_maps[feature_name] = record
            feature_maps[feature_name.lstrip("#")] = record

    feature_maps.update(load_indexed_fragment_records(feature_meaning_dir, "pubchem"))
    feature_maps.update(load_indexed_fragment_records(feature_meaning_dir, "ring"))

    return feature_maps


def build_parent_to_target_atom_map(parent_smiles: str, target_mol: Chem.Mol):
    """
    rawbit env_atom_indices follow the atom order of the parent SMILES.
    When the parent SMILES string differs from the target SMILES (same molecule),
    the parent atom indices have to be mapped onto the target atom indices.
    """
    parent_mol = Chem.MolFromSmiles(parent_smiles)

    if parent_mol is None or parent_mol.GetNumAtoms() != target_mol.GetNumAtoms():
        return None, None

    match = target_mol.GetSubstructMatch(parent_mol)

    if len(match) != parent_mol.GetNumAtoms():
        return None, None

    return parent_mol, {parent_idx: target_idx for parent_idx, target_idx in enumerate(match)}


def load_checkmol_records(jsonl_path: Path) -> list[dict]:
    if not jsonl_path.exists():
        print(f"[WARN] CHECKMOL key-atom JSONL not found: {jsonl_path}")
        return []

    records = []

    with open(jsonl_path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                print(f"[WARN] {jsonl_path.name} line {line_number}: {error}")

    return records


def find_checkmol_record(
    records: list[dict],
    feature_row: pd.Series,
) -> dict | None:
    """
    Look up a compound by DrugBank_ID, then casrn, then canonical SMILES.
    (The earlier find_record mixed these in one loop and could match a record
    with the same casrn but a different DrugBank_ID first.)
    """
    target_id = normalize_identifier(feature_row.get(IDENTIFIER_COLUMN, ""))
    target_casrn = normalize_text(feature_row.get("casrn", ""))
    target_canonical = canonicalize_smiles(
        normalize_smiles(feature_row.get("canonical_smiles", ""))
    )

    if target_id:
        for record in records:
            if normalize_identifier(record.get("DrugBank_ID")) == target_id:
                return record

    if target_casrn:
        for record in records:
            if normalize_text(record.get("casrn")) == target_casrn:
                return record

    if target_canonical:
        for record in records:
            record_smiles = normalize_smiles(record.get("canonical_smiles"))
            if canonicalize_smiles(record_smiles) == target_canonical:
                return record

    return None


def checkmol_feature_id_candidates(feature_name: str) -> list[str]:
    """
    The feature table uses "#CHECKMOL_039" (or "#CHECKMOL_39"), while the
    feature_key_atoms key in the JSONL is "#039".
    """
    name = normalize_text(feature_name)
    candidates = [name, name.lstrip("#")]

    match = re.search(r"(\d+)$", name)

    if match:
        number = int(match.group(1))
        for text in (f"{number:03d}", str(number), match.group(1)):
            candidates.extend([f"#{text}", text])

    return unique_keep_order(candidates)


def resolve_checkmol_mapping(
    feature_name: str,
    checkmol_record: dict | None,
    mol: Chem.Mol,
    target_smiles: str,
) -> dict:
    source = "CHECKMOL key atoms"

    if checkmol_record is None:
        return unmapped_result(
            source,
            "",
            "Target compound not found in CHECKMOL key-atom JSONL",
        )

    feature_key_atoms = checkmol_record.get("feature_key_atoms") or {}

    feature_id = next(
        (
            candidate
            for candidate in checkmol_feature_id_candidates(feature_name)
            if candidate in feature_key_atoms
        ),
        None,
    )

    if feature_id is None:
        return unmapped_result(
            source,
            "",
            f"{feature_name} not found in feature_key_atoms of this compound",
        )

    feature_info = feature_key_atoms[feature_id] or {}
    raw_key_atoms = [int(index) for index in feature_info.get("key_atoms_0based", [])]

    if not raw_key_atoms:
        return unmapped_result(
            source,
            feature_id,
            f"{feature_id} exists but has no parsed key atoms",
        )

    # Index 0 is never highlighted (filtered before remapping, in original JSONL numbering)
    key_atoms = [
        index for index in raw_key_atoms
        if index not in CHECKMOL_EXCLUDED_ATOM_INDICES
    ]

    if not key_atoms:
        return unmapped_result(
            source,
            feature_id,
            f"{feature_id} key atoms {raw_key_atoms} are all excluded "
            f"({sorted(CHECKMOL_EXCLUDED_ATOM_INDICES)})",
        )

    # key_atoms_0based follow the canonical_smiles in the JSONL; when that differs
    # from the feature table SMILES, remap onto the target atom indices.
    record_smiles = normalize_smiles(checkmol_record.get("canonical_smiles"))
    remap_note = ""

    if record_smiles and record_smiles != normalize_smiles(target_smiles):
        _, atom_map = build_parent_to_target_atom_map(record_smiles, mol)

        if atom_map is None:
            return unmapped_result(
                source,
                feature_id,
                "Cannot map CHECKMOL key atoms: JSONL canonical_smiles "
                "differs from target molecule",
            )

        key_atoms = [atom_map[index] for index in key_atoms if index in atom_map]
        remap_note = " (atom indices remapped from JSONL canonical_smiles)"

    key_atoms = unique_keep_order(
        index for index in key_atoms if 0 <= index < mol.GetNumAtoms()
    )

    # Make continuousHighlight contiguous: also mark bonds directly between key atoms
    key_atom_set = set(key_atoms)
    key_bonds = sorted(
        bond.GetIdx()
        for bond in mol.GetBonds()
        if bond.GetBeginAtomIdx() in key_atom_set
        and bond.GetEndAtomIdx() in key_atom_set
    )

    return {
        "mapped": bool(key_atoms),
        "source": source,
        "pattern": feature_id,
        "atoms": key_atoms,
        "bonds": key_bonds,
        "notes": f"Key atoms from {CHECKMOL_KEY_ATOMS_JSONL_PATH.name}{remap_note}",
    }


def resolve_rawbit_mapping(
    feature_name: str,
    feature_row: pd.Series,
    rawbit_detail_df: pd.DataFrame,
    mol: Chem.Mol,
) -> dict:
    source = "Rawbit fragment detail"
    feature_name_norm = normalize_text(feature_name).lstrip("#")

    target_smiles = normalize_smiles(feature_row.get("canonical_smiles", ""))
    target_canonical = canonicalize_smiles(target_smiles)

    # The DrugBank validation set may have no dtxsid, so accept dtxsid and DrugBank ID
    target_ids = {
        normalize_identifier(feature_row.get(column, ""))
        for column in ("dtxsid", IDENTIFIER_COLUMN)
    } - {""}

    matched_dataframe = rawbit_detail_df.loc[
        rawbit_detail_df["feature_clean"] == feature_name_norm
    ]

    if matched_dataframe.empty:
        return unmapped_result(
            source, "", f"No rawbit_fragment_detail row for feature: {feature_name}"
        )

    # Atom indices depend on the parent SMILES, so match on SMILES (same string or same canonical form)
    candidate_rows = []

    for _, row in matched_dataframe.iterrows():
        parent_list = row["parent_smiles_list_norm"]

        if target_smiles in parent_list:
            candidate_rows.append((row, target_smiles, True))
            continue

        for parent_smiles in parent_list:
            if target_canonical and canonicalize_smiles(parent_smiles) == target_canonical:
                candidate_rows.append((row, parent_smiles, False))
                break

    if not candidate_rows:
        return unmapped_result(
            source,
            "",
            "No rawbit_fragment_detail row matches canonical_smiles "
            f"for feature={feature_name}",
        )

    # Prefer rows whose ID list contains this compound
    id_matched_rows = [
        item for item in candidate_rows
        if target_ids & set(item[0]["id_list_norm"])
    ]

    if id_matched_rows:
        candidate_rows = id_matched_rows

    atoms = []
    bonds = []
    fragment_smiles_values = []
    center_atom_values = []
    radius_values = []
    remap_failed = 0

    for row, parent_smiles, exact_string_match in candidate_rows:
        row_atoms = parse_index_text(row["env_atom_indices"])
        row_bonds = parse_index_text(row["env_bond_indices"])

        center_atoms = parse_index_text(row["center_atom_idx"])

        # At radius 0 env_bond_indices is empty, so mark at least the central atom
        if not row_atoms:
            row_atoms = center_atoms
        if not row_atoms:
            row_atoms = sorted(
                {
                    index
                    for bond_index in row_bonds
                    if 0 <= bond_index < mol.GetNumBonds()
                    for index in (
                        mol.GetBondWithIdx(bond_index).GetBeginAtomIdx(),
                        mol.GetBondWithIdx(bond_index).GetEndAtomIdx(),
                    )
                }
            ) if exact_string_match else []

        if not exact_string_match:
            parent_mol, atom_map = build_parent_to_target_atom_map(parent_smiles, mol)

            if atom_map is None:
                remap_failed += 1
                continue

            mapped_bonds = []

            for bond_index in row_bonds:
                if not 0 <= bond_index < parent_mol.GetNumBonds():
                    continue

                parent_bond = parent_mol.GetBondWithIdx(bond_index)
                target_bond = mol.GetBondBetweenAtoms(
                    atom_map[parent_bond.GetBeginAtomIdx()],
                    atom_map[parent_bond.GetEndAtomIdx()],
                )

                if target_bond is not None:
                    mapped_bonds.append(target_bond.GetIdx())

            row_atoms = [atom_map[index] for index in row_atoms if index in atom_map]
            row_bonds = mapped_bonds

        atoms.extend(index for index in row_atoms if 0 <= index < mol.GetNumAtoms())
        bonds.extend(index for index in row_bonds if 0 <= index < mol.GetNumBonds())

        fragment_smiles_values.append(normalize_text(row["fragment_smiles"]))
        center_atom_values.append(normalize_text(row["center_atom_idx"]))
        radius_values.append(normalize_text(row["radius"]))

    atoms = unique_keep_order(atoms)
    bonds = unique_keep_order(bonds)

    notes = (
        "Matched rawbit_fragment_detail for this compound "
        f"(center_atom_idx={unique_keep_order([v for v in center_atom_values if v])}, "
        f"radius={unique_keep_order([v for v in radius_values if v])}, "
        f"rows={len(candidate_rows)}"
    )

    if remap_failed:
        notes += f", atom_remap_failed_rows={remap_failed}"

    notes += ")"

    return {
        "mapped": bool(atoms or bonds),
        "source": source,
        "pattern": " | ".join(unique_keep_order([v for v in fragment_smiles_values if v])),
        "atoms": atoms,
        "bonds": bonds,
        "notes": notes,
    }


def match_query_to_molecule(
    mol: Chem.Mol,
    query_mol: Chem.Mol,
    dummy_indices: set,
) -> tuple[list[int], list[int]]:
    """
    Return every atom and bond in mol matched by query.

    - Keep only bonds of the query itself, so ring-closure bonds between matched
      atoms that are not part of the fragment are left unmarked.
    - Exclude dummy atoms (the neighbours of the broken bond).
    - If the query has explicit H, match on the AddHs molecule; AddHs appends H at
      the end, so heavy-atom bonds keep their index and only index < original count is kept.
    """
    n_heavy_atoms = mol.GetNumAtoms()
    n_heavy_bonds = mol.GetNumBonds()

    has_explicit_h = any(atom.GetAtomicNum() == 1 for atom in query_mol.GetAtoms())
    search_mol = Chem.AddHs(mol) if has_explicit_h else mol

    matches = search_mol.GetSubstructMatches(
        query_mol,
        uniquify=True,
        maxMatches=10000,
    )

    atom_ids = set()
    bond_ids = set()

    for match in matches:
        for query_index, target_index in enumerate(match):
            if query_index in dummy_indices or target_index >= n_heavy_atoms:
                continue

            atom_ids.add(target_index)

        for query_bond in query_mol.GetBonds():
            begin_q = query_bond.GetBeginAtomIdx()
            end_q = query_bond.GetEndAtomIdx()

            if begin_q in dummy_indices or end_q in dummy_indices:
                continue

            begin_t = match[begin_q]
            end_t = match[end_q]

            if begin_t >= n_heavy_atoms or end_t >= n_heavy_atoms:
                continue

            target_bond = search_mol.GetBondBetweenAtoms(begin_t, end_t)

            if target_bond is not None and target_bond.GetIdx() < n_heavy_bonds:
                bond_ids.add(target_bond.GetIdx())

    return sorted(atom_ids), sorted(bond_ids)


def match_feature_to_molecule(
    mol: Chem.Mol,
    feature_name: str,
    feature_row: pd.Series,
    feature_maps: dict,
    rawbit_detail_df: pd.DataFrame,
    checkmol_record: dict | None = None,
) -> dict:
    feature_family = infer_feature_family(feature_name)

    feature_value = to_numeric_value(get_feature_value(feature_row, feature_name))

    if HIGHLIGHT_ONLY_PRESENT_FEATURES and feature_value <= 0:
        return unmapped_result(
            feature_family,
            "",
            f"Feature absent in this compound (value={format_feature_value(feature_value)}); "
            "SHAP reflects absence, so no atoms are highlighted.",
        )

    if feature_family == "Rawbit fragment":
        return resolve_rawbit_mapping(
            feature_name=feature_name,
            feature_row=feature_row,
            rawbit_detail_df=rawbit_detail_df,
            mol=mol,
        )

    if feature_family == "CHECKMOL descriptor":
        return resolve_checkmol_mapping(
            feature_name=feature_name,
            checkmol_record=checkmol_record,
            mol=mol,
            target_smiles=normalize_smiles(feature_row.get("canonical_smiles", "")),
        )

    mapping = resolve_feature_mapping(feature_name, feature_maps)

    if mapping is None:
        return unmapped_result(
            feature_family,
            "",
            f"No atom-level mapping file available for {feature_family}",
        )

    query_mol = mapping["query_mol"]

    if query_mol is None:
        return unmapped_result(
            mapping["source"],
            mapping["pattern"],
            f"Pattern parse failed: {mapping['pattern']}",
        )

    atom_ids, bond_ids = match_query_to_molecule(
        mol,
        query_mol,
        mapping.get("dummy_indices", set()),
    )

    if not atom_ids and not bond_ids:
        return unmapped_result(
            mapping["source"],
            mapping["pattern"],
            f"Pattern not found in target molecule: {mapping['pattern']}",
        )

    return {
        "mapped": True,
        "source": mapping["source"],
        "pattern": mapping["pattern"],
        "atoms": atom_ids,
        "bonds": bond_ids,
        "notes": mapping["notes"],
    }


# =========================================================
# Compound highlight
# =========================================================
def build_compound_summary_rows(
    selected_features: list[str],
    shap_series: pd.Series,
    feature_row: pd.Series,
    mol: Chem.Mol,
    feature_maps: dict,
    rawbit_detail_df: pd.DataFrame,
    checkmol_record: dict | None = None,
) -> list[dict]:
    rows = []

    for rank, feature_name in enumerate(selected_features, start=1):
        if feature_name not in shap_series.index:
            continue

        feature_value = get_feature_value(feature_row, feature_name)
        shap_value = float(shap_series[feature_name])

        match_info = match_feature_to_molecule(
            mol=mol,
            feature_name=feature_name,
            feature_row=feature_row,
            feature_maps=feature_maps,
            rawbit_detail_df=rawbit_detail_df,
            checkmol_record=checkmol_record,
        )

        rows.append(
            {
                "rank": rank,
                "feature_name": feature_name,
                "shap_value": shap_value,
                "abs_shap": abs(shap_value),
                "feature_value": feature_value,
                "feature_value_text": format_feature_value(feature_value),
                "mapped": match_info["mapped"],
                "mapping_source": match_info["source"],
                "pattern": match_info["pattern"],
                "atoms": match_info["atoms"],
                "bonds": match_info["bonds"],
                "notes": match_info["notes"],
                "direction": force_direction_label(shap_value),
                "color_hex": force_hex_from_shap(shap_value),
                "color_rgb": force_rgb_from_shap(shap_value),
            }
        )

    return rows


def save_compound_highlight_png(
    mol: Chem.Mol,
    summary_rows: list[dict],
    output_png_path: Path,
) -> None:
    atom_best = {}
    bond_best = {}

    # When one atom or bond maps to several features, the feature with the
    # largest |SHAP| determines the color.
    for row in summary_rows:
        if not row["mapped"]:
            continue

        shap_value = float(row["shap_value"])

        for atom_index in row["atoms"]:
            previous = atom_best.get(atom_index)
            if previous is None or abs(shap_value) > abs(previous):
                atom_best[atom_index] = shap_value

        for bond_index in row["bonds"]:
            previous = bond_best.get(bond_index)
            if previous is None or abs(shap_value) > abs(previous):
                bond_best[bond_index] = shap_value

    highlight_atoms = sorted(atom_best)
    highlight_bonds = sorted(bond_best)

    highlight_atom_colors = {
        atom_index: force_rgb_from_shap(atom_best[atom_index])
        for atom_index in highlight_atoms
    }

    highlight_bond_colors = {
        bond_index: force_rgb_from_shap(bond_best[bond_index])
        for bond_index in highlight_bonds
    }

    highlight_radii = {atom_index: 0.26 for atom_index in highlight_atoms}

    drawer = rdMolDraw2D.MolDraw2DCairo(900, 420)
    options = drawer.drawOptions()

    # Keep standard element colors even for highlighted atoms (O red, N blue, Cl green).
    if hasattr(options, "standardColoursForHighlightedAtoms"):
        options.standardColoursForHighlightedAtoms = True

    options.padding = 0.03
    options.continuousHighlight = True
    options.fillHighlights = False
    options.bondLineWidth = 2.5
    options.highlightBondWidthMultiplier = 11

    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer,
        mol,
        legend="",
        highlightAtoms=highlight_atoms,
        highlightBonds=highlight_bonds,
        highlightAtomColors=highlight_atom_colors,
        highlightBondColors=highlight_bond_colors,
        highlightAtomRadii=highlight_radii,
    )

    drawer.FinishDrawing()

    output_png_path.write_bytes(drawer.GetDrawingText())


# =========================================================
# Main
# =========================================================
def main():
    feature_df = pd.read_csv(FEATURE_TABLE_PATH)
    shap_df = pd.read_csv(SHAP_MATRIX_PATH)

    feature_maps = load_feature_maps(FEATURE_MEANING_DIR)
    rawbit_detail_df = load_rawbit_detail_df(RAWBIT_DETAIL_XLSX_PATH)
    checkmol_records = load_checkmol_records(CHECKMOL_KEY_ATOMS_JSONL_PATH)

    target_shap_row = locate_single_row(
        shap_df, IDENTIFIER_COLUMN, TARGET_DRUGBANK_ID, "shap_matrix"
    )

    target_feature_row = locate_single_row(
        feature_df, IDENTIFIER_COLUMN, TARGET_DRUGBANK_ID, "feature_table"
    )

    target_smiles = normalize_text(target_feature_row["canonical_smiles"])
    target_mol = Chem.MolFromSmiles(target_smiles)

    if target_mol is None:
        raise ValueError(
            f"Cannot parse canonical_smiles for {TARGET_DRUGBANK_ID}: {target_smiles}"
        )

    checkmol_record = find_checkmol_record(checkmol_records, target_feature_row)

    if checkmol_record is None:
        print(
            f"[WARN] {TARGET_DRUGBANK_ID} not found in "
            f"{CHECKMOL_KEY_ATOMS_JSONL_PATH.name}; CHECKMOL features will not be highlighted."
        )

    shap_columns = [
        column_name
        for column_name in shap_df.columns
        if str(column_name).startswith("shap__")
    ]

    if not shap_columns:
        raise ValueError(
            f"No columns beginning with 'shap__' were found in {SHAP_MATRIX_PATH}"
        )

    feature_names = [normalize_feature_name(column_name) for column_name in shap_columns]

    missing_features = [
        feature_name
        for feature_name in feature_names
        if feature_name not in feature_df.columns
    ]

    if missing_features:
        missing_text = "\n".join(missing_features[:20])

        if len(missing_features) > 20:
            missing_text += "\n..."

        raise ValueError(
            f"The feature table is missing features required by "
            f"{SHAP_MATRIX_PATH.name}:\n{missing_text}"
        )

    base_value = float(target_shap_row["shap_base_value"])

    shap_values = (
        pd.to_numeric(target_shap_row[shap_columns], errors="coerce")
        .fillna(0.0)
        .to_numpy(dtype=float)
    )

    # Convert to numeric so object dtype does not render shap labels as strings or scientific notation
    x_row = pd.to_numeric(target_feature_row[feature_names], errors="coerce")
    x_row.index = feature_names

    shap_series = extract_local_shap_series(target_shap_row)

    safe_target = sanitize_filename(TARGET_DRUGBANK_ID)
    output_dir = OUTPUT_ROOT / safe_target
    output_dir.mkdir(parents=True, exist_ok=True)

    forceplot_png_path = output_dir / f"{safe_target}_forceplot.png"
    compound_png_path = output_dir / f"{safe_target}_compound_highlight.png"
    summary_csv_path = output_dir / f"{safe_target}_compound_summary.csv"
    report_txt_path = output_dir / f"{safe_target}_run_report.txt"

    prediction_value, labeled_features = save_shap_forceplot_and_get_labeled_features(
        base_value=base_value,
        shap_values=shap_values,
        x_row=x_row,
        output_png_path=forceplot_png_path,
        contribution_threshold=CONTRIBUTION_THRESHOLD,
    )

    compound_rows = build_compound_summary_rows(
        selected_features=labeled_features,
        shap_series=shap_series,
        feature_row=target_feature_row,
        mol=target_mol,
        feature_maps=feature_maps,
        rawbit_detail_df=rawbit_detail_df,
        checkmol_record=checkmol_record,
    )

    save_compound_highlight_png(
        mol=target_mol,
        summary_rows=compound_rows,
        output_png_path=compound_png_path,
    )

    summary_columns = [
        "rank",
        "feature_name",
        "shap_value",
        "abs_shap",
        "feature_value",
        "mapped",
        "mapping_source",
        "pattern",
        "atoms",
        "bonds",
        "direction",
        "color_hex",
        "notes",
    ]

    pd.DataFrame(
        [{column: row[column] for column in summary_columns} for row in compound_rows],
        columns=summary_columns,
    ).to_csv(summary_csv_path, index=False, encoding="utf-8-sig")

    mapped_count = sum(1 for row in compound_rows if row["mapped"])

    report_lines = [
        f"target_identifier_column={IDENTIFIER_COLUMN}",
        f"target_drugbank_id={TARGET_DRUGBANK_ID}",
        f"name={target_feature_row.get('name', '')}",
        f"casrn={target_feature_row.get('casrn', '')}",
        f"dtxsid={target_feature_row.get('dtxsid', '')}",
        f"canonical_smiles={target_smiles}",
        f"predicted_outer_cv(csv)={target_shap_row.get('predicted_outer_cv', '')}",
        f"shap_base_value={target_shap_row.get('shap_base_value', '')}",
        f"shap_sum={target_shap_row.get('shap_sum', '')}",
        f"reconstructed_prediction(forceplot)={prediction_value}",
        f"contribution_threshold={CONTRIBUTION_THRESHOLD}",
        f"positive_highlight_color={POSITIVE_HIGHLIGHT_HEX}",
        f"negative_highlight_color={NEGATIVE_HIGHLIGHT_HEX}",
        f"forceplot_labeled_feature_count={len(labeled_features)}",
        f"forceplot_labeled_features={labeled_features}",
        f"mapped_feature_count={mapped_count}",
        f"checkmol_key_atoms_jsonl={CHECKMOL_KEY_ATOMS_JSONL_PATH}",
        f"checkmol_record_found={checkmol_record is not None}",
        f"forceplot_png={forceplot_png_path}",
        f"compound_highlight_png={compound_png_path}",
        f"compound_summary_csv={summary_csv_path}",
    ]

    report_text = "\n".join(map(str, report_lines))
    report_txt_path.write_text(report_text, encoding="utf-8")

    print(report_text)


if __name__ == "__main__":
    main()
