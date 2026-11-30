#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import glob
import argparse
import subprocess
import tempfile
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

# Paths are resolved relative to the repository root so the code runs anywhere.
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data"


import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, Crippen, Lipinski
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from tqdm import tqdm


# ======================================================================
# User settings
# ======================================================================
USER_CONFIG = {
    "input_path": f"{DATA_ROOT}/feature_generate/nc_dataset_combine/nc_merged_4767.csv",
    "output_path": "./nc_4767_old.csv",
    "error_output_path": "./nc_4767_error.csv",
    "smiles_column": "canonical_smiles",
    "cores": 32,
    "base_generate_path": "../generate",

    # Fingerprint / feature switches
    "checkmol": True,
    "pubchem": True,
    "ring": True,
    "ecfp": False,
    "ac": True,
    "metal": True,
    "stereo": True,
    "ro5": True,
    "mw": None,
}

FINGERPRINT_SIZES = {
    "checkmol": 204,
    "pubchem": 168,
    "ring": 147,
    "ecfp": 512,
}

META_ORDER = ["casrn", "dtxsid", "name", "count", "log10(POD)", "canonical_smiles"]
REQUIRED_META_COLUMNS = ["casrn", "dtxsid", "name", "count", "log10(POD)", "canonical_smiles"]


# ======================================================================
# Arguments
# ======================================================================
def get_args():
    parser = argparse.ArgumentParser(
        description="Parallel generation of multi-family molecular features (CSV in, CSV out)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-p", "--input_path", type=str, default=USER_CONFIG["input_path"])
    parser.add_argument("-o", "--output_path", type=str, default=USER_CONFIG["output_path"])
    parser.add_argument("--error-output-path", type=str, default=USER_CONFIG["error_output_path"])
    parser.add_argument("--smiles-column", type=str, default=USER_CONFIG["smiles_column"])
    parser.add_argument("-c", "--cores", type=int, default=USER_CONFIG["cores"])
    parser.add_argument("--base-generate-path", type=str, default=USER_CONFIG["base_generate_path"])

    for fp_type in FINGERPRINT_SIZES.keys():
        parser.add_argument(f"--{fp_type}", action="store_true", default=USER_CONFIG.get(fp_type, False))

    parser.add_argument("--ac", action="store_true", default=USER_CONFIG.get("ac", False))
    parser.add_argument("--metal", action="store_true", default=USER_CONFIG.get("metal", False))
    parser.add_argument("--stereo", action="store_true", default=USER_CONFIG.get("stereo", False))
    parser.add_argument("--ro5", action="store_true", default=USER_CONFIG.get("ro5", False))

    mw_default = USER_CONFIG.get("mw")
    parser.add_argument(
        "--mw",
        nargs="?",
        const=2,
        default=mw_default,
        type=int if mw_default is not None else lambda x: int(x),
        choices=[0, 1, 2, 3, 4],
    )

    args = parser.parse_args()

    for key in ["checkmol", "pubchem", "ring", "ecfp", "ac", "metal", "stereo", "ro5"]:
        if USER_CONFIG.get(key, False) and not getattr(args, key):
            setattr(args, key, True)

    return args


# ======================================================================
# CSV / metadata checks
# ======================================================================
def _normalize_columns(df):
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _build_lower_map(df):
    return {str(c).strip().lower(): c for c in df.columns}


def _validate_required_columns(df):
    lower_map = _build_lower_map(df)
    missing = [c for c in REQUIRED_META_COLUMNS if c.lower() not in lower_map]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}. Required: {REQUIRED_META_COLUMNS}")


def _standardize_meta_df(df):
    lower_map = _build_lower_map(df)
    selected_cols = []
    rename_map = {}

    for logical in META_ORDER:
        real = lower_map[logical.lower()]
        selected_cols.append(real)
        if real != logical:
            rename_map[real] = logical

    meta_df = df[selected_cols].copy().rename(columns=rename_map)

    for col in ["casrn", "dtxsid", "name", "canonical_smiles"]:
        meta_df[col] = meta_df[col].astype(object).where(~meta_df[col].isna(), None)
        meta_df[col] = meta_df[col].apply(lambda x: str(x).strip() if x is not None else None)

    return meta_df


def load_smiles_from_csv(csv_path, smiles_col_prefer):
    if not str(csv_path).lower().endswith(".csv"):
        raise ValueError("Only .csv input is supported.")

    df = pd.read_csv(csv_path)
    df = _normalize_columns(df)

    _validate_required_columns(df)
    meta_df = _standardize_meta_df(df)

    lower_map = _build_lower_map(df)
    target = (smiles_col_prefer or "canonical_smiles").strip().lower()
    if target not in lower_map:
        raise ValueError(f"SMILES column not found in CSV: {smiles_col_prefer}")

    smiles_col = lower_map[target]
    smiles_series = df[smiles_col].copy()
    smiles_series = smiles_series.where(~smiles_series.isna(), None)
    smiles_series = smiles_series.astype(object)
    smiles_series = smiles_series.apply(
        lambda x: str(x).strip() if x is not None and str(x).strip() != "" else None
    )

    meta_df["_input_smiles"] = smiles_series

    jobs = []
    for idx, row in meta_df.iterrows():
        jobs.append(
            {
                "row_idx": idx,
                "casrn": row["casrn"],
                "dtxsid": row["dtxsid"],
                "smiles": row["_input_smiles"],
            }
        )

    return meta_df, smiles_col, jobs


# ======================================================================
# Column names
# ======================================================================
def get_feature_columns(args):
    cols = []

    for fp_type in FINGERPRINT_SIZES.keys():
        if getattr(args, fp_type):
            cols.extend([f"#{fp_type.upper()}_{i + 1}" for i in range(FINGERPRINT_SIZES[fp_type])])

    if args.ac:
        cols.extend([
            "AC_C_on_ring", "AC_C_on_other", "AC_N_on_ring", "AC_N_on_other",
            "AC_O_on_ring", "AC_O_on_other", "AC_P_total", "AC_S_total",
            "AC_X_total", "AC_Ring_count",
        ])

    if args.metal:
        cols.extend([
            "Metal_Ionic_Compound",
            "Metal_Toxic_Non_Essential_Metal_Count",
            "Metal_Potentially_Essential_Metal_Count",
            "Metal_Trace_Metal_Count",
            "Metal_Bulk_Metal_Count",
        ])

    if args.stereo:
        cols.extend([
            "Stereo_Count_@",
            "Stereo_Max_Cont_@",
            "Stereo_Max_Cont_@@",
            "Stereo_Is_First_@",
            "Stereo_Is_First_@@",
            "Stereo_Count_/",
            "Stereo_Count_\\",
        ])

    if args.ro5:
        cols.extend(["Ro5_MolWt", "Ro5_LogP", "Ro5_HBD", "Ro5_HBA", "Ro5_Pass"])

    if args.mw is not None:
        cols.append("molecular_weight")

    return cols


def get_enabled_feature_names(args):
    names = []
    for name in ["checkmol", "pubchem", "ring", "ecfp", "ac", "metal", "stereo", "ro5"]:
        if getattr(args, name):
            names.append(name)
    if args.mw is not None:
        names.append("mw")
    return names


# ======================================================================
# RDKit built-in features
# ======================================================================
def generate_ecfp(mol):
    if mol is None:
        return None, "RDKit molecule is None"
    try:
        gen = GetMorganGenerator(radius=3, fpSize=FINGERPRINT_SIZES["ecfp"])
        fp = gen.GetFingerprint(mol)
        arr = np.zeros((FINGERPRINT_SIZES["ecfp"],), dtype=int)
        DataStructs.ConvertToNumpyArray(fp, arr)
        return arr, None
    except Exception as e:
        return None, str(e)


def calculate_ac_features(mol):
    if mol is None:
        return None, "RDKit molecule is None for AC"
    try:
        c_r = c_o = n_r = n_o = o_r = o_o = p = s = x = 0
        hal = {"F", "Cl", "Br", "I"}
        Chem.GetSymmSSSR(mol)

        for a in mol.GetAtoms():
            sym, ring = a.GetSymbol(), a.IsInRing()
            if sym == "C":
                c_r += int(ring)
                c_o += int(not ring)
            elif sym == "N":
                n_r += int(ring)
                n_o += int(not ring)
            elif sym == "O":
                o_r += int(ring)
                o_o += int(not ring)
            elif sym == "P":
                p += 1
            elif sym == "S":
                s += 1
            elif sym in hal:
                x += 1

        return np.array(
            [c_r, c_o, n_r, n_o, o_r, o_o, p, s, x, mol.GetRingInfo().NumRings()],
            dtype=int,
        ), None
    except Exception as e:
        return None, f"AC calculation failed: {e}"


def get_metal_categories():
    return [
        ("Toxic/Non_Essential_Metal", {
            "Pb", "Cd", "Hg", "Al", "Tl", "Be", "Sb", "Fr", "Th", "Ga", "Ge",
            "Sc", "Ti", "Y", "Zr", "Nb", "Ru", "Rh", "Pd", "Ag", "Au", "Hf",
            "Ta", "Re", "Os", "Ir", "Pt", "La", "Ce", "Pr", "Nd", "Sm", "Eu",
            "Gd", "Dy", "Er", "Yb", "Lu", "Li", "Rb", "Cs", "Sr", "Ba",
        }),
        ("Potentially_Essential_Metal", {"Cr", "Ni", "V", "W", "B"}),
        ("Trace_Metal", {"Fe", "Zn", "Cu", "Mn", "Co", "Mo"}),
        ("Bulk_Metal", {"Na", "K", "Mg", "Ca"}),
    ]


def calculate_metal_features(mol):
    if mol is None:
        return None, "RDKit molecule is None for Metal analysis"
    try:
        feats = {"is_ionic": 0}
        cats = get_metal_categories()
        for nm, _ in cats:
            feats[nm] = 0

        frags = Chem.GetMolFrags(mol, asMols=True)
        if len(frags) > 1:
            if any(Chem.GetFormalCharge(f) > 0 for f in frags) and any(Chem.GetFormalCharge(f) < 0 for f in frags):
                feats["is_ionic"] = 1
        else:
            all_met = set().union(*[c[1] for c in cats])
            syms = {a.GetSymbol() for a in mol.GetAtoms()}
            if (not syms.isdisjoint(all_met)) and any(a.GetFormalCharge() != 0 for a in mol.GetAtoms()):
                feats["is_ionic"] = 1

        for a in mol.GetAtoms():
            sy = a.GetSymbol()
            for nm, sset in cats:
                if sy in sset:
                    feats[nm] += 1
                    break

        ordered = ["is_ionic"] + [c[0] for c in cats]
        return np.array([feats[k] for k in ordered], dtype=int), None
    except Exception as e:
        return None, f"Metal calculation failed: {e}"


def calculate_stereo_features(smiles):
    if smiles is None:
        return None, "SMILES string is None for Stereo"
    try:
        count_at = len(re.findall(r"(?<!l)@(?![l])", smiles))
        max_con_at = max_con_at_at = is_first_at = is_first_at_at = 0
        cur1 = cur2 = 0

        for i, ch in enumerate(smiles):
            if ch == "@":
                if i + 1 < len(smiles) and smiles[i + 1] == "@":
                    cur2 += 1
                    max_con_at_at = max(max_con_at_at, cur2)
                    cur1 = 0
                    if not is_first_at and not is_first_at_at:
                        is_first_at_at = 1
                else:
                    if i == 0 or smiles[i - 1] != "@":
                        cur1 += 1
                        max_con_at = max(max_con_at, cur1)
                        cur2 = 0
                        if not is_first_at and not is_first_at_at:
                            is_first_at = 1
            else:
                cur1 = 0
                cur2 = 0

        fwd = len(re.findall(r"(?<!l)/(?![l])", smiles))
        bwd = len(re.findall(r"(?<!l)\\(?![l])", smiles))

        return np.array(
            [count_at, max_con_at, max_con_at_at, is_first_at, is_first_at_at, fwd, bwd],
            dtype=int,
        ), None
    except Exception as e:
        return None, f"Stereo calculation failed: {e}"


def calculate_ro5_features(mol):
    if mol is None:
        return None, "RDKit molecule is None for Ro5"
    try:
        mw = float(Descriptors.MolWt(mol))
        logp = float(Crippen.MolLogP(mol))
        hbd = int(Lipinski.NumHDonors(mol))
        hba = int(Lipinski.NumHAcceptors(mol))
        ok = int(mw <= 500 and logp <= 5 and hbd <= 5 and hba <= 10)
        return np.array([mw, logp, hbd, hba, ok], dtype=float), None
    except Exception as e:
        return None, f"Ro5 calculation failed: {e}"


def calculate_mw_feature(mol, precision):
    if mol is None:
        return None, "RDKit molecule is None for MW"
    try:
        mw = float(Descriptors.MolWt(mol))
        if precision is not None and isinstance(precision, int):
            mw = round(mw, precision)
        return mw, None
    except Exception as e:
        return None, f"MW calculation failed: {e}"


# ======================================================================
# External tools
# ======================================================================
def run_subprocess(command):
    try:
        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
            text=True,
            encoding="utf-8",
            errors="ignore",
        )
        return result.stdout, None
    except FileNotFoundError:
        return None, f"Executable not found: {command[0]}"
    except subprocess.CalledProcessError as e:
        return None, f"Execution failed with return code {e.returncode}: {e.stderr.strip()}"
    except Exception as e:
        return None, str(e)


def validate_external_resources(args, external_paths):
    if args.checkmol and not os.path.isfile(external_paths["checkmol_exec"]):
        raise FileNotFoundError(f"checkmol executable not found: {external_paths['checkmol_exec']}")

    if (args.pubchem or args.ring) and not os.path.isfile(external_paths["matchmol_exec"]):
        raise FileNotFoundError(f"matchmol executable not found: {external_paths['matchmol_exec']}")

    if args.pubchem and len(external_paths["pubchem_moieties"]) != FINGERPRINT_SIZES["pubchem"]:
        raise ValueError(
            f"Unexpected number of PUBCHEM moiety files: expected {FINGERPRINT_SIZES['pubchem']}, "
            f"got {len(external_paths['pubchem_moieties'])}"
        )

    if args.ring and len(external_paths["ring_moieties"]) != FINGERPRINT_SIZES["ring"]:
        raise ValueError(
            f"Unexpected number of RING moiety files: expected {FINGERPRINT_SIZES['ring']}, "
            f"got {len(external_paths['ring_moieties'])}"
        )


def _matchmol_hit(stdout):
    text = (stdout or "").strip()
    if not text:
        return False

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines and lines[-1] in {"T", "F"}:
        return lines[-1] == "T"

    tokens = re.findall(r"\b[TF]\b", text)
    if tokens:
        return tokens[-1] == "T"

    return False


def generate_checkmol(mol_path, checkmol_exec):
    fp_size = FINGERPRINT_SIZES["checkmol"]
    fp = np.zeros(fp_size, dtype=int)
    stdout, error = run_subprocess([checkmol_exec, "-p", mol_path])
    if error:
        return None, error

    for line in stdout.strip().splitlines():
        if ":" in line and "#" in line:
            try:
                parts = line.split(":")
                if int(parts[1].strip()) >= 1:
                    fea_num = int(parts[0].split("#")[1])
                    if 1 <= fea_num <= fp_size:
                        fp[fea_num - 1] = 1
            except (ValueError, IndexError):
                continue

    return fp, None


def generate_moiety_fingerprint(mol_path, moiety_files, matchmol_exec, feature_name):
    expected_size = FINGERPRINT_SIZES[feature_name]
    fp = np.zeros(expected_size, dtype=int)

    if len(moiety_files) != expected_size:
        return fp, (
            f"Unexpected number of {feature_name} moiety files: "
            f"expected {expected_size}, got {len(moiety_files)}"
        )

    errors = []

    for i, moiety_path in enumerate(moiety_files):
        stdout, error = run_subprocess([matchmol_exec, moiety_path, mol_path])
        if error:
            errors.append(f"moiety_{i + 1}: {error}")
            continue

        if _matchmol_hit(stdout):
            fp[i] = 1

    if errors:
        preview = " | ".join(errors[:5])
        if len(errors) > 5:
            preview += f" | ... {len(errors)} errors in total"
        return fp, f"{feature_name}: some moiety matches failed: {preview}"

    return fp, None


# ======================================================================
# Single-molecule processing
# ======================================================================
def process_item(job, args, external_paths):
    row_idx = job["row_idx"]
    casrn = job["casrn"]
    dtxsid = job["dtxsid"]
    smiles_str = job["smiles"]

    results = {
        "row_idx": row_idx,
        "casrn": casrn,
        "dtxsid": dtxsid,
    }
    logs = []

    enabled_features = get_enabled_feature_names(args)
    for feature_name in enabled_features:
        results[feature_name] = None

    if smiles_str is None:
        for feature_name in enabled_features:
            logs.append({
                "row_idx": row_idx,
                "casrn": casrn,
                "dtxsid": dtxsid,
                "feature_type": feature_name,
                "reason": "SMILES is empty",
                "input_smiles": smiles_str,
            })
        return results, logs

    mol = None
    rdkit_error = None

    RDLogger.DisableLog("rdApp.warning")
    try:
        mol = Chem.MolFromSmiles(smiles_str, sanitize=True)
    except Exception as e:
        rdkit_error = str(e)
        mol = None
    finally:
        RDLogger.EnableLog("rdApp.warning")

    if mol is None:
        reason = f"Cannot build RDKit molecule (mol is None){f'; {rdkit_error}' if rdkit_error else ''}"
        for feature_name in enabled_features:
            logs.append({
                "row_idx": row_idx,
                "casrn": casrn,
                "dtxsid": dtxsid,
                "feature_type": feature_name,
                "reason": reason,
                "input_smiles": smiles_str,
            })
        return results, logs

    if args.ecfp:
        fp, err = generate_ecfp(mol)
        if fp is not None:
            results["ecfp"] = fp
        if err:
            logs.append({
                "row_idx": row_idx,
                "casrn": casrn,
                "dtxsid": dtxsid,
                "feature_type": "ecfp",
                "reason": err,
                "input_smiles": smiles_str,
            })

    if args.ac:
        fp, err = calculate_ac_features(mol)
        if fp is not None:
            results["ac"] = fp
        if err:
            logs.append({
                "row_idx": row_idx,
                "casrn": casrn,
                "dtxsid": dtxsid,
                "feature_type": "ac",
                "reason": err,
                "input_smiles": smiles_str,
            })

    if args.metal:
        fp, err = calculate_metal_features(mol)
        if fp is not None:
            results["metal"] = fp
        if err:
            logs.append({
                "row_idx": row_idx,
                "casrn": casrn,
                "dtxsid": dtxsid,
                "feature_type": "metal",
                "reason": err,
                "input_smiles": smiles_str,
            })

    if args.ro5:
        fp, err = calculate_ro5_features(mol)
        if fp is not None:
            results["ro5"] = fp
        if err:
            logs.append({
                "row_idx": row_idx,
                "casrn": casrn,
                "dtxsid": dtxsid,
                "feature_type": "ro5",
                "reason": err,
                "input_smiles": smiles_str,
            })

    if args.mw is not None:
        fp, err = calculate_mw_feature(mol, args.mw)
        if fp is not None:
            results["mw"] = fp
        if err:
            logs.append({
                "row_idx": row_idx,
                "casrn": casrn,
                "dtxsid": dtxsid,
                "feature_type": "mw",
                "reason": err,
                "input_smiles": smiles_str,
            })

    if args.stereo:
        stereo_smiles = smiles_str
        if stereo_smiles is None:
            try:
                stereo_smiles = Chem.MolToSmiles(mol)
            except Exception as e:
                stereo_smiles = None
                logs.append({
                    "row_idx": row_idx,
                    "casrn": casrn,
                    "dtxsid": dtxsid,
                    "feature_type": "stereo",
                    "reason": f"Cannot convert back to SMILES: {e}",
                    "input_smiles": smiles_str,
                })

        if stereo_smiles is not None:
            fp, err = calculate_stereo_features(stereo_smiles)
            if fp is not None:
                results["stereo"] = fp
            if err:
                logs.append({
                    "row_idx": row_idx,
                    "casrn": casrn,
                    "dtxsid": dtxsid,
                    "feature_type": "stereo",
                    "reason": err,
                    "input_smiles": smiles_str,
                })

    needs_external = args.checkmol or args.pubchem or args.ring
    path_for_externals = None

    if needs_external:
        try:
            fd, path_for_externals = tempfile.mkstemp(suffix=".mol", text=True)
            with os.fdopen(fd, "w", encoding="utf-8") as tmp:
                tmp.write(Chem.MolToMolBlock(mol))
        except Exception as e:
            reason = f"Cannot write temporary mol file for the external tools: {e}"
            for feature_name in ["checkmol", "pubchem", "ring"]:
                if getattr(args, feature_name):
                    logs.append({
                        "row_idx": row_idx,
                        "casrn": casrn,
                        "dtxsid": dtxsid,
                        "feature_type": feature_name,
                        "reason": reason,
                        "input_smiles": smiles_str,
                    })
            return results, logs

        try:
            if args.checkmol:
                fp, err = generate_checkmol(path_for_externals, external_paths["checkmol_exec"])
                if fp is not None:
                    results["checkmol"] = fp
                if err:
                    logs.append({
                        "row_idx": row_idx,
                        "casrn": casrn,
                        "dtxsid": dtxsid,
                        "feature_type": "checkmol",
                        "reason": err,
                        "input_smiles": smiles_str,
                    })

            if args.pubchem:
                fp, err = generate_moiety_fingerprint(
                    path_for_externals,
                    external_paths["pubchem_moieties"],
                    external_paths["matchmol_exec"],
                    "pubchem",
                )
                if fp is not None:
                    results["pubchem"] = fp
                if err:
                    logs.append({
                        "row_idx": row_idx,
                        "casrn": casrn,
                        "dtxsid": dtxsid,
                        "feature_type": "pubchem",
                        "reason": err,
                        "input_smiles": smiles_str,
                    })

            if args.ring:
                fp, err = generate_moiety_fingerprint(
                    path_for_externals,
                    external_paths["ring_moieties"],
                    external_paths["matchmol_exec"],
                    "ring",
                )
                if fp is not None:
                    results["ring"] = fp
                if err:
                    logs.append({
                        "row_idx": row_idx,
                        "casrn": casrn,
                        "dtxsid": dtxsid,
                        "feature_type": "ring",
                        "reason": err,
                        "input_smiles": smiles_str,
                    })

        finally:
            if path_for_externals and os.path.exists(path_for_externals):
                os.remove(path_for_externals)

    return results, logs


# ======================================================================
# Output
# ======================================================================
def build_feature_row(meta_row, result, args):
    row = {col: meta_row[col] for col in META_ORDER}

    def fill_vector(prefix, size, values):
        for i in range(size):
            row[f"#{prefix.upper()}_{i + 1}"] = np.nan if values is None else values[i]

    for fp_type, fp_size in FINGERPRINT_SIZES.items():
        if getattr(args, fp_type):
            fill_vector(fp_type, fp_size, result.get(fp_type))

    if args.ac:
        vals = result.get("ac")
        ac_cols = [
            "AC_C_on_ring", "AC_C_on_other", "AC_N_on_ring", "AC_N_on_other",
            "AC_O_on_ring", "AC_O_on_other", "AC_P_total", "AC_S_total",
            "AC_X_total", "AC_Ring_count",
        ]
        for i, col in enumerate(ac_cols):
            row[col] = np.nan if vals is None else vals[i]

    if args.metal:
        vals = result.get("metal")
        metal_cols = [
            "Metal_Ionic_Compound",
            "Metal_Toxic_Non_Essential_Metal_Count",
            "Metal_Potentially_Essential_Metal_Count",
            "Metal_Trace_Metal_Count",
            "Metal_Bulk_Metal_Count",
        ]
        for i, col in enumerate(metal_cols):
            row[col] = np.nan if vals is None else vals[i]

    if args.stereo:
        vals = result.get("stereo")
        stereo_cols = [
            "Stereo_Count_@",
            "Stereo_Max_Cont_@",
            "Stereo_Max_Cont_@@",
            "Stereo_Is_First_@",
            "Stereo_Is_First_@@",
            "Stereo_Count_/",
            "Stereo_Count_\\",
        ]
        for i, col in enumerate(stereo_cols):
            row[col] = np.nan if vals is None else vals[i]

    if args.ro5:
        vals = result.get("ro5")
        ro5_cols = ["Ro5_MolWt", "Ro5_LogP", "Ro5_HBD", "Ro5_HBA", "Ro5_Pass"]
        for i, col in enumerate(ro5_cols):
            row[col] = np.nan if vals is None else vals[i]

    if args.mw is not None:
        row["molecular_weight"] = result.get("mw", np.nan)

    return row


def write_error_csv(error_output_path, log_rows):
    columns = ["casrn", "dtxsid", "feature_type", "reason", "input_smiles"]
    if log_rows:
        df_error = pd.DataFrame(log_rows)
        df_error = df_error[columns]
    else:
        df_error = pd.DataFrame(columns=columns)

    df_error.to_csv(error_output_path, index=False, encoding="utf-8-sig")


# ======================================================================
# Main
# ======================================================================
def main():
    args = get_args()

    input_path = Path(args.input_path)
    output_path = Path(args.output_path)
    error_output_path = Path(args.error_output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    error_output_path.parent.mkdir(parents=True, exist_ok=True)

    if not str(input_path).lower().endswith(".csv"):
        raise ValueError("Only CSV input is supported.")
    if not str(output_path).lower().endswith(".csv"):
        raise ValueError("Output feature file must be .csv")
    if not str(error_output_path).lower().endswith(".csv"):
        raise ValueError("Output error file must be .csv")

    external_paths = {
        "checkmol_exec": os.path.join(args.base_generate_path, "checkmol"),
        "matchmol_exec": os.path.join(args.base_generate_path, "matchmol"),
        "pubchem_moieties": sorted(glob.glob(os.path.join(args.base_generate_path, "PCFP_168", "*.mol"))),
        "ring_moieties": sorted(glob.glob(os.path.join(args.base_generate_path, "RD_147", "*.mol"))),
    }

    validate_external_resources(args, external_paths)

    df_in, used_smiles_col, jobs = load_smiles_from_csv(args.input_path, args.smiles_column)

    print(f"[INFO] Loaded {len(df_in)} rows from {args.input_path}")
    print(f"[INFO] Using SMILES column: {used_smiles_col}")
    print(f"[INFO] Enabled features: {get_enabled_feature_names(args)}")

    all_results = []
    all_log_rows = []

    if len(jobs) == 0:
        empty_df = df_in[META_ORDER].copy()
        for col in get_feature_columns(args):
            empty_df[col] = np.nan
        empty_df.to_csv(output_path, index=False, encoding="utf-8-sig")
        write_error_csv(error_output_path, all_log_rows)
        print("Input file has no data rows; wrote empty feature / error CSV.")
        return

    task_processor = partial(process_item, args=args, external_paths=external_paths)
    max_workers = max(1, min(args.cores, len(jobs)))

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_to_job = {executor.submit(task_processor, job): job for job in jobs}
        pbar = tqdm(as_completed(future_to_job), total=len(jobs), desc="Processing molecules")

        for future in pbar:
            job = future_to_job[future]
            try:
                result, logs = future.result()
                all_results.append(result)
                all_log_rows.extend(logs)
            except Exception as e:
                all_results.append({
                    "row_idx": job["row_idx"],
                    "casrn": job["casrn"],
                    "dtxsid": job["dtxsid"],
                })
                for feature_name in get_enabled_feature_names(args):
                    all_log_rows.append({
                        "row_idx": job["row_idx"],
                        "casrn": job["casrn"],
                        "dtxsid": job["dtxsid"],
                        "feature_type": feature_name,
                        "reason": f"Process crash: {e}",
                        "input_smiles": job["smiles"],
                    })

    result_map = {r["row_idx"]: r for r in all_results}

    final_rows = []
    for idx, meta_row in df_in.iterrows():
        result = result_map.get(idx, {
            "row_idx": idx,
            "casrn": meta_row["casrn"],
            "dtxsid": meta_row["dtxsid"],
        })
        final_rows.append(build_feature_row(meta_row, result, args))

    df_feature = pd.DataFrame(final_rows)

    ordered_columns = META_ORDER + get_feature_columns(args)
    df_feature = df_feature[ordered_columns]

    df_feature.to_csv(output_path, index=False, encoding="utf-8-sig")
    write_error_csv(error_output_path, all_log_rows)

    feature_error_counts = (
        pd.DataFrame(all_log_rows)["feature_type"].value_counts().to_dict()
        if all_log_rows else {}
    )

    print("\n========== Feature generation summary ==========")
    print(f"Total compounds: {len(df_feature)}")
    print(f"Feature CSV written to: {output_path}")
    print(f"Error CSV written to: {error_output_path}")
    print(f"Total feature-level errors: {len(all_log_rows)}")
    if feature_error_counts:
        print(f"Errors per feature: {feature_error_counts}")
    print("=================================\n")


if __name__ == "__main__":
    main()
