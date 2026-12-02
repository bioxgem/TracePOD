# -*- coding: utf-8 -*-
"""
Build the supplementary descriptor-interpretation table for the 18 features
shown in Figure 5A (SHAP beeswarm, OOF random-forest model).

The "representative structure" column shows the feature itself as a generic
fragment, not a whole example molecule. For checkmol descriptors the fragment
and the R/X conventions follow the official functional-group table published
with checkmol (Haider, Molecules 2010, 15, 5079-5092); that table is a
third-party document and is not redistributed here, see generate/README.md.

Outputs
-------
Table_S_descriptor_interpretation.docx   paper-format table (landscape)
Table_S_descriptor_interpretation.csv    text mirror, SMARTS retained there
fragments/*.png                          fragment drawings

The .docx is gitignored along with the rest of the manuscript material; the
.csv mirror and the drawings are committed, and re-running this script
regenerates all three.

Sources
-------
feature/ex_4754_old.csv                               SMILES + feature values
feature/ex_4754_binary_feature_presence_analysis.csv  n and mean|SHAP| (binary)
shap_table/oof_shap_matrix.csv                        SHAP values (continuous)

The SHAP matrix is 50 MB and is archived on Zenodo rather than committed; see
"Model and data availability" in the top-level README. The PubChem (168) and
RING (147) .mol queries that the `mol` interpretation source decodes are under
generate/.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Inches, RGBColor

RDLogger.DisableLog("rdApp.*")

# Resolved from this file rather than hardcoded, so the script runs from any
# checkout. shap_table/ sits directly under the repository root.
REPO = Path(__file__).resolve().parents[1]
HERE = REPO / "shap_table"
IMG_DIR = HERE / "fragments"
IMG_DIR.mkdir(exist_ok=True)

FEATURE_CSV = REPO / "feature" / "ex_4754_old.csv"
BINARY_CSV = REPO / "feature" / "ex_4754_binary_feature_presence_analysis.csv"
SHAP_CSV = HERE / "oof_shap_matrix.csv"

FONT = "Times New Roman"


# =========================================================
# Feature definitions
#
# frag    SMILES of the fragment drawn in the table; atom map numbers mark
#         atoms whose displayed label is overridden through "labels"
# labels  {atom map number: displayed label}
# rgroup  R/X legend printed under the drawing
# source  how the interpretation was obtained:
#           mol  - decoded from the .mol query used for fingerprint generation
#           ecfp - decoded from the Morgan bit environment
#           code - read from feature_generate_nc.py
#           pdf  - checkmol functional-group table (name, code and general
#                  structure are taken from the table itself)
# =========================================================
FEATURES = [
    dict(
        fid="PUBCHEM_61", kind="binary", source="mol",
        name="ortho-Dichlorobenzene ring",
        remark="benzene ring bearing two chlorine atoms on adjacent carbons",
        smarts="[#17]-c1c(-[#17])cccc1",
        frag="Clc1ccccc1Cl", labels={}, rgroup=None,
    ),
    dict(
        fid="193_1688374977", kind="binary", source="ecfp",
        name="Thiophosphoryl group (P=S)",
        remark="Morgan radius-1 environment centred on sulfur; signature of "
               "organothiophosphate insecticides",
        smarts="[#16]=[#15]",
        frag="S=[P:1]([*:2])([*:3])[*:4]",
        labels={2: "R", 3: "R", 4: "R"},
        rgroup="R = any substituent",
    ),
    dict(
        fid="RING_8", kind="binary", source="mol",
        name="Pyrrolidine ring",
        remark="saturated five-membered ring containing one nitrogen",
        smarts="[#7]1-[#6]-[#6]-[#6]-[#6]-1",
        frag="C1CCNC1", labels={}, rgroup=None,
    ),
    dict(
        fid="CHECKMOL_61", kind="binary", source="pdf",
        name="Halogen derivative",
        remark="checkmol group 061, code XX000000",
        smarts="[F,Cl,Br,I][#6]",
        frag="[*:1][*:2]", labels={1: "R", 2: "X"},
        rgroup="X = F, Cl, Br, I;  R = alkyl, alkenyl, aryl",
    ),
    dict(
        fid="PUBCHEM_40", kind="binary", source="mol",
        name="meta-Dichlorobenzene ring",
        remark="benzene ring bearing two chlorine atoms in 1,3-relationship",
        smarts="[#17]-c1cccc(-[#17])c1",
        frag="Clc1cccc(Cl)c1", labels={}, rgroup=None,
    ),
    dict(
        fid="116_1026928756", kind="binary", source="ecfp",
        name="Thioether sulfur",
        remark="Morgan radius-0 environment: neutral acyclic divalent sulfur "
               "carrying no hydrogen",
        smarts="[SX2H0;!R;!a]",
        frag="[*:1][S:2][*:3]", labels={1: "R", 3: "R"},
        rgroup="R = C, S, P or N substituent",
    ),
    dict(
        fid="AC_X_total", kind="count", source="code",
        name="Halogen atom count",
        remark="number of F, Cl, Br and I atoms per molecule",
        smarts="[F,Cl,Br,I]",
        frag=None, labels={}, text_frag="X",
        rgroup="X = F, Cl, Br, I; counted anywhere in the molecule",
    ),
    dict(
        fid="CHECKMOL_32", kind="binary", source="pdf",
        name="1,2-Diol",
        remark="checkmol group 032, code O1H0CO1H",
        smarts="[OX2H][CX4][CX4][OX2H]",
        frag="OC([*:1])([*:2])C([*:3])([*:4])O",
        labels={1: "R", 2: "R", 3: "R", 4: "R"},
        rgroup="R = H, alkyl, aryl",
    ),
    dict(
        fid="CHECKMOL_29", kind="binary", source="pdf",
        name="Primary alcohol",
        remark="checkmol group 029, code O1H1C000",
        smarts="[OX2H][CX4H2][#6]",
        frag="[*:1]CO", labels={1: "R"},
        rgroup="R = alkyl, aryl",
    ),
    dict(
        fid="AC_S_total", kind="count", source="code",
        name="Sulfur atom count",
        remark="number of sulfur atoms per molecule",
        smarts="[#16]",
        frag=None, labels={}, text_frag="S",
        rgroup="any sulfur atom; counted anywhere in the molecule",
    ),
    dict(
        fid="AC_P_total", kind="count", source="code",
        name="Phosphorus atom count",
        remark="number of phosphorus atoms per molecule",
        smarts="[#15]",
        frag=None, labels={}, text_frag="P",
        rgroup="any phosphorus atom; counted anywhere in the molecule",
    ),
    dict(
        fid="Ro5_LogP", kind="continuous", source="code",
        name="Calculated lipophilicity (log P)",
        remark="Crippen log P (RDKit Crippen.MolLogP); whole-molecule property",
        smarts=None, frag=None, labels={}, rgroup=None,
    ),
    dict(
        fid="RING_13", kind="binary", source="mol",
        name="Indole ring system",
        remark="benzene ring ortho-fused to a pyrrole ring",
        smarts="c1ccc2[nH]ccc2c1",
        frag="c1ccc2[nH]ccc2c1", labels={}, rgroup=None,
    ),
    dict(
        fid="PUBCHEM_49", kind="binary", source="mol",
        name="ortho-Dioxygenated benzene ring",
        remark="two oxygen substituents on adjacent ring carbons; matches "
               "catechol, guaiacol and methylenedioxyphenyl",
        smarts="[#8]-c1c(-[#8])cccc1",
        frag="[*:1]Oc1ccccc1O[*:2]", labels={1: "R", 2: "R"},
        rgroup="R = H, alkyl, or R-R joined (methylenedioxy)",
    ),
    dict(
        fid="CHECKMOL_75", kind="binary", source="pdf",
        name="Carboxylic acid derivative",
        remark="checkmol group 075, code C3O20000",
        smarts="[CX3](=[OX1])[O,N,S]",
        frag="[*:1]C(=O)[*:2]", labels={1: "R", 2: "X"},
        rgroup="R = H, alkyl, aryl;  X = any hetero atom",
    ),
    dict(
        fid="CHECKMOL_27", kind="binary", source="pdf",
        name="Hydroxy compound",
        remark="checkmol group 027, code O1H00000; alcohol or phenol",
        smarts="[OX2H][#6;!$([CX3]=[OX1])]",
        frag="[*:1]O", labels={1: "R"},
        rgroup="R = alkyl, aryl",
    ),
    dict(
        fid="CHECKMOL_63", kind="binary", source="pdf",
        name="Alkyl fluoride",
        remark="checkmol group 063, code XF00C000",
        smarts="[FX1][CX4;!$(C(F)(F)F)]",
        frag="[*:1]F", labels={1: "R"},
        rgroup="R = alkyl",
    ),
    dict(
        fid="Ro5_MolWt", kind="continuous", source="code",
        name="Molecular weight",
        remark="average molecular weight (RDKit Descriptors.MolWt); "
               "whole-molecule property",
        smarts=None, frag=None, labels={}, rgroup=None,
    ),
]


# =========================================================
# Load data
# =========================================================
def read_csv_clean(path):
    df = pd.read_csv(path, low_memory=False)
    df.columns = [str(c).lstrip("\ufeff").strip() for c in df.columns]
    return df


feat = read_csv_clean(FEATURE_CSV)
binary = read_csv_clean(BINARY_CSV)
binary["key"] = binary["feature"].astype(str).str.replace("#", "", regex=False).str.strip()
binary = binary.set_index("key")

shap = read_csv_clean(SHAP_CSV)

if not (feat["casrn"].astype(str).values == shap["casrn"].astype(str).values).all():
    raise SystemExit("feature matrix and SHAP matrix are not row-aligned by casrn")


def feature_column(fid):
    for candidate in (fid, "#" + fid):
        if candidate in feat.columns:
            return candidate
    raise KeyError(fid)


def stats_for(fid, kind):
    """Return (n_carriers, mean_abs_shap_among_carriers)."""
    if kind == "binary" and fid in binary.index:
        row = binary.loc[fid]
        return int(row["n_x_eq_1"]), float(row["mean_abs_shap_x_eq_1"])

    x = pd.to_numeric(feat[feature_column(fid)], errors="coerce").to_numpy(float)
    s = pd.to_numeric(shap["shap__" + feature_column(fid)], errors="coerce").to_numpy(float)
    mask = np.isfinite(x) & (x != 0)
    return int(mask.sum()), float(np.abs(s[mask]).mean())


# =========================================================
# Fragment drawings
# =========================================================
def draw_fragment(entry):
    """Draw the feature itself as a generic fragment, with R/X labels."""
    if entry["frag"] is None:
        return None

    mol = Chem.MolFromSmiles(entry["frag"], sanitize=False)
    if mol is None:
        raise SystemExit(f"cannot parse fragment for {entry['fid']}")
    Chem.SanitizeMol(mol, Chem.SanitizeFlags.SANITIZE_ALL
                     ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)

    for atom in mol.GetAtoms():
        tag = atom.GetAtomMapNum()
        if tag:
            atom.SetAtomMapNum(0)
            label = entry["labels"].get(tag)
            if label:
                atom.SetProp("atomLabel", label)
                atom.SetNoImplicit(True)
                atom.SetNumExplicitHs(0)

    rdDepictor.Compute2DCoords(mol)

    # RDKit default element colouring, standard label-to-bond proportions
    drawer = rdMolDraw2D.MolDraw2DCairo(360, 270)
    opts = drawer.drawOptions()
    opts.clearBackground = True
    opts.includeRadicals = False
    opts.padding = 0.06
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()

    path = IMG_DIR / f"{entry['fid']}.png"
    path.write_bytes(drawer.GetDrawingText())
    return path


# =========================================================
# Assemble rows
# =========================================================
rows = []
for entry in FEATURES:
    n, mean_abs = stats_for(entry["fid"], entry["kind"])
    rows.append(dict(entry, n=n, mean_abs_shap=mean_abs, image=draw_fragment(entry)))

rows.sort(key=lambda r: r["mean_abs_shap"], reverse=True)

print("rank order (should match Figure 5A, top to bottom):")
for i, r in enumerate(rows, 1):
    print(f"  {i:2d}. {r['fid']:16s} n={r['n']:5d}  mean|SHAP|={r['mean_abs_shap']:.4f}")


# =========================================================
# Word output
# =========================================================
def set_cell_border(cell, **kwargs):
    """Each edge takes (style, size) or None for no border."""
    tcPr = cell._tc.get_or_add_tcPr()
    for existing in tcPr.findall(qn("w:tcBorders")):
        tcPr.remove(existing)
    borders = OxmlElement("w:tcBorders")
    for edge in ("top", "bottom", "left", "right"):
        spec = kwargs.get(edge)
        element = OxmlElement(f"w:{edge}")
        if spec is None:
            element.set(qn("w:val"), "nil")
        else:
            style, size = spec
            element.set(qn("w:val"), style)
            element.set(qn("w:sz"), str(size))
            element.set(qn("w:color"), "000000")
        borders.append(element)
    tcPr.append(borders)


RULE_HEAVY = ("single", 18)   # table top and bottom
RULE_HEAD = ("single", 12)    # below the header row
RULE_ROW = ("dashed", 4)      # between data rows
RULE_COL = ("dotted", 4)      # between columns


def style_run(run, size=8, bold=False, italic=False):
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = RGBColor(0, 0, 0)
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs"):
        rFonts.set(qn(attr), FONT)


def write_cell(cell, text, size=8, bold=False, italic=False, align="left"):
    cell.text = ""
    para = cell.paragraphs[0]
    para.alignment = {
        "left": WD_ALIGN_PARAGRAPH.LEFT,
        "center": WD_ALIGN_PARAGRAPH.CENTER,
    }[align]
    para.paragraph_format.space_before = Pt(2)
    para.paragraph_format.space_after = Pt(2)
    style_run(para.add_run(text), size=size, bold=bold, italic=italic)
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER


doc = Document()

section = doc.sections[0]
section.orientation = WD_ORIENT.LANDSCAPE
section.page_width, section.page_height = section.page_height, section.page_width
for attr in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
    setattr(section, attr, Inches(0.8))

normal = doc.styles["Normal"]
normal.font.name = FONT
normal.font.size = Pt(9)

caption = doc.add_paragraph()
caption.paragraph_format.space_after = Pt(6)
style_run(caption.add_run("Table S1. "), size=9, bold=True)
style_run(caption.add_run(
    "Chemical interpretation of the 18 structural descriptors retained in the "
    "final random-forest model (Figure 5A). Descriptors are ordered by the mean "
    "absolute SHAP value among feature carriers, matching the top-to-bottom order "
    "of Figure 5A. Each structure shows the feature itself as a generic fragment; "
    "for checkmol descriptors the fragment and the R/X conventions follow the "
    "official functional-group table."
), size=9)

headers = [
    "Feature ID",
    "Descriptor name",
    "Representative structure",
    "n",
    "Mean |SHAP|",
]
widths = [Inches(1.40), Inches(3.05), Inches(2.85), Inches(0.70), Inches(0.95)]

table = doc.add_table(rows=1, cols=len(headers))
table.autofit = False

last = len(headers) - 1
for i, (cell, header, width) in enumerate(zip(table.rows[0].cells, headers, widths)):
    write_cell(cell, header, size=8, bold=True,
               align="center" if header in ("n", "Mean |SHAP|", "Representative structure") else "left")
    cell.width = width
    set_cell_border(
        cell,
        top=RULE_HEAVY, bottom=RULE_HEAD,
        left=None if i == 0 else RULE_COL,
        right=None if i == last else RULE_COL,
    )

for r in rows:
    cells = table.add_row().cells
    for cell, width in zip(cells, widths):
        cell.width = width

    write_cell(cells[0], r["fid"], size=8)

    write_cell(cells[1], r["name"], size=8)

    # fragment drawing + R/X legend
    cells[2].text = ""
    para = cells[2].paragraphs[0]
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para.paragraph_format.space_before = Pt(2)
    para.paragraph_format.space_after = Pt(1)
    if r["image"] is not None:
        para.add_run().add_picture(str(r["image"]), width=Inches(1.25))

    if r["image"] is not None and r["rgroup"]:
        legend = cells[2].add_paragraph()
        legend.alignment = WD_ALIGN_PARAGRAPH.CENTER
        legend.paragraph_format.space_before = Pt(0)
        legend.paragraph_format.space_after = Pt(2)
        style_run(legend.add_run(r["rgroup"]), size=7, italic=True)
    cells[2].vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    n_text = f"{r['n']:,}" if r["kind"] != "continuous" else f"{r['n']:,} (all)"
    write_cell(cells[3], n_text, size=8, align="center")
    write_cell(cells[4], f"{r['mean_abs_shap']:.4f}", size=8, align="center")

    for i, cell in enumerate(cells):
        set_cell_border(
            cell,
            bottom=RULE_ROW,
            left=None if i == 0 else RULE_COL,
            right=None if i == last else RULE_COL,
        )

for i, cell in enumerate(table.rows[-1].cells):
    set_cell_border(
        cell,
        bottom=RULE_HEAVY,
        left=None if i == 0 else RULE_COL,
        right=None if i == last else RULE_COL,
    )

notes = [
    "n, number of chemicals in the modelling set (N = 4,754) carrying the feature, "
    "defined as a non-zero descriptor value. For the two whole-molecule properties "
    "(log P and molecular weight) every chemical is a carrier, so n = 4,754 and the "
    "reported value equals the global mean absolute SHAP value.",
    "Mean |SHAP|, mean absolute out-of-fold SHAP value computed over feature "
    "carriers only, as used to order Figure 5A.",
    "PubChem (PUBCHEM_*) and ring (RING_*) descriptors were decoded from the "
    "substructure query files used for fingerprint generation; re-matching the "
    "decoded fragment against the modelling set reproduces the reported n exactly.",
    "ECFP descriptors are named as <folded bit>_<Morgan identifier> and were decoded "
    "by re-enumerating Morgan atom environments (radius 3) over the modelling set.",
    "checkmol descriptors (CHECKMOL_*) follow the group name, code and general "
    "structure of the checkmol functional-group table (Haider, N. Molecules 2010, "
    "15, 5079-5092).",
]
for i, text in enumerate(notes):
    para = doc.add_paragraph()
    para.paragraph_format.space_before = Pt(4 if i == 0 else 1)
    para.paragraph_format.space_after = Pt(0)
    style_run(para.add_run(f"{chr(97 + i)} "), size=7.5, bold=True)
    style_run(para.add_run(text), size=7.5)

docx_path = HERE / "Table_S_descriptor_interpretation_v2.docx"
try:
    doc.save(docx_path)
except PermissionError:
    raise SystemExit(f"{docx_path.name} is open in Word; close it and re-run.")

csv_path = HERE / "Table_S_descriptor_interpretation.csv"
pd.DataFrame([{
    "feature_id": r["fid"],
    "descriptor_name": r["name"],
    "remark": r["remark"],
    "fragment_smiles": r["frag"] or r.get("text_frag") or "",
    "r_group_legend": r["rgroup"] or "",
    "smarts_used_for_verification": r["smarts"] or "",
    "n_carriers": r["n"],
    "mean_abs_shap_carriers": round(r["mean_abs_shap"], 4),
    "interpretation_source": r["source"],
} for r in rows]).to_csv(csv_path, index=False, encoding="utf-8-sig")

print(f"\nsaved: {docx_path}")
print(f"saved: {csv_path}")
print(f"saved: {IMG_DIR} ({len(list(IMG_DIR.glob('*.png')))} fragments)")
