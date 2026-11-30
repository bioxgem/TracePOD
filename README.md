# TracePOD

Chronic non-cancer points of departure (PODs) exist for only a small fraction of chemicals in commerce, because the rodent bioassays behind them cannot be run at inventory scale. TracePOD is a random-forest model that predicts surrogate oral PODs from the connection table alone — functional groups, rings, BRICS fragments, Murcko scaffolds, atom counts and circular atom environments — with every descriptor kept as its own column instead of hashed into a fingerprint. Because each column names a substructure, TreeSHAP attributes every prediction back to the atoms that drive it.

This repository provides what is needed to apply the published model: the prediction code, the feature-generation code, the model metadata and the datasets. For the methodology, see

> TracePOD: Interpretable AI Reveals Structural Determinants of Points of Departure across Environmental, Pharmaceutical, and Marketed Chemicals
>
> Yu-Tang Chang, Jung-Yu Lee, Jinn-Moon Yang

## Contents

| Path | What it is |
| --- | --- |
| `application/model_prediction.py` | Applies the model to a feature table, writes predicted `log10(POD)` and per-chemical TreeSHAP attributions |
| `model/final_model_code/rf_final_model_metadata.json` | Feature names and order the model expects. Required: the serialized forest does not describe its own input layout |
| `feature/feature_generate_code/` | Feature generation: `feature_generate_nc.py` (CHECKMOL, PubChem, RING, ECFP, atom counts, metals, stereo, Ro5), `ECFP_raw_bit_generate.ipynb` (Morgan raw bits), `BRICS_Murcko_feature.ipynb` (BRICS fragments and Murcko scaffolds) |
| `generate/` | The 168 PubChem and 147 ring-system substructure queries used by feature generation |
| `dataset/` | `EX_4754.csv`, the 4,754 chemicals the model is trained on, and `BS_1844.csv`, the baseline set, both with CASRN, DTXSID, name, study count, `log10(POD)` and SMILES; `drugbank_2166_info.csv`, 2,166 marketed pharmaceuticals; `marketed_126034.csv`, a 126,034-chemical market inventory |
| `feature/` | Feature matrices for the two training sets: `ex_4754_old.csv` (1,067 features) and `bs_1844_old.csv` |

The model takes 757 features. The training matrices in `feature/` are the complete ones, before sparse and redundant features were dropped; `rf_final_model_metadata.json` lists the 757 that are kept.

### On Zenodo

The files too large for GitHub are archived on Zenodo at [doi:10.5281/zenodo.24691811](https://doi.org/10.5281/zenodo.24691811):

- `rf_final_model.joblib`, the trained random forest (313 MiB), with a copy of `rf_final_model_metadata.json` so that the record can be used on its own
- the three feature tables for the 126,034-chemical market inventory (`db_market_old.csv`, `marketed_126034_rawbits_4754.csv`, `marketed_126034_brics_murcko_4754.csv`, 444 MiB together). They are provided so the market set can be predicted without regenerating its features, which needs the third-party CHECKMOL and MATCHMOL executables

## Data sources

Surrogate PODs and chemical structures are curated from the following references:

- [Surrogate oral PODs for 10,145 chemicals](https://doi.org/10.1289/EHP11524), the 25th percentile of the POD distribution across the underlying studies, were taken from [Aurisano et al., _Environ Health Perspect_, 2023](https://doi.org/10.1289/EHP11524)
- The underlying in vivo study records were taken from the U.S. EPA [ToxValDB](https://doi.org/10.23645/epacomptox.20394501) by [Wall et al., _Comput Toxicol_, 2025](https://doi.org/10.1016/j.comtox.2025.100365)
- SMILES and DTXSID identifiers were retrieved from the [CompTox Chemicals Dashboard](https://comptox.epa.gov/dashboard) by [Williams et al., _J Cheminform_, 2017](https://doi.org/10.1186/s13321-017-0247-6) and from [PubChem](https://pubchem.ncbi.nlm.nih.gov/) by [Kim et al., _Nucleic Acids Res_, 2023](https://doi.org/10.1093/nar/gkac956)
- Structures were standardized with the QSAR-ready workflow of [OPERA v2.9](https://github.com/NIEHS/OPERA) by [Mansouri et al., _J Cheminform_, 2018](https://doi.org/10.1186/s13321-018-0263-1)
- The CHECKMOL (204), PUBCHEM (168) and RING (147) features are generated with [checkmol / matchmol](https://homepage.univie.ac.at/norbert.haider/cheminf/cmmm.html) by [Haider, _Molecules_, 2010](https://doi.org/10.3390/molecules15085079). The 168 and 147 moiety queries are provided in `generate/`; the two executables are third-party binaries and are not redistributed, see [generate/README.md](generate/README.md)
- Fragment and scaffold features follow BRICS by [Degen et al., _ChemMedChem_, 2008](https://doi.org/10.1002/cmdc.200800178) and the frameworks of [Bemis and Murcko, _J Med Chem_, 1996](https://doi.org/10.1021/jm9602928)
- Attribution uses TreeSHAP by [Lundberg et al., _Nat Mach Intell_, 2020](https://doi.org/10.1038/s42256-019-0138-9)

The application sets are curated from the following references:

- [2,166 marketed pharmaceuticals](https://go.drugbank.com/) with dosage form and route were taken from DrugBank 6.0 by [Knox et al., _Nucleic Acids Res_, 2024](https://doi.org/10.1093/nar/gkad976) and grouped by [WHO ATC classification](https://atcddd.fhi.no/atc_ddd_index/). They are listed in `dataset/drugbank_2166_info.csv`; DrugBank requires a licence for commercial use
- The [126,034-chemical market inventory](https://doi.org/10.1021/acs.est.3c05300) was assembled by [von Borries et al., _Environ Sci Technol_, 2023](https://doi.org/10.1021/acs.est.3c05300) from the CompTox Chemicals Dashboard v2.1. `dataset/marketed_126034.csv` lists those chemicals with the standardized structures used here

## Installation

Python 3.11.

```bash
git clone https://github.com/bioxgem/TracePOD.git

cd TracePOD
```

```bash
conda create -n tracepod python=3.11

conda activate tracepod

pip install -r requirements.txt
```

`scikit-learn` is pinned to 1.7.2 because a random forest serialized with `joblib` only loads reliably under the version that wrote it, and 1.7.2 is the version recorded inside the trained model.

## Usage

Scripts resolve their paths relative to the repository root and read and write under `data/`, which is not tracked.

### 1. Put the model in place

Download `rf_final_model.joblib` from [Zenodo](https://doi.org/10.5281/zenodo.24691811) and place it beside its metadata, where `application/` looks for it:

```bash
mkdir -p data/rf_final_model/nc_4754_old_JP_nested

cp model/final_model_code/rf_final_model_metadata.json data/rf_final_model/nc_4754_old_JP_nested/

cp /path/to/rf_final_model.joblib data/rf_final_model/nc_4754_old_JP_nested/
```

### 2. Predict the market inventory

Download the three market feature tables from [Zenodo](https://doi.org/10.5281/zenodo.24691811) into `feature/`, then:

```bash
python application/model_prediction.py --set marketed
```

### 3. Predict the DrugBank pharmaceuticals

Their features are generated from `dataset/drugbank_2166_info.csv`. Feature generation needs `checkmol` and `matchmol` in `generate/`; see [generate/README.md](generate/README.md) for where to get them.

```bash
cd feature/feature_generate_code

python feature_generate_nc.py     -p ../../dataset/drugbank_2166_info.csv     -o ../../data/validation_drugbank/db_feature_generate/db_2166_old.csv     --base-generate-path ../../generate
```

Then add the raw-bit and BRICS/Murcko features with the two notebooks in `feature/feature_generate_code/`, and run:

```bash
python application/model_prediction.py --set drugbank
```

### Your own chemicals

Generate the same three feature tables for your chemicals in the same way, starting from a CSV with a SMILES column, and add an entry for them to `SETS` at the top of `application/model_prediction.py`. The script keeps the 757 features listed in the metadata, in the order the model expects, and stops if any are missing.

Predictions are most reliable for chemicals that resemble the training set; `dataset/EX_4754.csv` lists it.

### Output

For each set, `model_prediction.py` writes to the set's output directory under `data/`:

- `shap_matrix.csv`: one row per chemical, with the predicted `log10(POD)` in `model_prediction` followed by the TreeSHAP value of every feature
- `selected_feature_matrix.csv`: the 757 feature values the model was given
- `shap_feature_summary_full.csv`, `feature_mean_shap_list.csv` and the beeswarm and box plots: which features drive the predictions across the set

## Contact Information

All technical questions pertaining to the TracePOD datasets and associated scripts should be directed to [BioXGEM](https://bioxgem.life.nctu.edu.tw/bioxgem/).

We appreciate your interest in our published work.
