# TracePOD

Chronic non-cancer points of departure (PODs) exist for only a small fraction of chemicals in commerce, because the rodent bioassays behind them cannot be run at inventory scale. We developed TracePOD, a random-forest framework that predicts surrogate oral PODs from the connection table alone — functional groups, rings, BRICS fragments, Murcko scaffolds, atom counts and circular atom environments — with every descriptor kept as its own column instead of hashed into a fingerprint. Because each column names a substructure, out-of-fold SHAP attributes a prediction back to the atoms that drive it. The model is applied to 2,166 marketed pharmaceuticals and to a 126,034-chemical market inventory.

![](Figure1.png)
**Overview of the TracePOD framework.**

This repository hosts the source code used for the data processing within our study, alongside all relevant raw data/files. For comprehensive details regarding the methodology, please refer to
> TracePOD: Interpretable AI Reveals Structural Determinants of Points of Departure across Environmental, Pharmaceutical, and Marketed Chemicals
>
> Yu-Tang Chang, Jung-Yu Lee, Jinn-Moon Yang

## Description

![](Figure2.png)
**Dataset preparation, feature pre-processing and nested cross-validation.**

The model is trained on 4,754 chemicals with surrogate oral PODs and evaluated with nested 10-fold cross-validation, so that feature selection and preprocessing are fitted inside each training fold.

* **Feature generation.** `feature/feature_generate_code/` builds the CHECKMOL, PubChem, RING, ECFP, atom-count, metal, stereo and Ro5 features, the Morgan raw-bit matrix, and the BRICS and Murcko features; `feature_analysis.ipynb` then drops sparse and redundant features, taking the 4,754-chemical matrix from 1,067 features to the 757 the model is trained on. The deposited matrices are the complete ones, before that reduction: `feature/ex_4754_old.csv` (4,754 chemicals, 1,067 features) and `feature/bs_1844_old.csv` (1,844 chemicals, the baseline set supported by more than three underlying studies).
* **Model selection and the final model.** `feature/feature_compare_code/` compares feature sets and `model/model_compare_code/` compares six model families on identical outer folds. `model/final_model_code/` fits the final random forest, computes out-of-fold SHAP values and plots them.
* **Interpretation.** `model/model_interpretation_code/` covers structural coverage, the baseline-versus-expanded comparison and the chemical-space projections. The descriptor columns are defined by the moiety queries in `generate/`: `PUBCHEM_*` by `generate/PCFP_168/` and `RING_*` by `generate/RD_147/`. The `CHECKMOL_*` codes are checkmol's own functional-group table, which is third-party and not redistributed here; the substructures the paper singles out are named in its supplementary tables.
* **Application.** `application/` applies the final model to the 2,166 DrugBank pharmaceuticals listed in `dataset/drugbank_2166_info.csv`, groups the predictions by ATC class, and projects them together with the market inventory.

`dataset/` holds the four sets: `EX_4754.csv`, the 4,754 chemicals the model is trained on, and `BS_1844.csv`, the baseline set, both with CASRN, DTXSID, name, study count, `log10(POD)` and SMILES; and the two application sets, `drugbank_2166_info.csv` and `marketed_126034.csv`. The surrogate POD values are Aurisano et al.'s and the market inventory is von Borries et al.'s; see Data sources for both.

### Results deposited here

| File | What it is |
| --- | --- |
| `model/final_model_code/output/rf_nested_summary.json` | The nested 10-fold cross-validation record: the search space, the per-fold metrics and best parameters, the pooled outer-CV metrics reported in the paper, parameter stability, and the final parameters |
| `model/final_model_code/output/oof_shap_matrix.csv` | Out-of-fold TreeSHAP values for the 4,754 training chemicals, 597 columns: 11 identifier and bookkeeping columns followed by 586 `shap__*` columns. The values are exact, so `shap_base_value + shap_sum` reconstructs each prediction |
| `application/output/commercial_drugbank_tsne_embedding.csv` | Predicted `log10(POD)` for the marketed chemicals and the 2,166 DrugBank compounds, with ATC codes, the nutraceutical flag, and the t-SNE coordinates behind the chemical-space figures |

`model_prediction` in the embedding table is `log10(POD)` in mg/kg-day, not the POD itself.

### Two things are not deposited

**The trained forest** is 313 MB, over GitHub's file limit. It is not needed to reproduce the work: `model/final_model_code/rf_final_model_metadata.json` records the parameters it was fitted with and the names and order of its 757 input features, so `10fold_rf_4754.py` refits the same model. Random seeds are fixed at every split, search and fit.

**The feature tables for the market inventory** are 276 MB. They are feature-generation output rather than source data, and are regenerated from the SMILES in `dataset/marketed_126034.csv` with the code in `feature/feature_generate_code/`. The predictions made from them are deposited, as above.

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

## Installation and setup

### Project dependencies

This project uses `Python` version 3.11.

The following `Python` packages are used in this repository:
- `scikit-learn` (v1.7.2)
- `numpy`
- `pandas`
- `scipy`
- `scikit-optimize`
- `rdkit`
- `shap`
- `xgboost`
- `torch`
- `joblib`
- `matplotlib`
- `seaborn`
- `tqdm`
- `openpyxl`

`scikit-learn` is pinned because the recorded model parameters, and the preprocessing they describe, were fitted under that version.

### Project initialization

```bash
git clone https://github.com/bioxgem/TracePOD.git

cd TracePOD
```

```bash
conda create -n tracepod python=3.11

conda activate tracepod

pip install -r requirements.txt
```

## Usage instructions

Every script resolves its paths relative to the repository root and reads and writes under `data/`, which is not tracked. Each one names its inputs in a `User config` block at the top and takes no arguments, except where shown below.

### Feature pre-processing

The matrices in `feature/` are the complete ones, before reduction: `ex_4754_old.csv` carries all 1,067 generated features. The model stages read the reduced matrix that `feature/feature_generate_code/feature_analysis.ipynb` produces from it, 757 features for the 4,754 set, which is the number recorded in `rf_final_model_metadata.json`. Run that notebook first and write its output to both paths below, because the model stages read it from two places:

```
data/feature_generate/nc_4754_old_JP.csv
data/train_set_feature_selection/nc_4754_old_JP.csv
```

The `_JP` suffix marks the reduced matrix throughout; a file named `_old` is the complete one. Feeding a complete matrix to a model stage runs, but it is not the published model: the feature pool and everything selected from it differ.

### The final model

In order. `nested_cv_split.py` writes the fold indices that the two stages after it read, so it runs first:

```bash
python model/final_model_code/nested_cv_split.py

python model/final_model_code/10fold_rf_4754.py

python model/final_model_code/nc_4754_oof_shap.py

python model/final_model_code/shap_analysis.py
```

`10fold_rf_4754.py` runs the nested cross-validation and then refits the final forest on all 4,754 chemicals, writing `rf_final_model.joblib` and `rf_nested_summary.json` under `data/`. The nested search is the slow step; the deposited `rf_nested_summary.json` records its measured runtime.

### Benchmarks

Both benchmarks in the paper run on the baseline set. `model/model_compare_code/` compares the six model families on `feature/bs_1844_old.csv`, which is deposited here, so it runs once that table and a matching fold split are in place. `feature/feature_compare_code/` compares the structural descriptors against RDKit physicochemical descriptors and the two combined; only the structural table is deposited, so the other two have to be regenerated from the SMILES in `dataset/BS_1844.csv` with RDKit. Both take `--input-file` and `--outer-cv-file`.

### Feature generation for an application set

Feature generation takes arguments, and needs `checkmol` and `matchmol` in `generate/`; see [generate/README.md](generate/README.md) for where to get them. It produces the CHECKMOL, PubChem, RING and related features; the notebooks in `feature/feature_generate_code/` then add the raw-bit, BRICS and Murcko features:

```bash
cd feature/feature_generate_code

python feature_generate_nc.py \
    -p ../../dataset/drugbank_2166_info.csv \
    -o ../../data/validation_drugbank/db_feature_generate/db_2166_old.csv \
    --base-generate-path ../../generate
```

The same command generates the market tables from `dataset/marketed_126034.csv`.

### Applying the model

With those tables in place, the model is applied to either set:

```bash
python application/model_prediction.py --set drugbank

python application/model_prediction.py --set marketed
```

For each set the script writes the predicted `log10(POD)` for every chemical, the TreeSHAP attribution matrix, and summaries and plots of the features that drive the predictions. `atc_analysis.py` then groups the DrugBank predictions by ATC class, and `commercial_tsne.py` projects both sets into the shared chemical space.

### Your own chemicals

Generate the same features for your chemicals, starting from a CSV with a SMILES column, and add an entry for them to `SETS` at the top of `application/model_prediction.py`. The features may be in one table or in several, which the script merges on the key identifier columns. It keeps the 757 features listed in the metadata, in the order the model expects, and stops if any are missing.

Predictions are most reliable for chemicals that resemble the training set; `dataset/EX_4754.csv` lists it.

## Contact Information

All technical questions pertaining to the TracePOD datasets and associated scripts should be directed to [BioXGEM](https://bioxgem.life.nctu.edu.tw/bioxgem/).

We appreciate your interest in our published work.
