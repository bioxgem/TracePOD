from pathlib import Path

# Paths are resolved relative to the repository root so the code runs anywhere.
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data"

import subprocess
import sys

PYTHON_EXECUTABLE = sys.executable

SCRIPT_PATH = Path(__file__).resolve().parent / "nested_cv_rf.py"
OUTER_CV_FILE = Path(f"{DATA_ROOT}/feature_compare/outer_cv_split/nc_1844/cv_indices.json")
OUTPUT_BASE_DIR = Path(f"{DATA_ROOT}/feature_compare")

FEATURE_CONFIGS = [
    {
        "feature_set_name": "nc_1844_mix_JP",
        "input_file": f"{DATA_ROOT}/feature_compare/nc_1844_mix_JP.csv",
    },
    {
        "feature_set_name": "nc_1844_old_JP",
        "input_file": f"{DATA_ROOT}/feature_compare/nc_1844_old_JP.csv",
    },
    {
        "feature_set_name": "nc_1844_rdkit_author_features",
        "input_file": f"{DATA_ROOT}/feature_compare/nc_1844_rdkit_author_features.csv",
    },
    {
        "feature_set_name": "nc_1844_rdkit_JP",
        "input_file": f"{DATA_ROOT}/feature_compare/nc_1844_rdkit_JP.csv",
    },
]


def main():
    for cfg in FEATURE_CONFIGS:
        cmd = [
            PYTHON_EXECUTABLE,
            str(SCRIPT_PATH),
            "--feature-set-name", cfg["feature_set_name"],
            "--input-file", cfg["input_file"],
            "--outer-cv-file", str(OUTER_CV_FILE),
            "--output-base-dir", str(OUTPUT_BASE_DIR),
        ]

        print(f"\n=== Running {cfg['feature_set_name']} ===", flush=True)
        print(" ".join(cmd), flush=True)

        result = subprocess.run(cmd)
        if result.returncode != 0:
            raise RuntimeError(f"Run failed for {cfg['feature_set_name']} with exit code {result.returncode}")

    print("\nAll feature sets finished.", flush=True)


if __name__ == "__main__":
    main()