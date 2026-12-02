from pathlib import Path

# Paths are resolved relative to the repository root so the code runs anywhere.
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data"

import argparse
import subprocess
import sys


DEFAULT_INPUT_FILE = Path(f"{DATA_ROOT}/train_set_feature_selection/nc_1844_old_JP.csv")
DEFAULT_OUTER_CV_FILE = Path(f"{DATA_ROOT}/train_ML_models/outer_cv_split/nc_1844/cv_indices.json")
DEFAULT_OUTPUT_ROOT = Path(f"{DATA_ROOT}/train_ML_models/nc_1844_JP")

MODEL_SPECS = [
    ("mlr", "nested_cv_mlr.py"),
    ("knn", "nested_cv_knn.py"),
    ("svr", "nested_cv_svr.py"),
    ("rf", "nested_cv_rf.py"),
    ("xgb", "nested_cv_xgb.py"),
    ("nn", "nested_cv_nn.py"),
]


def parse_args():
    parser = argparse.ArgumentParser(description="Run all nested CV model scripts.")
    parser.add_argument("--input-file", type=Path, default=DEFAULT_INPUT_FILE)
    parser.add_argument("--outer-cv-file", type=Path, default=DEFAULT_OUTER_CV_FILE)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--python-executable", type=str, default=sys.executable)
    parser.add_argument("--models", nargs="*", default=[name for name, _ in MODEL_SPECS])
    parser.add_argument("--nn-device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--continue-on-error", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    selected_models = set(args.models)

    for model_name, script_name in MODEL_SPECS:
        if model_name not in selected_models:
            continue

        script_path = script_dir / script_name
        output_dir = args.output_root / model_name
        command = [
            args.python_executable,
            str(script_path),
            "--input-file",
            str(args.input_file),
            "--outer-cv-file",
            str(args.outer_cv_file),
            "--output-dir",
            str(output_dir),
        ]
        if model_name == "nn":
            command.extend(["--device", args.nn_device])

        print(f"Running {model_name}: {' '.join(command)}", flush=True)
        completed = subprocess.run(command, check=False)
        if completed.returncode != 0 and not args.continue_on_error:
            raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
