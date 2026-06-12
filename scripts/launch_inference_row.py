#!/usr/bin/env python
"""Launch one inference job from a run-matrix CSV row."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

REQUIRED_COLUMNS = (
    "run_id",
    "subset_path",
    "subset_role",
    "model_pair",
    "target_model",
    "draft_model",
    "condition",
    "num_speculative_tokens",
    "max_new_tokens",
    "gpu",
    "max_model_len",
    "gpu_memory_utilization",
    "enforce_eager",
    "max_examples",
)

SUPPORTED_GPUS = frozenset({"a6000", "h200", "a100", "l40s"})


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def read_matrix_row(path: Path, row_index: int) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise SystemExit(f"Run matrix is empty: {path}")
    fieldnames = rows[0].keys()
    missing = [column for column in REQUIRED_COLUMNS if column not in fieldnames]
    if missing:
        raise SystemExit(f"Run matrix missing columns: {missing}")
    if row_index < 1 or row_index > len(rows):
        raise SystemExit(
            f"Row index {row_index} out of range for {len(rows)} rows in {path}"
        )
    return {key: (value or "").strip() for key, value in rows[row_index - 1].items()}


def parse_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes"}


def validate_row(row: dict[str, str]) -> None:
    from medspec.inference.conditions import get_condition

    gpu = row["gpu"]
    if gpu not in SUPPORTED_GPUS:
        raise SystemExit(f"Unsupported gpu {gpu!r}")

    expected_gpu = os.environ.get("MEDSPEC_GPU_TYPE")
    if expected_gpu and gpu != expected_gpu:
        raise SystemExit(
            f"Row gpu {gpu!r} does not match MEDSPEC_GPU_TYPE={expected_gpu!r}"
        )

    subset_path = Path(row["subset_path"])
    if not subset_path.is_file():
        raise SystemExit(f"Subset not found: {subset_path}")

    condition = get_condition(row["condition"])
    draft_model = row["draft_model"] or None
    if condition.uses_speculative_decoding and not draft_model:
        raise SystemExit("Speculative condition requires draft_model")
    if not condition.uses_speculative_decoding and draft_model:
        raise SystemExit("Target-only condition must not set draft_model")

    spec_tokens = int(row["num_speculative_tokens"])
    if not draft_model and spec_tokens != 0:
        raise SystemExit("Target-only run must use num_speculative_tokens=0")


def run_is_complete(run_dir: Path) -> bool:
    report_path = run_dir / "validation_report.json"
    if not report_path.is_file():
        return False
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    return bool(report.get("passed"))


def build_inference_command(row: dict[str, str], *, resume: bool) -> list[str]:
    root = repo_root()
    run_dir = root / "outputs" / row["run_id"]
    cmd = [
        sys.executable,
        str(root / "scripts" / "run_inference.py"),
        "--subset",
        row["subset_path"],
        "--subset-role",
        row["subset_role"],
        "--target-model",
        row["target_model"],
        "--condition",
        row["condition"],
        "--num-speculative-tokens",
        row["num_speculative_tokens"],
        "--batch-size",
        "1",
        "--max-new-tokens",
        row["max_new_tokens"],
        "--max-model-len",
        row["max_model_len"],
        "--gpu-memory-utilization",
        row["gpu_memory_utilization"],
        "--run-id",
        row["run_id"],
        "--out",
        str(run_dir),
    ]
    if row["draft_model"]:
        cmd.extend(["--draft-model", row["draft_model"]])
    if row["max_examples"]:
        cmd.extend(["--max-examples", row["max_examples"]])
    if parse_bool(row["enforce_eager"]):
        cmd.append("--enforce-eager")
    if resume:
        cmd.extend(["--resume", "--skip-existing"])
    return cmd


def build_validation_command(run_dir: Path) -> list[str]:
    root = repo_root()
    return [
        sys.executable,
        str(root / "scripts" / "validate_inference_outputs.py"),
        "--run-dir",
        str(run_dir),
        "--write-report",
        "--quiet",
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix_csv", type=Path)
    parser.add_argument("--row-index", type=int, required=True)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing them",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Do not pass --resume/--skip-existing to run_inference.py",
    )
    args = parser.parse_args()

    row = read_matrix_row(args.matrix_csv, args.row_index)
    validate_row(row)

    root = repo_root()
    run_dir = root / "outputs" / row["run_id"]
    resume = not args.no_resume

    if resume and run_is_complete(run_dir):
        print(f"Skipping completed run: {row['run_id']}")
        return 0

    run_dir.parent.mkdir(parents=True, exist_ok=True)
    inference_cmd = build_inference_command(row, resume=resume)
    validation_cmd = build_validation_command(run_dir)

    if args.dry_run:
        print(" ".join(inference_cmd))
        print(" ".join(validation_cmd))
        return 0

    print(f"Launching inference for run_id={row['run_id']}", flush=True)
    result = subprocess.run(inference_cmd, cwd=root, check=False)
    if result.returncode != 0:
        return result.returncode

    print(f"Validating run_dir={run_dir}", flush=True)
    return subprocess.run(validation_cmd, cwd=root, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
