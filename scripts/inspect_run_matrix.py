#!/usr/bin/env python
"""Inspect and validate a MedSpec inference run-matrix CSV."""

from __future__ import annotations

import argparse
import csv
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


def read_matrix_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path} has no header row")
        missing = [column for column in REQUIRED_COLUMNS if column not in reader.fieldnames]
        if missing:
            raise ValueError(f"{path} missing columns: {missing}")
        return [dict(row) for row in reader]


def validate_rows(rows: list[dict[str, str]]) -> list[str]:
    from medspec.inference.conditions import get_condition

    errors: list[str] = []
    seen_run_ids: set[str] = set()
    for index, row in enumerate(rows, start=1):
        prefix = f"row {index} ({row.get('run_id', 'unknown')})"
        run_id = row["run_id"].strip()
        if not run_id:
            errors.append(f"{prefix}: empty run_id")
        elif run_id in seen_run_ids:
            errors.append(f"{prefix}: duplicate run_id {run_id!r}")
        else:
            seen_run_ids.add(run_id)

        gpu = row["gpu"].strip()
        if gpu not in SUPPORTED_GPUS:
            errors.append(f"{prefix}: unsupported gpu {gpu!r}")

        subset_path = Path(row["subset_path"].strip())
        if not subset_path.is_file():
            errors.append(f"{prefix}: subset not found: {subset_path}")

        try:
            condition = get_condition(row["condition"].strip())
        except ValueError as exc:
            errors.append(f"{prefix}: {exc}")
            continue

        draft_model = row["draft_model"].strip() or None
        if condition.uses_speculative_decoding and not draft_model:
            errors.append(f"{prefix}: speculative condition requires draft_model")
        if not condition.uses_speculative_decoding and draft_model:
            errors.append(f"{prefix}: target-only condition must not set draft_model")

        try:
            spec_tokens = int(row["num_speculative_tokens"].strip())
        except ValueError:
            errors.append(f"{prefix}: invalid num_speculative_tokens")
            continue
        if not draft_model and spec_tokens != 0:
            errors.append(f"{prefix}: target-only run must use num_speculative_tokens=0")

        enforce_eager = row["enforce_eager"].strip().lower()
        if enforce_eager not in {"true", "false"}:
            errors.append(f"{prefix}: enforce_eager must be true or false")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix_csv", type=Path)
    parser.add_argument("--gpu", help="Filter rows to this GPU type")
    args = parser.parse_args()

    rows = read_matrix_rows(args.matrix_csv)
    if args.gpu:
        rows = [row for row in rows if row["gpu"].strip() == args.gpu]

    errors = validate_rows(rows)
    print(f"Matrix: {args.matrix_csv}")
    print(f"Rows: {len(rows)}")
    if args.gpu:
        print(f"GPU filter: {args.gpu}")
    for row in rows:
        print(f"  {row['run_id']}")

    if errors:
        print("Validation errors:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
