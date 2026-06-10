#!/usr/bin/env python
"""Validate a generated MedSpec-Bench MIMIC subset JSONL file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from medspec.data.mimic import write_summary_plots
from medspec.data.schema import read_jsonl
from medspec.data.validation import (
    validate_subset,
    validation_report,
    write_validation_errors,
    write_manifest,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", type=Path, required=True)
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--allow-duplicate-studies", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--errors-out", type=Path)
    parser.add_argument("--plots-dir", type=Path)
    args = parser.parse_args()

    rows = read_jsonl(args.subset)
    errors = validate_subset(
        rows,
        allow_duplicate_studies=args.allow_duplicate_studies,
        require_existing_images=args.strict,
    )
    report = validation_report(rows, errors)
    write_manifest(report, args.out)

    errors_out = args.errors_out or args.out.with_name(
        args.out.stem.replace("_report", "_errors") + ".jsonl"
    )
    write_validation_errors(errors, errors_out)

    plots_dir = args.plots_dir or args.out.parent
    write_summary_plots(report, plots_dir)

    print(json.dumps({"valid": not errors, "error_count": len(errors)}, sort_keys=True))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
