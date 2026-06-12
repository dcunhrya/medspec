#!/usr/bin/env python
"""Validate a MedSpec inference run directory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from medspec.inference.schema import write_json
from medspec.inference.validation import validate_run_directory


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--write-report", action="store_true")
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Print only pass/fail summary, not the full JSON report",
    )
    args = parser.parse_args()

    report = validate_run_directory(args.run_dir)
    if args.write_report:
        write_json(args.run_dir / "validation_report.json", report)
    if args.quiet:
        summary = {
            "passed": report.get("passed"),
            "run_dir": report.get("run_dir"),
            "num_rows": report.get("num_rows"),
            "num_errors": report.get("num_errors"),
        }
        print(json.dumps(summary, sort_keys=True))
    else:
        print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
