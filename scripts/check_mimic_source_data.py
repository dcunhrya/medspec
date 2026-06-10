#!/usr/bin/env python
"""Run metadata-first MIMIC-CXR source-data sanity checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from medspec.data.source_data import (
    DEFAULT_JPG_ROOT,
    DEFAULT_REPORTS_ROOT,
    metadata_sanity_check,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jpg-root", type=Path, default=DEFAULT_JPG_ROOT)
    parser.add_argument(
        "--reports-root",
        type=Path,
        default=DEFAULT_REPORTS_ROOT / "files",
        help="Extracted MIMIC-CXR reports files/ directory.",
    )
    parser.add_argument("--sample-size", type=int, default=20)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    report = metadata_sanity_check(
        jpg_root=args.jpg_root,
        reports_files_root=args.reports_root,
        sample_size=args.sample_size,
    )
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
