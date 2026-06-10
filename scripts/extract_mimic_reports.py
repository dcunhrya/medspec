#!/usr/bin/env python
"""Extract the MIMIC-CXR report archive into the staged source directory."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

from medspec.data.source_data import DEFAULT_REPORTS_ROOT


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        default=DEFAULT_REPORTS_ROOT / "mimic-cxr-reports.zip",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_REPORTS_ROOT)
    args = parser.parse_args()

    if not args.archive.is_file():
        raise FileNotFoundError(f"Missing report archive: {args.archive}")

    with zipfile.ZipFile(args.archive) as archive:
        for member in archive.infolist():
            target = (args.out_dir / member.filename).resolve()
            if not target.is_relative_to(args.out_dir.resolve()):
                raise ValueError(f"Unsafe zip member path: {member.filename}")
            if target.exists():
                continue
            archive.extract(member, args.out_dir)

    print(f"Extracted reports from {args.archive} into {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
