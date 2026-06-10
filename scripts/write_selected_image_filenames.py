#!/usr/bin/env python
"""Write selected PhysioNet image paths for the MedSpec MIMIC subset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from medspec.data.source_data import (
    DEFAULT_JPG_ROOT,
    DEFAULT_REPORTS_ROOT,
    DEFAULT_SELECTED_IMAGE_LIST,
    select_image_filenames,
    write_selected_image_filenames,
)
from medspec.data.validation import write_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jpg-root", type=Path, default=DEFAULT_JPG_ROOT)
    parser.add_argument(
        "--reports-root",
        type=Path,
        default=DEFAULT_REPORTS_ROOT / "files",
        help="Extracted MIMIC-CXR reports files/ directory.",
    )
    parser.add_argument("--metadata-csv", type=Path)
    parser.add_argument("--split-csv", type=Path)
    parser.add_argument("--labels-csv", type=Path)
    parser.add_argument("--n-main", type=int, default=500)
    parser.add_argument("--n-dev", type=int, default=100)
    parser.add_argument("--n-audit", type=int, default=100)
    parser.add_argument("--main-split", default="test")
    parser.add_argument("--prefer-view", default="PA", choices=("AP", "PA"))
    parser.add_argument("--min-report-words", type=int, default=20)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--out", type=Path, default=DEFAULT_SELECTED_IMAGE_LIST)
    parser.add_argument("--manifest-out", type=Path)
    args = parser.parse_args()

    image_filenames, manifest = select_image_filenames(
        jpg_root=args.jpg_root,
        reports_files_root=args.reports_root,
        metadata_csv=args.metadata_csv,
        split_csv=args.split_csv,
        labels_csv=args.labels_csv,
        n_main=args.n_main,
        n_dev=args.n_dev,
        n_audit=args.n_audit,
        main_split=args.main_split,
        prefer_view=args.prefer_view,
        min_report_words=args.min_report_words,
        seed=args.seed,
    )
    write_selected_image_filenames(image_filenames, args.out)

    manifest_out = args.manifest_out or args.out.with_suffix(".manifest.json")
    write_manifest(manifest, manifest_out)
    print(
        json.dumps(
            {
                "selected_image_count": len(image_filenames),
                "out": str(args.out),
                "manifest_out": str(manifest_out),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
