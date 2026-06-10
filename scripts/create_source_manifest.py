#!/usr/bin/env python
"""Create a credential-free manifest for staged MIMIC source data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from medspec.data.source_data import (
    DEFAULT_JPG_ROOT,
    DEFAULT_REPORTS_ROOT,
    DEFAULT_SOURCE_MANIFEST,
    build_source_manifest,
    write_source_manifest,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jpg-root", type=Path, default=DEFAULT_JPG_ROOT)
    parser.add_argument("--reports-root", type=Path, default=DEFAULT_REPORTS_ROOT)
    parser.add_argument("--selected-image-list", type=Path)
    parser.add_argument(
        "--image-download-mode",
        choices=("unknown", "metadata_only", "selected", "full"),
        default="unknown",
    )
    parser.add_argument(
        "--checksum-status",
        default="not_run",
        help="Human-readable checksum status, e.g. not_run, passed, sampled_passed.",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_SOURCE_MANIFEST)
    args = parser.parse_args()

    manifest = build_source_manifest(
        jpg_root=args.jpg_root,
        reports_root=args.reports_root,
        selected_image_list=args.selected_image_list,
        image_download_mode=args.image_download_mode,
        checksum_status=args.checksum_status,
    )
    write_source_manifest(manifest, args.out)
    print(json.dumps({"out": str(args.out)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
