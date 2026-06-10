#!/usr/bin/env python
"""Create the local source-data directories for MIMIC acquisition."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from medspec.data.source_data import DEFAULT_SOURCE_ROOT, ensure_source_layout


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    args = parser.parse_args()

    layout = ensure_source_layout(args.source_root)
    print(
        json.dumps(
            {
                "source_root": str(layout.source_root),
                "jpg_root": str(layout.jpg_root),
                "reports_root": str(layout.reports_root),
                "download_logs_dir": str(layout.download_logs_dir),
                "manifests_dir": str(layout.manifests_dir),
                "selected_image_filenames_dir": str(
                    layout.selected_image_filenames_dir
                ),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
