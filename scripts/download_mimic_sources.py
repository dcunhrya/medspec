#!/usr/bin/env python
"""Build or run official PhysioNet wget commands for MIMIC source data."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
from pathlib import Path

from medspec.data.source_data import (
    DEFAULT_JPG_ROOT,
    DEFAULT_MEDSPEC_SOURCE_ROOT,
    DEFAULT_REPORTS_ROOT,
    DEFAULT_SELECTED_IMAGE_LIST,
    ensure_source_layout,
)

MIMIC_CXR_JPG_BASE_URL = "https://physionet.org/files/mimic-cxr-jpg/2.1.0/"
MIMIC_CXR_REPORTS_URL = (
    "https://physionet.org/files/mimic-cxr/2.1.0/mimic-cxr-reports.zip"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("metadata", "reports", "selected-images", "full-images"),
        help="Download stage to prepare.",
    )
    parser.add_argument("--jpg-root", type=Path, default=DEFAULT_JPG_ROOT)
    parser.add_argument("--reports-root", type=Path, default=DEFAULT_REPORTS_ROOT)
    parser.add_argument("--selected-image-list", type=Path, default=DEFAULT_SELECTED_IMAGE_LIST)
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=DEFAULT_MEDSPEC_SOURCE_ROOT / "download_logs",
    )
    parser.add_argument("--username", default=os.environ.get("PHYSIONET_USERNAME"))
    parser.add_argument(
        "--use-netrc",
        action="store_true",
        help="Use ~/.netrc credentials instead of --username/PHYSIONET_USERNAME.",
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Run the wget command. Without this flag, only print the command.",
    )
    args = parser.parse_args()

    ensure_source_layout(DEFAULT_MEDSPEC_SOURCE_ROOT.parent)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    command = build_wget_command(args)

    print(shlex.join(command))
    if not args.run:
        return 0

    result = subprocess.run(command, check=False)
    return result.returncode


def build_wget_command(args: argparse.Namespace) -> list[str]:
    credentials = _credential_args(args.username, use_netrc=args.use_netrc)
    common = [
        "wget",
        "--continue",
        "--timestamping",
        "--tries=20",
        "--timeout=30",
        "--waitretry=10",
        "--read-timeout=60",
        "--no-verbose",
        *credentials,
    ]

    if args.stage == "metadata":
        return [
            *common,
            "--recursive",
            "--no-parent",
            "--no-host-directories",
            "--cut-dirs=4",
            "--level=1",
            "--accept=IMAGE_FILENAMES,SHA256SUMS.txt,*.csv,*.csv.gz",
            "--reject=index.html*,robots.txt",
            "--directory-prefix",
            str(args.jpg_root),
            "--append-output",
            str(args.log_dir / "mimic_cxr_jpg_metadata_wget.log"),
            MIMIC_CXR_JPG_BASE_URL,
        ]

    if args.stage == "reports":
        return [
            *common,
            "--directory-prefix",
            str(args.reports_root),
            "--output-document",
            str(args.reports_root / "mimic-cxr-reports.zip"),
            "--append-output",
            str(args.log_dir / "mimic_cxr_reports_wget.log"),
            MIMIC_CXR_REPORTS_URL,
        ]

    if args.stage == "selected-images":
        if not args.selected_image_list.exists():
            raise FileNotFoundError(f"Missing selected image list: {args.selected_image_list}")
        return _image_command(
            common=common,
            jpg_root=args.jpg_root,
            image_list=args.selected_image_list,
            log_path=args.log_dir / "mimic_cxr_jpg_selected_wget.log",
        )

    if args.stage == "full-images":
        image_filenames = args.jpg_root / "IMAGE_FILENAMES"
        if not image_filenames.exists():
            raise FileNotFoundError(f"Missing IMAGE_FILENAMES: {image_filenames}")
        return _image_command(
            common=common,
            jpg_root=args.jpg_root,
            image_list=image_filenames,
            log_path=args.log_dir / "mimic_cxr_jpg_full_wget.log",
        )

    raise ValueError(f"Unsupported stage: {args.stage}")


def _image_command(
    *,
    common: list[str],
    jpg_root: Path,
    image_list: Path,
    log_path: Path,
) -> list[str]:
    return [
        *common,
        "--recursive",
        "--no-parent",
        "--no-host-directories",
        "--cut-dirs=3",
        "--input-file",
        str(image_list),
        "--base",
        MIMIC_CXR_JPG_BASE_URL,
        "--directory-prefix",
        str(jpg_root),
        "--append-output",
        str(log_path),
    ]


def _credential_args(username: str | None, *, use_netrc: bool) -> list[str]:
    if use_netrc:
        return []
    if not username:
        raise ValueError(
            "Provide --username, set PHYSIONET_USERNAME, or pass --use-netrc."
        )
    return ["--user", username, "--ask-password"]


if __name__ == "__main__":
    raise SystemExit(main())
