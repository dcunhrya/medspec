#!/usr/bin/env python
"""Build a MedSpec-Bench subset from MIMIC-CXR-JPG metadata."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from medspec.data.mimic import (
    build_mimic_subset,
    write_standard_outputs,
    write_summary_plots,
)
from medspec.data.schema import write_jsonl
from medspec.data.validation import DatasetValidationError


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--metadata-csv", type=Path, required=True)
    parser.add_argument("--reports-root", type=Path)
    parser.add_argument("--reports-csv", type=Path)
    parser.add_argument("--split-csv", type=Path)
    parser.add_argument("--labels-csv", type=Path)
    parser.add_argument("--n-main", type=int, default=500)
    parser.add_argument("--n-dev", type=int, default=100)
    parser.add_argument("--n-audit", type=int, default=0)
    parser.add_argument("--main-split", default="test")
    parser.add_argument("--prefer-view", default="PA", choices=("AP", "PA"))
    parser.add_argument("--min-report-words", type=int, default=20)
    parser.add_argument(
        "--wrong-image-strategy",
        default="same_split_same_view_different_patient",
    )
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--frontal-only", action="store_true", default=True)
    parser.add_argument("--allow-non-frontal", action="store_true")
    parser.add_argument("--skip-validation", action="store_true")
    parser.add_argument("--manifest-out", type=Path)
    parser.add_argument("--plots-dir", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    manifest_out = args.manifest_out
    if manifest_out is None and args.out is not None:
        manifest_out = args.out.with_suffix(".manifest.json")

    try:
        result = build_mimic_subset(
            image_root=args.image_root,
            metadata_csv=args.metadata_csv,
            reports_root=args.reports_root,
            reports_csv=args.reports_csv,
            split_csv=args.split_csv,
            labels_csv=args.labels_csv,
            n_dev=args.n_dev,
            n_main=args.n_main,
            n_audit=args.n_audit,
            seed=args.seed,
            frontal_only=args.frontal_only and not args.allow_non_frontal,
            main_split=args.main_split,
            prefer_view=args.prefer_view,
            min_report_words=args.min_report_words,
            wrong_image_strategy=args.wrong_image_strategy,
            validate=not args.skip_validation,
            manifest_path=manifest_out,
        )
    except DatasetValidationError as exc:
        print("Subset validation failed:", file=sys.stderr)
        for error in exc.errors:
            print(f"- {error}", file=sys.stderr)
        return 1

    if args.out is not None:
        write_jsonl(result.rows, args.out)
        if args.plots_dir is not None:
            write_summary_plots(result.manifest, args.plots_dir)
        print(f"Wrote {len(result.rows)} rows to {args.out}")
        if manifest_out is not None:
            print(f"Wrote manifest to {manifest_out}")
    else:
        paths = write_standard_outputs(
            result,
            out_dir=args.out_dir,
            write_plots=args.plots_dir is None,
        )
        if args.plots_dir is not None:
            write_summary_plots(result.manifest, args.plots_dir)
        for name, path in paths.items():
            print(f"Wrote {name} to {path}")

    if args.plots_dir is not None:
        print(f"Wrote summary plots to {args.plots_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
