"""Source-data helpers for credentialed MIMIC-CXR acquisition."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Iterable

from medspec.data.mimic import (
    ImageRecord,
    load_image_records,
    load_label_map,
    load_report_for_study,
    load_split_map,
    open_csv_text,
    select_one_image_per_study,
)
from medspec.data.schema import normalize_split
from medspec.data.validation import write_manifest

DEFAULT_SOURCE_ROOT = Path("/pasteur/u/rdcunha/data")
DEFAULT_JPG_ROOT = DEFAULT_SOURCE_ROOT / "mimic-cxr-jpg" / "2.1.0"
DEFAULT_REPORTS_ROOT = DEFAULT_SOURCE_ROOT / "mimic-cxr" / "2.1.0"
DEFAULT_MEDSPEC_SOURCE_ROOT = DEFAULT_SOURCE_ROOT / "medspec"
DEFAULT_SELECTED_IMAGE_LIST = (
    DEFAULT_MEDSPEC_SOURCE_ROOT
    / "selected_image_filenames"
    / "medspec_selected_IMAGE_FILENAMES.txt"
)
DEFAULT_SOURCE_MANIFEST = (
    DEFAULT_MEDSPEC_SOURCE_ROOT / "manifests" / "source_manifest.json"
)

CSV_PATTERNS = {
    "metadata_csv": ("*metadata*.csv.gz", "*metadata*.csv"),
    "split_csv": ("*split*.csv.gz", "*split*.csv"),
    "chexpert_csv": ("*chexpert*.csv.gz", "*chexpert*.csv"),
    "negbio_csv": ("*negbio*.csv.gz", "*negbio*.csv"),
    "test_set_labeled_csv": ("*test-set-labeled*.csv", "*test_set_labeled*.csv"),
}


@dataclass(frozen=True, slots=True)
class SourceLayout:
    """Canonical local staging paths for MIMIC source data."""

    source_root: Path
    jpg_root: Path
    reports_root: Path
    medspec_root: Path
    download_logs_dir: Path
    manifests_dir: Path
    selected_image_filenames_dir: Path


def source_layout(source_root: Path = DEFAULT_SOURCE_ROOT) -> SourceLayout:
    medspec_root = source_root / "medspec"
    return SourceLayout(
        source_root=source_root,
        jpg_root=source_root / "mimic-cxr-jpg" / "2.1.0",
        reports_root=source_root / "mimic-cxr" / "2.1.0",
        medspec_root=medspec_root,
        download_logs_dir=medspec_root / "download_logs",
        manifests_dir=medspec_root / "manifests",
        selected_image_filenames_dir=medspec_root / "selected_image_filenames",
    )


def ensure_source_layout(source_root: Path = DEFAULT_SOURCE_ROOT) -> SourceLayout:
    """Create the non-repo staging directories required by the download plan."""
    layout = source_layout(source_root)
    for path in (
        layout.jpg_root,
        layout.reports_root,
        layout.download_logs_dir,
        layout.manifests_dir,
        layout.selected_image_filenames_dir,
    ):
        path.mkdir(parents=True, exist_ok=True)
    return layout


def discover_source_files(jpg_root: Path) -> dict[str, list[Path]]:
    """Find versioned MIMIC-CXR-JPG top-level files using wildcard patterns."""
    discovered: dict[str, list[Path]] = {
        "image_filenames": _existing(jpg_root / "IMAGE_FILENAMES"),
        "sha256sums": _existing(jpg_root / "SHA256SUMS.txt"),
    }
    for name, patterns in CSV_PATTERNS.items():
        matches: list[Path] = []
        for pattern in patterns:
            matches.extend(jpg_root.glob(pattern))
        discovered[name] = sorted(set(matches))
    return discovered


def require_one(discovered: dict[str, list[Path]], key: str) -> Path:
    paths = discovered.get(key, [])
    if not paths:
        raise FileNotFoundError(f"Missing required source file for {key}")
    return paths[0]


def metadata_sanity_check(
    *,
    jpg_root: Path = DEFAULT_JPG_ROOT,
    reports_files_root: Path = DEFAULT_REPORTS_ROOT / "files",
    sample_size: int = 20,
) -> dict[str, object]:
    """Validate readable metadata, split, labels, and representative reports."""
    discovered = discover_source_files(jpg_root)
    metadata_csv = require_one(discovered, "metadata_csv")
    split_csv = require_one(discovered, "split_csv")
    chexpert_csv = require_one(discovered, "chexpert_csv")

    metadata_summary = _csv_summary(metadata_csv)
    split_summary = _csv_summary(split_csv)
    chexpert_summary = _csv_summary(chexpert_csv)

    split_map = load_split_map(split_csv)
    label_map = load_label_map(chexpert_csv)
    records = load_image_records(
        metadata_csv=metadata_csv,
        image_root=jpg_root / "files",
        split_map=split_map,
        frontal_only=False,
    )
    resolved_reports = 0
    usable_reports = 0
    sampled: list[dict[str, str | bool]] = []
    for record in records[:sample_size]:
        candidates = [
            path for path in _report_path_candidates(reports_files_root, record)
        ]
        exists = any(path.is_file() for path in candidates)
        sections = load_report_for_study(
            reports_root=reports_files_root,
            subject_id=record.subject_id,
            study_id=record.study_id,
            min_report_words=20,
        )
        if exists:
            resolved_reports += 1
        if sections is not None:
            usable_reports += 1
        sampled.append(
            {
                "study_id": record.study_id,
                "subject_id": record.subject_id,
                "dicom_id": record.dicom_id,
                "report_exists": exists,
                "report_usable": sections is not None,
            }
        )

    return {
        "valid": resolved_reports > 0,
        "checked_at": datetime.now(UTC).isoformat(),
        "metadata_csv": str(metadata_csv),
        "split_csv": str(split_csv),
        "chexpert_csv": str(chexpert_csv),
        "metadata": metadata_summary,
        "split": split_summary,
        "chexpert": chexpert_summary,
        "image_record_count": len(records),
        "split_key_count": len(split_map),
        "label_study_count": len(label_map),
        "sample_size": len(sampled),
        "sample_reports_resolved": resolved_reports,
        "sample_reports_usable": usable_reports,
        "sampled_records": sampled,
    }


def select_image_filenames(
    *,
    jpg_root: Path = DEFAULT_JPG_ROOT,
    reports_files_root: Path = DEFAULT_REPORTS_ROOT / "files",
    metadata_csv: Path | None = None,
    split_csv: Path | None = None,
    labels_csv: Path | None = None,
    n_main: int = 500,
    n_dev: int = 100,
    n_audit: int = 100,
    main_split: str = "test",
    prefer_view: str = "PA",
    min_report_words: int = 20,
    seed: int = 123,
) -> tuple[list[str], dict[str, object]]:
    """Select benchmark image paths before the large JPG download."""
    import random

    discovered = discover_source_files(jpg_root)
    metadata_csv = metadata_csv or require_one(discovered, "metadata_csv")
    split_csv = split_csv or require_one(discovered, "split_csv")
    labels_csv = labels_csv or require_one(discovered, "chexpert_csv")

    split_map = load_split_map(split_csv)
    label_map = load_label_map(labels_csv)
    records = load_image_records(
        metadata_csv=metadata_csv,
        image_root=jpg_root / "files",
        split_map=split_map,
        frontal_only=True,
        prefer_view=prefer_view,
    )
    selected_by_study = select_one_image_per_study(records, prefer_view=prefer_view)
    eligible: list[ImageRecord] = []
    exclusions: list[dict[str, str]] = []
    for record in selected_by_study:
        sections = load_report_for_study(
            reports_root=reports_files_root,
            subject_id=record.subject_id,
            study_id=record.study_id,
            min_report_words=min_report_words,
        )
        if sections is None:
            exclusions.append(
                {
                    "study_id": record.study_id,
                    "subject_id": record.subject_id,
                    "dicom_id": record.dicom_id,
                    "reason": "missing_or_unusable_report",
                }
            )
            continue
        eligible.append(record)

    rng = random.Random(seed)
    shuffled = eligible[:]
    rng.shuffle(shuffled)
    normalized_main_split = normalize_split(main_split)
    main_pool = [
        record for record in shuffled if record.split == normalized_main_split
    ]
    fallback_pool = [
        record for record in shuffled if record.split != normalized_main_split
    ]
    main_records = (main_pool + fallback_pool)[:n_main]
    main_studies = {record.study_id for record in main_records}
    remaining = [record for record in shuffled if record.study_id not in main_studies]
    dev_records = remaining[:n_dev]
    audit_records = remaining[n_dev : n_dev + n_audit]
    final_records = main_records + dev_records + audit_records

    image_filenames = sorted(_physionet_image_path(record) for record in final_records)
    manifest = {
        "created_at": datetime.now(UTC).isoformat(),
        "random_seed": seed,
        "input_paths": {
            "jpg_root": str(jpg_root),
            "reports_files_root": str(reports_files_root),
            "metadata_csv": str(metadata_csv),
            "split_csv": str(split_csv),
            "labels_csv": str(labels_csv),
        },
        "requested_counts": {
            "main": n_main,
            "dev": n_dev,
            "audit": n_audit,
        },
        "selected_counts": {
            "main": len(main_records),
            "dev": len(dev_records),
            "audit": len(audit_records),
            "total_images": len(image_filenames),
        },
        "eligible_study_count": len(eligible),
        "excluded_study_count": len(exclusions),
        "counts_by_split": _count_by(final_records, "split"),
        "counts_by_view_position": _count_by(final_records, "view_position"),
        "label_study_count": len(label_map),
        "report_min_words": min_report_words,
    }
    return image_filenames, manifest


def write_selected_image_filenames(
    image_filenames: Iterable[str], path: Path = DEFAULT_SELECTED_IMAGE_LIST
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    unique_paths = sorted({name.strip() for name in image_filenames if name.strip()})
    path.write_text("\n".join(unique_paths) + "\n", encoding="utf-8")


def build_source_manifest(
    *,
    jpg_root: Path = DEFAULT_JPG_ROOT,
    reports_root: Path = DEFAULT_REPORTS_ROOT,
    selected_image_list: Path | None = None,
    image_download_mode: str = "unknown",
    checksum_status: str = "not_run",
) -> dict[str, object]:
    """Build a credential-free source manifest without report text or PHI rows."""
    discovered = discover_source_files(jpg_root)
    reports_zip = reports_root / "mimic-cxr-reports.zip"
    reports_files_root = reports_root / "files"
    selected_entries = _read_lines(selected_image_list) if selected_image_list else []

    return {
        "created_at": datetime.now(UTC).isoformat(),
        "datasets": {
            "mimic_cxr_jpg": {
                "version": "2.1.0",
                "root": str(jpg_root),
                "files": {
                    key: [str(path) for path in paths]
                    for key, paths in sorted(discovered.items())
                },
                "counts": {
                    "jpg_files": _count_files(jpg_root / "files", "*.jpg"),
                    "selected_image_entries": len(selected_entries),
                },
                "bytes": _path_size(jpg_root),
            },
            "mimic_cxr": {
                "version": "2.1.0",
                "root": str(reports_root),
                "files": {
                    "reports_zip": [str(reports_zip)] if reports_zip.exists() else [],
                    "reports_files": (
                        [str(reports_files_root)] if reports_files_root.exists() else []
                    ),
                },
                "counts": {
                    "report_text_files": _count_files(reports_files_root, "s*.txt"),
                },
                "bytes": _path_size(reports_root),
            },
        },
        "image_download": {
            "mode": image_download_mode,
            "selected_image_list": (
                str(selected_image_list) if selected_image_list else None
            ),
        },
        "checksum_status": checksum_status,
        "notes": [
            "Manifest intentionally excludes credentials, report text, and row-level PHI.",
            "File names are included only as local dataset artifact paths.",
        ],
    }


def write_source_manifest(manifest: dict[str, object], path: Path) -> None:
    write_manifest(manifest, path)


def _existing(path: Path) -> list[Path]:
    return [path] if path.exists() else []


def _csv_summary(path: Path, max_rows: int = 5) -> dict[str, object]:
    with open_csv_text(path) as file:
        reader = csv.DictReader(file)
        rows = 0
        for rows, _ in enumerate(reader, start=1):
            if rows >= max_rows:
                break
        return {
            "path": str(path),
            "columns": reader.fieldnames or [],
            "sampled_rows": rows,
        }


def _report_path_candidates(reports_root: Path, record: ImageRecord) -> list[Path]:
    return [
        reports_root
        / record.subject_id[:3]
        / record.subject_id
        / f"{record.study_id}.txt",
        reports_root / record.subject_id / f"{record.study_id}.txt",
        reports_root / f"{record.study_id}.txt",
    ]


def _count_by(records: Iterable[ImageRecord], attribute: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        value = str(getattr(record, attribute))
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def _read_lines(path: Path | None) -> list[str]:
    if path is None or not path.exists():
        return []
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _physionet_image_path(record: ImageRecord) -> str:
    rel_path = record.image_rel_path.lstrip("/")
    if rel_path.startswith("files/"):
        return rel_path
    return f"files/{rel_path}"


def _count_files(root: Path, pattern: str) -> int:
    if not root.exists():
        return 0
    return sum(1 for path in root.rglob(pattern) if path.is_file())


def _path_size(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for child in path.rglob("*"):
        if child.is_file():
            total += child.stat().st_size
    return total
