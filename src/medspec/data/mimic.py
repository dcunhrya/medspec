"""MIMIC-CXR-JPG subset construction."""

from __future__ import annotations

import csv
import gzip
import json
import random
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, TextIO

from medspec.data.reports import ReportSections, extract_report_sections
from medspec.data.schema import (
    COMMON_LABELS,
    FRONTAL_VIEW_POSITIONS,
    SubsetRow,
    normalize_split,
    normalize_study_id,
    normalize_subject_id,
)
from medspec.data.validation import assert_valid_subset, build_manifest, write_manifest


@dataclass(frozen=True, slots=True)
class ImageRecord:
    dicom_id: str
    study_id: str
    subject_id: str
    image_rel_path: str
    image_path: Path
    view_position: str
    split: str


@dataclass(frozen=True, slots=True)
class BuildResult:
    rows: list[SubsetRow]
    manifest: dict[str, object]
    excluded: list[dict[str, str]]


def build_mimic_subset(
    *,
    image_root: Path,
    metadata_csv: Path,
    reports_root: Path | None = None,
    reports_csv: Path | None = None,
    split_csv: Path | None = None,
    labels_csv: Path | None = None,
    n_dev: int = 100,
    n_main: int = 500,
    n_audit: int = 0,
    seed: int = 13,
    frontal_only: bool = True,
    main_split: str = "test",
    prefer_view: str = "PA",
    min_report_words: int = 20,
    wrong_image_strategy: str = "same_split_same_view_different_patient",
    validate: bool = True,
    manifest_path: Path | None = None,
) -> BuildResult:
    if reports_root is None and reports_csv is None:
        raise ValueError("Provide either reports_root or reports_csv.")

    split_map = load_split_map(split_csv) if split_csv else {}
    label_map = load_label_map(labels_csv) if labels_csv else {}
    report_table = (
        load_report_table(reports_csv, min_report_words=min_report_words)
        if reports_csv
        else {}
    )
    records = load_image_records(
        metadata_csv=metadata_csv,
        image_root=image_root,
        split_map=split_map,
        frontal_only=frontal_only,
        prefer_view=prefer_view,
    )
    selected_images = select_one_image_per_study(records, prefer_view=prefer_view)

    rows: list[SubsetRow] = []
    excluded: list[dict[str, str]] = []
    for image in selected_images:
        sections = report_table.get(image.study_id)
        if sections is None and reports_root is not None:
            sections = load_report_for_study(
                reports_root=reports_root,
                subject_id=image.subject_id,
                study_id=image.study_id,
                min_report_words=min_report_words,
            )
        if sections is None:
            excluded.append(
                {
                    "study_id": image.study_id,
                    "subject_id": image.subject_id,
                    "dicom_id": image.dicom_id,
                    "reason": "missing_or_unusable_report",
                }
            )
            continue

        rows.append(
            SubsetRow(
                study_id=image.study_id,
                subject_id=image.subject_id,
                dicom_id=image.dicom_id,
                split=image.split,
                image_rel_path=image.image_rel_path,
                image_path=str(image.image_path),
                view_position=image.view_position,
                clinical_indication=sections.clinical_indication,
                reference_findings=sections.findings,
                reference_impression=sections.impression,
                reference_report=sections.report,
                raw_report=sections.raw_report,
                labels=label_map.get(image.study_id, {}),
                wrong_image_rel_path=None,
                wrong_image_path=None,
                wrong_image_study_id=None,
                wrong_image_subject_id=None,
                wrong_image_dicom_id=None,
                wrong_image_view_position=None,
                wrong_image_strategy=None,
                blank_image_path=None,
                subset_role="dev",
                build_seed=seed,
                row_version="v1",
            )
        )

    rng = random.Random(seed)
    rows = _assign_subset_roles(
        rows,
        n_dev=n_dev,
        n_main=n_main,
        n_audit=n_audit,
        main_split=normalize_split(main_split),
        rng=rng,
    )
    assign_wrong_images(rows, rng=rng, strategy=wrong_image_strategy)
    manifest = build_manifest(
        rows,
        seed=seed,
        input_paths={
            "image_root": str(image_root),
            "metadata_csv": str(metadata_csv),
            "reports_root": str(reports_root) if reports_root else None,
            "reports_csv": str(reports_csv) if reports_csv else None,
            "split_csv": str(split_csv) if split_csv else None,
            "labels_csv": str(labels_csv) if labels_csv else None,
        },
        excluded_count=len(excluded),
    )

    if validate:
        assert_valid_subset(rows)
    if manifest_path is not None:
        write_manifest(manifest, manifest_path)

    return BuildResult(rows=rows, manifest=manifest, excluded=excluded)


def load_image_records(
    *,
    metadata_csv: Path,
    image_root: Path,
    split_map: dict[str, str] | None = None,
    frontal_only: bool = True,
    prefer_view: str = "PA",
) -> list[ImageRecord]:
    split_map = split_map or {}
    records: list[ImageRecord] = []
    with open_csv_text(metadata_csv) as file:
        reader = csv.DictReader(file)
        for raw_row in reader:
            row = _casefold_row(raw_row)
            view_position = _get(row, "viewposition", "view_position").upper()
            if frontal_only and view_position not in FRONTAL_VIEW_POSITIONS:
                continue

            subject_id = normalize_subject_id(_get_required(row, "subject_id"))
            study_id = normalize_study_id(_get_required(row, "study_id"))
            dicom_id = _get_required(row, "dicom_id")
            relative_path = _get(row, "path")
            image_path = resolve_image_path(
                image_root=image_root,
                subject_id=subject_id,
                study_id=study_id,
                dicom_id=dicom_id,
                relative_path=relative_path,
            )
            image_rel_path = relative_image_path(
                image_root=image_root,
                image_path=image_path,
                relative_path=relative_path,
            )
            split = normalize_split(
                split_map.get(dicom_id)
                or split_map.get(study_id)
                or _get(row, "split")
                or "unknown"
            )
            records.append(
                ImageRecord(
                    dicom_id=dicom_id,
                    study_id=study_id,
                    subject_id=subject_id,
                    image_rel_path=image_rel_path,
                    image_path=image_path,
                    view_position=view_position,
                    split=split,
                )
            )
    return records


def select_one_image_per_study(
    records: Iterable[ImageRecord], *, prefer_view: str = "PA"
) -> list[ImageRecord]:
    best_by_study: dict[str, ImageRecord] = {}
    for record in records:
        current = best_by_study.get(record.study_id)
        if current is None or _image_sort_key(record, prefer_view) < _image_sort_key(
            current, prefer_view
        ):
            best_by_study[record.study_id] = record
    return sorted(best_by_study.values(), key=lambda record: record.study_id)


def assign_wrong_images(
    rows: list[SubsetRow],
    *,
    rng: random.Random,
    strategy: str = "same_split_same_view_different_patient",
) -> None:
    for row in rows:
        candidates = [other for other in rows if other.study_id != row.study_id]
        rng.shuffle(candidates)
        candidates.sort(key=lambda other: _wrong_image_sort_key(row, other))
        candidate = candidates[0] if candidates else None
        if candidate is None:
            raise ValueError("At least two studies are required for wrong-image mapping.")
        row.wrong_image_rel_path = candidate.image_rel_path
        row.wrong_image_path = candidate.image_path
        row.wrong_image_study_id = candidate.study_id
        row.wrong_image_subject_id = candidate.subject_id
        row.wrong_image_dicom_id = candidate.dicom_id
        row.wrong_image_view_position = candidate.view_position
        row.wrong_image_strategy = strategy


def load_report_for_study(
    *,
    reports_root: Path,
    subject_id: str,
    study_id: str,
    min_report_words: int = 20,
) -> ReportSections | None:
    for path in report_path_candidates(reports_root, subject_id, study_id):
        if not path.is_file():
            continue
        return extract_report_sections(
            path.read_text(encoding="utf-8", errors="ignore"),
            min_words=min_report_words,
        )
    return None


def report_path_candidates(
    reports_root: Path, subject_id: str, study_id: str
) -> list[Path]:
    subject_dir = subject_id
    subject_group = subject_id[:3]
    filename = f"{study_id}.txt"
    return [
        reports_root / subject_group / subject_dir / filename,
        reports_root / subject_dir / filename,
        reports_root / filename,
    ]


def load_report_table(
    reports_csv: Path | None, *, min_report_words: int = 20
) -> dict[str, ReportSections]:
    if reports_csv is None:
        return {}

    reports: dict[str, ReportSections] = {}
    with open_csv_text(reports_csv) as file:
        reader = csv.DictReader(file)
        for raw_row in reader:
            row = _casefold_row(raw_row)
            study_id = normalize_study_id(_get_required(row, "study_id"))
            findings = _get(row, "findings", "reference_findings")
            impression = _get(row, "impression", "reference_impression")
            indication = _get(row, "clinical_indication", "indication", "history")
            report = _get(row, "report", "text", "reference_report")
            if findings or impression:
                report_text = "\n\n".join(
                    part
                    for part in (
                        f"Indication: {indication}" if indication else "",
                        f"Findings: {findings}" if findings else "",
                        f"Impression: {impression}" if impression else "",
                    )
                    if part
                )
                sections = extract_report_sections(report_text, min_words=min_report_words)
            else:
                sections = extract_report_sections(report, min_words=min_report_words)
            if sections is not None:
                reports[study_id] = sections
    return reports


def load_label_map(labels_csv: Path | None) -> dict[str, dict[str, int | None]]:
    if labels_csv is None:
        return {}

    labels_by_study: dict[str, dict[str, int | None]] = {}
    with open_csv_text(labels_csv) as file:
        reader = csv.DictReader(file)
        for raw_row in reader:
            row = _casefold_row(raw_row)
            study_id = normalize_study_id(_get_required(row, "study_id"))
            labels: dict[str, int | None] = {}
            for label in COMMON_LABELS:
                raw_value = _get(row, label.casefold())
                if raw_value == "":
                    labels[label] = None
                else:
                    labels[label] = int(float(raw_value))
            labels_by_study[study_id] = labels
    return labels_by_study


def load_split_map(split_csv: Path | None) -> dict[str, str]:
    if split_csv is None:
        return {}

    split_by_key: dict[str, str] = {}
    with open_csv_text(split_csv) as file:
        reader = csv.DictReader(file)
        for raw_row in reader:
            row = _casefold_row(raw_row)
            split = normalize_split(_get_required(row, "split"))
            dicom_id = _get(row, "dicom_id")
            study_id = _get(row, "study_id")
            if dicom_id:
                split_by_key[dicom_id] = split
            if study_id:
                split_by_key[normalize_study_id(study_id)] = split
    return split_by_key


def resolve_image_path(
    *,
    image_root: Path,
    subject_id: str,
    study_id: str,
    dicom_id: str,
    relative_path: str = "",
) -> Path:
    if relative_path:
        return image_root / relative_path

    subject_group = subject_id[:3]
    return image_root / subject_group / subject_id / study_id / f"{dicom_id}.jpg"


def relative_image_path(
    *, image_root: Path, image_path: Path, relative_path: str = ""
) -> str:
    if relative_path:
        return relative_path
    try:
        return image_path.resolve().relative_to(image_root.resolve()).as_posix()
    except ValueError:
        return image_path.as_posix()


@contextmanager
def open_csv_text(path: Path) -> Iterator[TextIO]:
    """Open plain or gzip-compressed CSV files as text."""
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", newline="") as file:
            yield file
    else:
        with path.open("r", encoding="utf-8", newline="") as file:
            yield file


def write_standard_outputs(
    result: BuildResult,
    *,
    out_dir: Path,
    prefix: str = "medspec_mimic",
    write_plots: bool = True,
) -> dict[str, Path]:
    from medspec.data.schema import write_jsonl

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "main": out_dir / f"{prefix}_main_500.jsonl",
        "dev": out_dir / f"{prefix}_dev.jsonl",
        "audit": out_dir / f"{prefix}_audit.jsonl",
        "manifest": out_dir / f"{prefix}_manifest.json",
        "selected_studies": out_dir / f"{prefix}_selected_studies.txt",
        "excluded_studies": out_dir / f"{prefix}_excluded_studies.jsonl",
    }
    write_jsonl([row for row in result.rows if row.subset_role == "main"], paths["main"])
    write_jsonl([row for row in result.rows if row.subset_role == "dev"], paths["dev"])
    write_jsonl([row for row in result.rows if row.subset_role == "audit"], paths["audit"])
    write_manifest(result.manifest, paths["manifest"])
    paths["selected_studies"].write_text(
        "\n".join(row.study_id for row in result.rows if row.subset_role == "main")
        + "\n",
        encoding="utf-8",
    )
    with paths["excluded_studies"].open("w", encoding="utf-8") as file:
        for excluded in result.excluded:
            file.write(json.dumps(excluded, sort_keys=True) + "\n")
    if write_plots:
        write_summary_plots(result.manifest, out_dir / "validation")
    return paths


def write_summary_plots(manifest: dict[str, object], plots_dir: Path) -> None:
    """Write simple count plots for methods/limitations summaries."""
    import matplotlib.pyplot as plt

    plots_dir.mkdir(parents=True, exist_ok=True)
    for key, filename, title in (
        ("counts_by_split", "main_500_split_distribution.png", "Counts By Split"),
        ("counts_by_view_position", "main_500_view_distribution.png", "Counts By View"),
        ("counts_by_subset_role", "main_500_subset_role_distribution.png", "Counts By Role"),
    ):
        counts = manifest.get(key, {})
        if not isinstance(counts, dict) or not counts:
            continue
        labels = list(counts)
        values = [int(counts[label]) for label in labels]
        figure, axis = plt.subplots(figsize=(6, 4))
        axis.bar(labels, values)
        axis.set_title(title)
        axis.set_ylabel("Rows")
        figure.tight_layout()
        figure.savefig(plots_dir / filename)
        plt.close(figure)

    label_counts = manifest.get("counts_by_label", {})
    if isinstance(label_counts, dict) and label_counts:
        positive_counts = {
            label: int(counts.get("1", 0))
            for label, counts in label_counts.items()
            if isinstance(counts, dict)
        }
        _write_bar_plot(
            positive_counts,
            plots_dir / "main_500_label_distribution.png",
            "Positive Label Counts",
            rotate=True,
        )

    report_summary = manifest.get("report_length_summary", {})
    if isinstance(report_summary, dict) and report_summary.get("counts"):
        counts = {
            bucket: int(value)
            for bucket, value in report_summary["counts"].items()
        }
        _write_bar_plot(
            counts,
            plots_dir / "main_500_report_length_distribution.png",
            "Report Length Buckets",
        )


def _assign_subset_roles(
    rows: list[SubsetRow],
    *,
    n_dev: int,
    n_main: int,
    n_audit: int,
    main_split: str,
    rng: random.Random,
) -> list[SubsetRow]:
    if min(n_dev, n_main, n_audit) < 0:
        raise ValueError("Subset sizes must be non-negative.")

    shuffled = rows[:]
    rng.shuffle(shuffled)
    main_pool = [row for row in shuffled if row.split == main_split]
    fallback_pool = [row for row in shuffled if row.split != main_split]
    main_rows = (main_pool + fallback_pool)[:n_main]
    main_studies = {row.study_id for row in main_rows}
    remaining = [row for row in shuffled if row.study_id not in main_studies]
    dev_rows = remaining[:n_dev]
    audit_rows = remaining[n_dev : n_dev + n_audit]

    for row in main_rows:
        row.subset_role = "main"
    for row in dev_rows:
        row.subset_role = "dev"
    for row in audit_rows:
        row.subset_role = "audit"
    return main_rows + dev_rows + audit_rows


def _image_sort_key(record: ImageRecord, prefer_view: str = "PA") -> tuple[int, str]:
    alternate = "AP" if prefer_view.upper() == "PA" else "PA"
    view_rank = {prefer_view.upper(): 0, alternate: 1}.get(record.view_position, 2)
    return (view_rank, record.dicom_id)


def _wrong_image_sort_key(row: SubsetRow, other: SubsetRow) -> tuple[int, int, int]:
    return (
        0 if other.split == row.split else 1,
        0 if other.view_position == row.view_position else 1,
        0 if other.subject_id != row.subject_id else 1,
    )


def _write_bar_plot(
    counts: dict[str, int], path: Path, title: str, *, rotate: bool = False
) -> None:
    import matplotlib.pyplot as plt

    if not counts:
        return
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.bar(list(counts), list(counts.values()))
    axis.set_title(title)
    axis.set_ylabel("Rows")
    if rotate:
        axis.tick_params(axis="x", labelrotation=45)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def _casefold_row(row: dict[str, str | None]) -> dict[str, str]:
    return {(key or "").casefold(): (value or "").strip() for key, value in row.items()}


def _get(row: dict[str, str], *keys: str) -> str:
    for key in keys:
        value = row.get(key.casefold(), "")
        if value:
            return value
    return ""


def _get_required(row: dict[str, str], key: str) -> str:
    value = _get(row, key)
    if not value:
        raise ValueError(f"Missing required CSV column value: {key}")
    return value
