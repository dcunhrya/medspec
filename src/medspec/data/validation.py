"""Validation and manifest generation for MedSpec subset JSONL files."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Iterable

from medspec.data.reports import report_word_count
from medspec.data.schema import ALLOWED_SUBSET_ROLES, FRONTAL_VIEW_POSITIONS, SubsetRow


class DatasetValidationError(ValueError):
    """Raised when a subset fails one or more validation gates."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("\n".join(errors))


def validate_subset(
    rows: Iterable[SubsetRow],
    *,
    allow_duplicate_studies: bool = False,
    require_existing_images: bool = True,
) -> list[str]:
    """Return validation errors without raising."""
    row_list = list(rows)
    errors: list[str] = []
    seen_studies: set[str] = set()
    label_keys: set[str] | None = None
    image_to_subject: dict[str, str] = {}
    image_to_study: dict[str, str] = {}
    study_roles: dict[str, set[str]] = defaultdict(set)

    for index, row in enumerate(row_list, start=1):
        prefix = f"row {index} study {row.study_id}:"
        image_to_subject[row.image_path] = row.subject_id
        image_to_study[row.image_path] = row.study_id
        study_roles[row.study_id].add(row.subset_role)

        if not row.study_id:
            errors.append(f"{prefix} missing study_id")
        if not row.subject_id:
            errors.append(f"{prefix} missing subject_id")
        if not row.dicom_id:
            errors.append(f"{prefix} missing dicom_id")
        if not row.image_rel_path:
            errors.append(f"{prefix} missing image_rel_path")
        if not row.image_path:
            errors.append(f"{prefix} missing image_path")
        elif require_existing_images and not Path(row.image_path).is_file():
            errors.append(f"{prefix} image_path does not exist: {row.image_path}")

        if not row.reference_report.strip():
            errors.append(f"{prefix} empty reference_report")
        if not (row.reference_findings.strip() or row.reference_impression.strip()):
            errors.append(f"{prefix} missing findings and impression")
        if row.view_position.upper() not in FRONTAL_VIEW_POSITIONS:
            errors.append(f"{prefix} non-frontal view_position: {row.view_position}")
        if row.subset_role not in ALLOWED_SUBSET_ROLES:
            errors.append(f"{prefix} invalid subset_role: {row.subset_role}")

        if row.study_id in seen_studies and not allow_duplicate_studies:
            errors.append(f"{prefix} duplicate study_id")
        seen_studies.add(row.study_id)

        current_label_keys = set(row.labels)
        if label_keys is None:
            label_keys = current_label_keys
        elif current_label_keys != label_keys:
            errors.append(f"{prefix} label keys differ from earlier rows")

        if not row.wrong_image_path:
            errors.append(f"{prefix} missing wrong_image_path")
        elif row.wrong_image_path == row.image_path:
            errors.append(f"{prefix} wrong_image_path matches image_path")
        elif require_existing_images and not Path(row.wrong_image_path).is_file():
            errors.append(
                f"{prefix} wrong_image_path does not exist: {row.wrong_image_path}"
            )
        if not row.wrong_image_rel_path:
            errors.append(f"{prefix} missing wrong_image_rel_path")
        if not row.wrong_image_study_id:
            errors.append(f"{prefix} missing wrong_image_study_id")
        if row.wrong_image_study_id == row.study_id:
            errors.append(f"{prefix} wrong_image_study_id matches study_id")
        if not row.wrong_image_subject_id:
            errors.append(f"{prefix} missing wrong_image_subject_id")
        if not row.wrong_image_dicom_id:
            errors.append(f"{prefix} missing wrong_image_dicom_id")
        if not row.wrong_image_view_position:
            errors.append(f"{prefix} missing wrong_image_view_position")
        elif row.wrong_image_view_position != row.view_position:
            errors.append(f"{prefix} wrong-image view differs from selected view")
        if not row.wrong_image_strategy:
            errors.append(f"{prefix} missing wrong_image_strategy")

        if row.blank_image_path and require_existing_images:
            if not Path(row.blank_image_path).is_file():
                errors.append(
                    f"{prefix} blank_image_path does not exist: {row.blank_image_path}"
                )

    for index, row in enumerate(row_list, start=1):
        if not row.wrong_image_path:
            continue
        wrong_study = image_to_study.get(row.wrong_image_path)
        wrong_subject = image_to_subject.get(row.wrong_image_path)
        if wrong_study == row.study_id:
            errors.append(
                f"row {index} study {row.study_id}: wrong_image_path points to same study"
            )
        if wrong_subject == row.subject_id:
            errors.append(
                f"row {index} study {row.study_id}: wrong_image_path points to same patient"
            )

    for study_id, roles in study_roles.items():
        if len(roles) > 1 and not allow_duplicate_studies:
            errors.append(f"study {study_id}: appears in multiple subset roles")

    return errors


def assert_valid_subset(
    rows: Iterable[SubsetRow],
    *,
    allow_duplicate_studies: bool = False,
    require_existing_images: bool = True,
) -> None:
    errors = validate_subset(
        rows,
        allow_duplicate_studies=allow_duplicate_studies,
        require_existing_images=require_existing_images,
    )
    if errors:
        raise DatasetValidationError(errors)


def build_manifest(
    rows: Iterable[SubsetRow],
    *,
    seed: int | None = None,
    input_paths: dict[str, str | None] | None = None,
    excluded_count: int = 0,
) -> dict[str, object]:
    row_list = list(rows)
    split_counts = Counter(row.split for row in row_list)
    view_counts = Counter(row.view_position for row in row_list)
    role_counts = Counter(row.subset_role for row in row_list)
    label_counts: dict[str, Counter[str]] = defaultdict(Counter)
    report_lengths = [report_word_count(row.reference_report) for row in row_list]
    wrong_assigned = sum(1 for row in row_list if row.wrong_image_path)
    findings_available = sum(1 for row in row_list if row.reference_findings.strip())
    impression_available = sum(1 for row in row_list if row.reference_impression.strip())

    for row in row_list:
        for label, value in row.labels.items():
            label_counts[label][str(value)] += 1

    return {
        "total_rows": len(row_list),
        "number_of_studies": len({row.study_id for row in row_list}),
        "number_of_unique_patients": len({row.subject_id for row in row_list}),
        "random_seed": seed,
        "dataset_build_timestamp": datetime.now(UTC).isoformat(),
        "input_paths": input_paths or {},
        "excluded_study_count": excluded_count,
        "counts_by_split": dict(sorted(split_counts.items())),
        "counts_by_view_position": dict(sorted(view_counts.items())),
        "counts_by_subset_role": dict(sorted(role_counts.items())),
        "counts_by_label": {
            label: dict(sorted(counts.items()))
            for label, counts in sorted(label_counts.items())
        },
        "report_length_summary": _report_length_summary(report_lengths),
        "findings_impression_availability": {
            "findings": findings_available,
            "impression": impression_available,
            "both": sum(
                1
                for row in row_list
                if row.reference_findings.strip() and row.reference_impression.strip()
            ),
        },
        "wrong_image_assignment_success_rate": (
            wrong_assigned / len(row_list) if row_list else 0.0
        ),
    }


def write_manifest(manifest: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, sort_keys=True)
        file.write("\n")


def validation_report(rows: Iterable[SubsetRow], errors: list[str]) -> dict[str, object]:
    row_list = list(rows)
    report = build_manifest(row_list)
    report["valid"] = not errors
    report["error_count"] = len(errors)
    report["errors"] = errors
    return report


def write_validation_errors(errors: list[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for error in errors:
            file.write(json.dumps({"error": error}, sort_keys=True) + "\n")


def _report_length_summary(lengths: list[int]) -> dict[str, object]:
    if not lengths:
        return {"min": 0, "max": 0, "mean": 0, "counts": {}}
    buckets = Counter(
        "<20" if length < 20 else "20-49" if length < 50 else "50-99" if length < 100 else "100+"
        for length in lengths
    )
    return {
        "min": min(lengths),
        "max": max(lengths),
        "mean": sum(lengths) / len(lengths),
        "counts": dict(sorted(buckets.items())),
    }
