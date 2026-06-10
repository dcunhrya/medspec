"""Stable JSONL schema for MedSpec-Bench MIMIC subsets."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

ALLOWED_SPLITS = {"train", "validate", "test", "unknown"}
ALLOWED_SUBSET_ROLES = {"dev", "main", "audit"}
FRONTAL_VIEW_POSITIONS = {"AP", "PA"}

COMMON_LABELS = (
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Pleural Effusion",
    "Pneumonia",
    "Pneumothorax",
    "Support Devices",
    "No Finding",
)


@dataclass(slots=True)
class SubsetRow:
    """One study-level example consumed by inference and evaluation."""

    study_id: str
    subject_id: str
    dicom_id: str
    split: str
    image_rel_path: str
    image_path: str
    view_position: str
    clinical_indication: str
    reference_findings: str
    reference_impression: str
    reference_report: str
    raw_report: str
    labels: dict[str, int | None] = field(default_factory=dict)
    wrong_image_rel_path: str | None = None
    wrong_image_path: str | None = None
    wrong_image_study_id: str | None = None
    wrong_image_subject_id: str | None = None
    wrong_image_dicom_id: str | None = None
    wrong_image_view_position: str | None = None
    wrong_image_strategy: str | None = None
    blank_image_path: str | None = None
    subset_role: str = "dev"
    build_seed: int = 0
    row_version: str = "v1"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SubsetRow":
        return cls(
            study_id=str(data["study_id"]),
            subject_id=str(data["subject_id"]),
            dicom_id=str(data["dicom_id"]),
            split=normalize_split(str(data.get("split", "unknown"))),
            image_rel_path=str(data.get("image_rel_path", "")),
            image_path=str(data["image_path"]),
            view_position=str(data.get("view_position", "")).upper(),
            clinical_indication=str(data.get("clinical_indication", "")),
            reference_findings=str(data.get("reference_findings", "")),
            reference_impression=str(data.get("reference_impression", "")),
            reference_report=str(data["reference_report"]),
            raw_report=str(data.get("raw_report", "")),
            labels=_coerce_labels(data.get("labels", {})),
            wrong_image_rel_path=(
                str(data["wrong_image_rel_path"])
                if data.get("wrong_image_rel_path") is not None
                else None
            ),
            wrong_image_path=(
                str(data["wrong_image_path"])
                if data.get("wrong_image_path") is not None
                else None
            ),
            wrong_image_study_id=(
                str(data["wrong_image_study_id"])
                if data.get("wrong_image_study_id") is not None
                else None
            ),
            wrong_image_subject_id=(
                str(data["wrong_image_subject_id"])
                if data.get("wrong_image_subject_id") is not None
                else None
            ),
            wrong_image_dicom_id=(
                str(data["wrong_image_dicom_id"])
                if data.get("wrong_image_dicom_id") is not None
                else None
            ),
            wrong_image_view_position=(
                str(data["wrong_image_view_position"]).upper()
                if data.get("wrong_image_view_position") is not None
                else None
            ),
            wrong_image_strategy=(
                str(data["wrong_image_strategy"])
                if data.get("wrong_image_strategy") is not None
                else None
            ),
            blank_image_path=(
                str(data["blank_image_path"])
                if data.get("blank_image_path") is not None
                else None
            ),
            subset_role=str(data.get("subset_role", "dev")),
            build_seed=int(data.get("build_seed", 0)),
            row_version=str(data.get("row_version", "v1")),
        )


def normalize_subject_id(value: str | int) -> str:
    text = str(value).strip()
    if text.startswith("p"):
        return text
    return f"p{text}"


def normalize_study_id(value: str | int) -> str:
    text = str(value).strip()
    if text.startswith("s"):
        return text
    return f"s{text}"


def normalize_split(value: str | None) -> str:
    text = (value or "unknown").strip().lower()
    aliases = {"valid": "validate", "val": "validate", "validation": "validate"}
    return aliases.get(text, text if text in ALLOWED_SPLITS else "unknown")


def write_jsonl(rows: Iterable[SubsetRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row.to_dict(), sort_keys=True) + "\n")


def read_jsonl(path: Path) -> list[SubsetRow]:
    rows: list[SubsetRow] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rows.append(SubsetRow.from_dict(json.loads(stripped)))
            except (KeyError, TypeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid subset JSONL row {line_number}: {exc}") from exc
    return rows


def _coerce_labels(raw_labels: Any) -> dict[str, int | None]:
    if not isinstance(raw_labels, dict):
        return {}

    labels: dict[str, int | None] = {}
    for key, value in raw_labels.items():
        if value in ("", None):
            labels[str(key)] = None
        else:
            labels[str(key)] = int(float(value))
    return labels
