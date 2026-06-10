from __future__ import annotations

import gzip
from pathlib import Path

from medspec.data.mimic import load_image_records
from medspec.data.schema import COMMON_LABELS
from medspec.data.source_data import select_image_filenames


def test_load_image_records_reads_gzip_metadata(tmp_path: Path) -> None:
    metadata_csv = tmp_path / "mimic-cxr-2.0.0-metadata.csv.gz"
    _write_gzip(
        metadata_csv,
        "dicom_id,subject_id,study_id,ViewPosition\n"
        "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa,10000032,50414267,PA\n",
    )

    records = load_image_records(
        metadata_csv=metadata_csv,
        image_root=tmp_path / "files",
        split_map={},
    )

    assert len(records) == 1
    assert records[0].subject_id == "p10000032"
    assert records[0].study_id == "s50414267"
    assert records[0].image_rel_path.endswith(
        "p10/p10000032/s50414267/aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa.jpg"
    )


def test_select_image_filenames_uses_reports_without_downloaded_images(
    tmp_path: Path,
) -> None:
    jpg_root = tmp_path / "mimic-cxr-jpg" / "2.1.0"
    reports_root = tmp_path / "mimic-cxr" / "2.1.0" / "files"
    jpg_root.mkdir(parents=True)
    _write_gzip(
        jpg_root / "mimic-cxr-2.0.0-metadata.csv.gz",
        "dicom_id,subject_id,study_id,ViewPosition\n"
        "dicom-a,10000032,50414267,PA\n"
        "dicom-b,10000033,50414268,AP\n",
    )
    _write_gzip(
        jpg_root / "mimic-cxr-2.0.0-split.csv.gz",
        "dicom_id,study_id,split\n"
        "dicom-a,50414267,test\n"
        "dicom-b,50414268,test\n",
    )
    _write_gzip(
        jpg_root / "mimic-cxr-2.0.0-chexpert.csv.gz",
        _labels_csv(("50414267", "50414268")),
    )
    _write_report(
        reports_root / "p10" / "p10000032" / "s50414267.txt",
        "FINDINGS: The lungs are clear without focal consolidation. "
        "There is no pleural effusion or pneumothorax. "
        "The cardiomediastinal silhouette is not enlarged.\n"
        "IMPRESSION: No acute cardiopulmonary abnormality is present today.",
    )
    _write_report(
        reports_root / "p10" / "p10000033" / "s50414268.txt",
        "FINDINGS: Mild bibasilar opacities are present and likely reflect "
        "atelectatic change. No pleural effusion or pneumothorax is seen. "
        "The cardiac silhouette is mildly enlarged.\n"
        "IMPRESSION: Mild bibasilar atelectatic opacity without pneumothorax.",
    )

    image_filenames, manifest = select_image_filenames(
        jpg_root=jpg_root,
        reports_files_root=reports_root,
        n_main=1,
        n_dev=1,
        n_audit=0,
        seed=123,
    )

    assert len(image_filenames) == 2
    assert all(path.startswith("files/") for path in image_filenames)
    assert manifest["selected_counts"]["total_images"] == 2


def _write_gzip(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as file:
        file.write(text)


def _write_report(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _labels_csv(study_ids: tuple[str, ...]) -> str:
    lines = ["study_id," + ",".join(COMMON_LABELS)]
    for study_id in study_ids:
        lines.append(study_id + "," + ",".join("0" for _ in COMMON_LABELS))
    return "\n".join(lines) + "\n"
