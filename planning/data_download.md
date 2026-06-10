# MIMIC-CXR-JPG Data Acquisition Plan

## Scope

Download source data outside the repository under:

```text
/pasteur/u/rdcunha/data
```

Then use the existing Phase 1 pipeline to generate repo-level MedSpec benchmark artifacts under:

```text
/pasteur/u/rdcunha/code/medspec/data
```

This plan requires PhysioNet credentialed access and signed DUAs for:

- MIMIC-CXR-JPG v2.1.0:
  - JPG files
  - `IMAGE_FILENAMES`
  - metadata CSV
  - split CSV
  - CheXpert labels
  - optional NegBio labels
  - checksums
- MIMIC-CXR v2.1.0:
  - free-text report archive, typically `mimic-cxr-reports.zip`
  - extracted report files

MIMIC-CXR-JPG provides JPG images and structured labels derived from reports. It does not replace the need for the companion MIMIC-CXR report files when building a report-generation benchmark.

## Target Layout

Use a staged layout under `/pasteur/u/rdcunha/data`:

```text
/pasteur/u/rdcunha/data/
  mimic-cxr-jpg/2.1.0/
    IMAGE_FILENAMES
    SHA256SUMS.txt
    files/
    mimic-cxr-*-metadata.csv.gz
    mimic-cxr-*-split.csv.gz
    mimic-cxr-*-chexpert.csv.gz
    mimic-cxr-*-negbio.csv.gz
    mimic-cxr-*-test-set-labeled.csv

  mimic-cxr/2.1.0/
    mimic-cxr-reports.zip
    files/
      p10/p10000032/s50414267.txt
      ...

  medspec/
    download_logs/
    manifests/
    selected_image_filenames/
```

Use wildcard-compatible logic in scripts because some files in the v2.1.0 project may retain `2.0.0` in the filename. Do not hard-code exact CSV names unless they are verified by file existence checks.

## Acquisition Strategy

Use official PhysioNet access rather than mirrors.

Use a two-stage acquisition strategy:

1. Metadata-first acquisition.
2. Image acquisition after path validation.

This avoids wasting time on a large image download before confirming that reports, metadata, labels, and the Phase 1 parser all align.

## Stage 0: Setup

Create directories:

```bash
mkdir -p /pasteur/u/rdcunha/data/mimic-cxr-jpg/2.1.0
mkdir -p /pasteur/u/rdcunha/data/mimic-cxr/2.1.0
mkdir -p /pasteur/u/rdcunha/data/medspec/download_logs
mkdir -p /pasteur/u/rdcunha/data/medspec/manifests
mkdir -p /pasteur/u/rdcunha/data/medspec/selected_image_filenames
```

Check available storage before download:

```bash
df -h /pasteur/u/rdcunha/data
du -sh /pasteur/u/rdcunha/data/mimic-cxr-jpg/2.1.0 || true
du -sh /pasteur/u/rdcunha/data/mimic-cxr/2.1.0 || true
```

## Stage 1: Download Metadata and Reports First

Download MIMIC-CXR-JPG top-level metadata files first:

- `IMAGE_FILENAMES`
- `SHA256SUMS.txt`
- metadata CSV
- split CSV
- CheXpert labels
- optional NegBio labels
- optional test-set labeled CSV

Download the MIMIC-CXR report archive from the companion MIMIC-CXR project:

- `mimic-cxr-reports.zip`

Keep the compressed CSV files as `.csv.gz` unless the parser cannot read them. The Phase 1 builder should support `.csv.gz` directly.

Recommended layout after this stage:

```text
/pasteur/u/rdcunha/data/mimic-cxr-jpg/2.1.0/
  IMAGE_FILENAMES
  SHA256SUMS.txt
  mimic-cxr-*-metadata.csv.gz
  mimic-cxr-*-split.csv.gz
  mimic-cxr-*-chexpert.csv.gz
  mimic-cxr-*-negbio.csv.gz

/pasteur/u/rdcunha/data/mimic-cxr/2.1.0/
  mimic-cxr-reports.zip
```

Extract reports:

```bash
cd /pasteur/u/rdcunha/data/mimic-cxr/2.1.0
unzip -n mimic-cxr-reports.zip
```

After extraction, verify that report paths follow the expected layout:

```bash
find /pasteur/u/rdcunha/data/mimic-cxr/2.1.0/files -name "s*.txt" | head
```

Expected pattern:

```text
/pasteur/u/rdcunha/data/mimic-cxr/2.1.0/files/p10/p10000032/s50414267.txt
```

## Stage 2: Metadata Sanity Checks

Before downloading images, validate that the metadata, reports, and labels can be read.

Check that key files exist:

```bash
ls -lh /pasteur/u/rdcunha/data/mimic-cxr-jpg/2.1.0/IMAGE_FILENAMES
ls -lh /pasteur/u/rdcunha/data/mimic-cxr-jpg/2.1.0/*metadata*.csv.gz
ls -lh /pasteur/u/rdcunha/data/mimic-cxr-jpg/2.1.0/*split*.csv.gz
ls -lh /pasteur/u/rdcunha/data/mimic-cxr-jpg/2.1.0/*chexpert*.csv.gz
ls -lh /pasteur/u/rdcunha/data/mimic-cxr/2.1.0/files
```

Run a small Python sanity check:

```bash
python - <<'PY'
from pathlib import Path
import pandas as pd

jpg_root = Path("/pasteur/u/rdcunha/data/mimic-cxr-jpg/2.1.0")
reports_root = Path("/pasteur/u/rdcunha/data/mimic-cxr/2.1.0/files")

metadata_csv = sorted(jpg_root.glob("*metadata*.csv.gz"))[0]
split_csv = sorted(jpg_root.glob("*split*.csv.gz"))[0]
chexpert_csv = sorted(jpg_root.glob("*chexpert*.csv.gz"))[0]

metadata = pd.read_csv(metadata_csv)
split = pd.read_csv(split_csv)
chexpert = pd.read_csv(chexpert_csv)

print("metadata:", metadata.shape, metadata.columns.tolist()[:10])
print("split:", split.shape, split.columns.tolist())
print("chexpert:", chexpert.shape, chexpert.columns.tolist()[:10])

required_metadata_cols = {"dicom_id", "subject_id", "study_id", "ViewPosition"}
missing = required_metadata_cols - set(metadata.columns)
if missing:
    raise RuntimeError(f"Missing metadata columns: {missing}")

sample = metadata.dropna(subset=["subject_id", "study_id"]).head(20)
resolved = 0
for _, row in sample.iterrows():
    subject_id = str(int(row["subject_id"]))
    study_id = str(int(row["study_id"]))
    p_prefix = f"p{subject_id[:2]}"
    p_dir = f"p{subject_id}"
    s_file = f"s{study_id}.txt"
    report_path = reports_root / p_prefix / p_dir / s_file
    if report_path.exists():
        resolved += 1

print(f"Resolved {resolved}/{len(sample)} sample report paths")
PY
```

Do not proceed to the image download until representative report paths resolve correctly.

## Stage 3: Decide Full vs Subset Image Download

There are two valid strategies.

### Option A: Full JPG Download

Use this if storage is sufficient and future reuse matters.

Pros:

- Simpler.
- Supports repeated subset generation.
- Avoids needing to re-download images later.

Cons:

- Large download.
- More storage.
- More time.

### Option B: Selected-Image Download for MedSpec 500

Use this if the immediate goal is only the 500-study benchmark.

Pros:

- Much faster.
- Less storage.
- Enough for the current project.

Cons:

- Requires metadata/report filtering before image download.
- Less flexible for future experiments.

Recommended first pass: use Option B for the MedSpec 500 benchmark, then optionally download the full JPG dataset later.

## Stage 4A: Full JPG Download

If using full download, use the official `IMAGE_FILENAMES` workflow.

```bash
cd /pasteur/u/rdcunha/data/mimic-cxr-jpg/2.1.0

wget \
  --recursive \
  --no-parent \
  --no-host-directories \
  --cut-dirs=1 \
  --continue \
  --timestamping \
  --tries=20 \
  --timeout=30 \
  --waitretry=10 \
  --read-timeout=60 \
  --no-verbose \
  --user "$PHYSIONET_USERNAME" \
  --ask-password \
  --input-file IMAGE_FILENAMES \
  --base=https://physionet.org/files/mimic-cxr-jpg/2.1.0/ \
  --append-output /pasteur/u/rdcunha/data/medspec/download_logs/mimic_cxr_jpg_full_wget.log
```

If cluster policy allows `.netrc`, prefer that over interactive password prompts for long-running jobs.

Example `.netrc` pattern:

```text
machine physionet.org
login YOUR_USERNAME
password YOUR_PASSWORD
```

Then restrict permissions:

```bash
chmod 600 ~/.netrc
```

Do not commit credentials, logs containing credentials, or `.netrc` files.

## Stage 4B: Selected-Image Download for MedSpec 500

For the first benchmark, it may be better to download only images needed by the selected 500 main studies plus dev/audit studies.

Recommended flow:

1. Use metadata, reports, split, and labels to identify eligible studies.
2. Select the frozen main/dev/audit studies.
3. Write selected image paths to:

```text
/pasteur/u/rdcunha/data/medspec/selected_image_filenames/medspec_selected_IMAGE_FILENAMES.txt
```

4. Download only those images using the same PhysioNet base URL.

Example selected-image download command:

```bash
cd /pasteur/u/rdcunha/data/mimic-cxr-jpg/2.1.0

wget \
  --recursive \
  --no-parent \
  --no-host-directories \
  --cut-dirs=1 \
  --continue \
  --timestamping \
  --tries=20 \
  --timeout=30 \
  --waitretry=10 \
  --read-timeout=60 \
  --no-verbose \
  --user "$PHYSIONET_USERNAME" \
  --ask-password \
  --input-file /pasteur/u/rdcunha/data/medspec/selected_image_filenames/medspec_selected_IMAGE_FILENAMES.txt \
  --base=https://physionet.org/files/mimic-cxr-jpg/2.1.0/ \
  --append-output /pasteur/u/rdcunha/data/medspec/download_logs/mimic_cxr_jpg_selected_wget.log
```

This selected-image strategy requires the Phase 1 builder or a helper script to support candidate selection before image existence validation.

## Stage 5: Checksum and Source Validation

Verify checksums where possible:

```bash
cd /pasteur/u/rdcunha/data/mimic-cxr-jpg/2.1.0
sha256sum -c SHA256SUMS.txt 2>&1 | tee /pasteur/u/rdcunha/data/medspec/download_logs/sha256_check.log
```

If checking the entire JPG dataset is too slow, at least checksum top-level metadata files and a random sample of downloaded images.

Count downloaded JPGs and compare against the selected or full file list:

```bash
cd /pasteur/u/rdcunha/data/mimic-cxr-jpg/2.1.0

expected=$(grep -c '\.jpg' IMAGE_FILENAMES)
actual=$(find files -name '*.jpg' | wc -l)

echo "Expected JPGs from IMAGE_FILENAMES: $expected"
echo "Actual downloaded JPGs: $actual"
```

For selected-image download, compare against the selected filename list instead:

```bash
selected_list=/pasteur/u/rdcunha/data/medspec/selected_image_filenames/medspec_selected_IMAGE_FILENAMES.txt
expected=$(grep -c '\.jpg' "$selected_list")
actual=$(find files -name '*.jpg' | wc -l)

echo "Expected selected JPGs: $expected"
echo "Actual downloaded JPGs: $actual"
```

## Stage 6: Build Source Manifest

Create a source-data manifest before running the MedSpec subset builder.

Recommended output:

```text
/pasteur/u/rdcunha/data/medspec/manifests/source_manifest.json
```

The manifest should include:

- Dataset names.
- Dataset versions.
- Local paths.
- File counts.
- Byte sizes.
- Checksum status.
- Download timestamps.
- Whether the image download is full or selected-only.
- No credentials.
- No report text.
- No PHI-containing fields.

Example manifest-generation command shape:

```bash
python scripts/create_source_manifest.py \
  --jpg-root /pasteur/u/rdcunha/data/mimic-cxr-jpg/2.1.0 \
  --reports-root /pasteur/u/rdcunha/data/mimic-cxr/2.1.0 \
  --out /pasteur/u/rdcunha/data/medspec/manifests/source_manifest.json
```

## Stage 7: Phase 1 Subset Generation

After staging and validation, run the existing Phase 1 builder from the repository root:

```bash
cd /pasteur/u/rdcunha/code/medspec

python scripts/build_mimic_subset.py \
  --image-root /pasteur/u/rdcunha/data/mimic-cxr-jpg/2.1.0/files \
  --metadata-csv /pasteur/u/rdcunha/data/mimic-cxr-jpg/2.1.0/mimic-cxr-2.0.0-metadata.csv.gz \
  --split-csv /pasteur/u/rdcunha/data/mimic-cxr-jpg/2.1.0/mimic-cxr-2.0.0-split.csv.gz \
  --reports-root /pasteur/u/rdcunha/data/mimic-cxr/2.1.0/files \
  --labels-csv /pasteur/u/rdcunha/data/mimic-cxr-jpg/2.1.0/mimic-cxr-2.0.0-chexpert.csv.gz \
  --n-main 500 \
  --n-dev 100 \
  --n-audit 100 \
  --main-split test \
  --frontal-only \
  --prefer-view PA \
  --min-report-words 20 \
  --wrong-image-strategy same_split_same_view_different_patient \
  --seed 123 \
  --out-dir data/
```

If the exact CSV filenames differ, resolve them with `ls` first and pass the actual paths.

## Stage 8: Strict Validation

Run strict validation:

```bash
cd /pasteur/u/rdcunha/code/medspec

python scripts/validate_mimic_subset.py \
  --subset data/medspec_mimic_main_500.jsonl \
  --image-root /pasteur/u/rdcunha/data/mimic-cxr-jpg/2.1.0/files \
  --strict \
  --out data/validation/main_500_validation_report.json
```

Validation should verify:

- Every selected image exists.
- Every selected report exists.
- Every row has non-empty reference text.
- Every row has a single selected frontal image.
- Every row has a valid wrong-image mapping.
- Wrong images are not from the same study.
- Wrong images preferably are not from the same patient.
- Label keys are consistent.
- Main/dev/audit split roles do not overlap.
- The frozen 500-study main subset is reproducible under the fixed seed.

## Expected Deliverables

Source data under `/pasteur/u/rdcunha/data`:

```text
/pasteur/u/rdcunha/data/mimic-cxr-jpg/2.1.0/
  IMAGE_FILENAMES
  SHA256SUMS.txt
  files/
  mimic-cxr-*-metadata.csv.gz
  mimic-cxr-*-split.csv.gz
  mimic-cxr-*-chexpert.csv.gz
  mimic-cxr-*-negbio.csv.gz

/pasteur/u/rdcunha/data/mimic-cxr/2.1.0/
  mimic-cxr-reports.zip
  files/

/pasteur/u/rdcunha/data/medspec/
  download_logs/
  manifests/source_manifest.json
  selected_image_filenames/
```

Repo-level derived artifacts under `/pasteur/u/rdcunha/code/medspec/data`:

```text
/pasteur/u/rdcunha/code/medspec/data/
  medspec_mimic_main_500.jsonl
  medspec_mimic_dev.jsonl
  medspec_mimic_audit.jsonl
  medspec_mimic_manifest.json
  medspec_mimic_selected_studies.txt
  medspec_mimic_excluded_studies.jsonl
  validation/
    main_500_validation_report.json
    main_500_validation_errors.jsonl
    main_500_label_distribution.png
    main_500_view_distribution.png
    main_500_report_length_distribution.png
```

## Important Constraints

Do not commit or redistribute:

- Raw MIMIC data.
- Extracted report text.
- Generated benchmark JSONL rows containing report text.
- Protected-data-derived artifacts unless the project policy explicitly allows it.

Keep raw data in:

```text
/pasteur/u/rdcunha/data
```

outside the repository.

The repository's `.gitignore` should protect `data/*`, but this is not enough by itself. Before using Git, verify:

```bash
git status --ignored --short data/
```

Generated MedSpec JSONL files contain report text and should be treated as protected-data-derived artifacts.

Do not upload these files to public GitHub, public cloud buckets, or non-approved sharing services.

## Done Criteria

- PhysioNet-authenticated metadata and report files are downloaded outside the repository.
- Reports are extracted and representative report paths resolve by `subject_id` and `study_id`.
- Metadata, split, and label CSVs can be read directly from `.csv.gz` files.
- Image acquisition strategy is selected: full JPG download or selected-image download.
- Download logs are saved under `/pasteur/u/rdcunha/data/medspec/download_logs`.
- A source manifest is saved under `/pasteur/u/rdcunha/data/medspec/manifests`.
- The Phase 1 builder generates the frozen 500-study main subset plus dev/audit subsets.
- Strict validation passes before any vLLM inference run.
- Protected data and protected-data-derived artifacts remain outside Git tracking.
