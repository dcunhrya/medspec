# Phase 1: Data Pipeline

## Goal

Create a controlled MIMIC-CXR-JPG subset for report generation experiments, with enough metadata to support image, no-image, wrong-image, and blank-image speculative decoding conditions.

The data pipeline should produce stable JSONL files that every later phase can consume without re-reading raw MIMIC metadata.

## Planned Modules

Reusable code belongs under `src/medspec/data/`:

```text
src/medspec/data/
  mimic.py
  schema.py
  reports.py
  visual_conditions.py
  validation.py
```

The user-facing CLI should be:

```text
scripts/build_mimic_subset.py
```

## Input Assumptions

The implementation should support user-provided paths for:

- MIMIC-CXR-JPG image root.
- MIMIC metadata CSV files.
- MIMIC split file, if available.
- Report text root or pre-extracted report table.
- Optional structured labels from MIMIC-CXR-JPG.

Do not hard-code local dataset paths. Slurm jobs and scripts should pass them explicitly.

## Primary Subsets

Create a subset size:

- Main evaluation: 500 studies for paper results.

Provide dataset statistics in the form of json file and plots.

## Study Selection Rules

Use one study-level row per example.

Required filtering:

- Keep studies with at least one frontal chest radiograph.
- Prefer a single frontal AP or PA image per study for the first benchmark.
- Require a usable reference report with findings, impression, or both.
- Exclude reports that are empty, extremely short, or metadata-only.
- Preserve official split labels when available.

Recommended balancing:

- Track common labels such as atelectasis, cardiomegaly, consolidation, edema, pleural effusion, pneumonia, pneumothorax, support devices, and no finding.
- Stratify if convenient, but do not block the first benchmark on perfect balance.

## JSONL Schema

Each subset row should include:

```json
{
  "study_id": "s00000000",
  "subject_id": "p00000000",
  "split": "train|validate|test|unknown",
  "image_path": "/path/to/frontal.jpg",
  "view_position": "AP|PA",
  "reference_findings": "...",
  "reference_impression": "...",
  "reference_report": "...",
  "labels": {
    "Atelectasis": 0,
    "Cardiomegaly": 1,
    "No Finding": 0
  },
  "wrong_image_path": "/path/to/different_patient.jpg",
  "blank_image_path": null,
  "subset_role": "dev|main|audit"
}
```

`wrong_image_path` must not point to the same study. Prefer avoiding the same patient as well.

`blank_image_path` may be null if blank images are generated later by the inference layer.

## Prompt Template

Use the same task framing as the HTML project spec:

```text
You are an expert radiology assistant. Given the chest X-ray and the clinical indication below, write a concise, professional radiology report. 

Format the report strictly with the following two Markdown headers:

**Findings:** 
Write 2-4 sentences describing the key radiographic findings. You must systematically evaluate and explicitly mention the status of:
- The lungs (opacities, consolidation)
- The pleural spaces (presence or absence of effusion or pneumothorax)
- The cardiac silhouette (size)

**Impression:** 
Write 1-2 sentences summarizing the most important abnormalities, or stating "No acute cardiopulmonary abnormality" if none are found. 

Constraints:
- Maintain a highly clinical, objective tone.
- Do not mention uncertainty about being an AI or not being a physician. 
- Do not include clinical recommendations unless explicitly supported by the imaging.
```

Prompt construction should live in `src/medspec/data/` or `src/medspec/inference/`, not inside Slurm scripts.

## Visual Condition Mapping

The subset should make these conditions possible:

- `target_image_no_spec`: target receives correct image, no speculative decoding.
- `draft_image_target_image`: draft and target both receive correct image.
- `draft_noimage_target_image`: target receives correct image, draft receives text-only prompt.
- `target_noimage_no_spec`: target receives text-only prompt, no speculative decoding.
- `draft_noimage_target_noimage`: draft and target both receive text-only prompt.
- `draft_blankimage_target_image`: target receives correct image, draft receives blank image.

The pipeline only needs to provide the image paths and metadata. The inference layer decides which image is passed to draft and target.

## Validation Gates

Before any Slurm inference run:

- Verify every `image_path` exists.
- Verify every row has a non-empty `reference_report`.
- Verify no duplicate `study_id` rows unless explicitly requested.
- Verify label keys are consistent across rows when labels are present.
- Save a small manifest with counts by split, view, label, and subset role.

## Example Command

```bash
python scripts/build_mimic_subset.py \
  --image-root /path/to/mimic-cxr-jpg/files \
  --metadata-csv /path/to/mimic-cxr-2.0.0-metadata.csv \
  --reports-root /path/to/mimic-cxr-reports/files \
  --labels-csv /path/to/mimic-cxr-2.0.0-chexpert.csv \
  --n-main 1000 \
  --n-dev 100 \
  --n-audit 100 \
  --frontal-only \
  --out data/medspec_mimic_subset.jsonl
```

## Done Criteria

- A development subset can be generated and validated.
- Every row has a correct-image path, reference report, and wrong-image mapping.
- The schema is stable enough for inference and evaluation.
- The subset manifest exposes counts needed for methods and limitations sections.
