# Phase 1: Data Pipeline

## Goal

Create a controlled MIMIC-CXR-JPG subset for report generation experiments, with enough metadata to support image, no-image, wrong-image, and blank-image speculative decoding conditions.

The data pipeline should produce stable JSONL files that every later phase can consume without re-reading raw MIMIC metadata.

The first paper-scale benchmark will use a frozen 500-study main evaluation subset. Every visual condition should run on the exact same 500 studies so that latency, acceptance rate, generation quality, and visual-context effects are paired at the study level.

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

Recommended responsibilities:

- `mimic.py`: load MIMIC metadata, split files, image paths, and labels.
- `reports.py`: parse and clean report text into findings, impression, indication/history, and full report fields.
- `schema.py`: define the stable JSONL row format and required fields.
- `visual_conditions.py`: assign correct, wrong, blank, and no-image condition metadata.
- `validation.py`: enforce all dataset and condition-level invariants before inference.

## Input Assumptions

The implementation should support user-provided paths for:

- MIMIC-CXR-JPG image root.
- MIMIC metadata CSV files.
- MIMIC split file, if available.
- Report text root or pre-extracted report table.
- Optional structured labels from MIMIC-CXR-JPG.

Do not hard-code local dataset paths. Slurm jobs and scripts should pass them explicitly.

The pipeline should support both absolute and relative image paths. The saved JSONL should include relative paths when possible so that the same subset can be moved between local machines and clusters.

## Primary Subsets

Create a subset size:

- Main evaluation: 500 studies for paper results.

Optional support:

- Development subset: 50-100 studies for prompt, inference, and evaluation debugging.
- Audit subset: 50-100 studies for manual inspection of reports, labels, and visual-condition assignments.

The main 500-study subset should be frozen with a fixed random seed and saved study IDs. Once experiments begin, this subset should not be regenerated silently.

Provide dataset statistics in the form of a JSON file and plots.

Required saved artifacts:

```text
data/
  medspec_mimic_main_500.jsonl
  medspec_mimic_dev.jsonl
  medspec_mimic_audit.jsonl
  medspec_mimic_manifest.json
  medspec_mimic_selected_studies.txt
  medspec_mimic_excluded_studies.jsonl
```

The manifest should include:

- Number of studies.
- Number of unique patients.
- Counts by official split.
- Counts by AP/PA view.
- Counts by label.
- Report length summary.
- Findings/impression availability.
- Wrong-image assignment success rate.
- Random seed.
- Dataset build timestamp.
- Input metadata file versions or paths.

## Study Selection Rules

Use one study-level row per example.

Required filtering:

- Keep studies with at least one frontal chest radiograph.
- Prefer a single frontal AP or PA image per study for the first benchmark.
- Require a usable reference report with findings, impression, or both.
- Exclude reports that are empty, extremely short, metadata-only, or mostly placeholders.
- Preserve official split labels when available.
- For the main evaluation set, prefer sampling from the official test split when available.

Recommended report filtering:

- Require at least 20 words in the combined findings and impression.
- Require either findings or impression to contain diagnostic content.
- Exclude reports that only describe technique, comparison, or administrative metadata.
- Preserve the raw report text for auditability, but evaluate against cleaned findings/impression/report fields.

Recommended image selection:

- If both PA and AP frontal views are available, prefer PA for standardization unless the study only has AP.
- If multiple frontal images are available, choose deterministically using a fixed priority rule.
- Save the selected image identifier so the choice is reproducible.

Recommended balancing:

- Track common labels such as atelectasis, cardiomegaly, consolidation, edema, pleural effusion, pneumonia, pneumothorax, support devices, and no finding.
- Stratify if convenient, but do not block the first benchmark on perfect balance.
- Avoid an evaluation subset dominated by “No Finding” studies.
- Save the final label distribution and compare it against the eligible candidate pool.

For the 500-study main subset, use deterministic sampling with a fixed seed. The sampling procedure should be reproducible from the saved configuration and selected study list.

## JSONL Schema

Each subset row should include:

```json
{
  "study_id": "s00000000",
  "subject_id": "p00000000",
  "dicom_id": "00000000-00000000-00000000-00000000-00000000",
  "split": "train|validate|test|unknown",

  "image_rel_path": "p00/p00000000/s00000000/00000000.jpg",
  "image_path": "/path/to/frontal.jpg",
  "view_position": "AP|PA",

  "clinical_indication": "...",
  "reference_findings": "...",
  "reference_impression": "...",
  "reference_report": "...",
  "raw_report": "...",

  "labels": {
    "Atelectasis": 0,
    "Cardiomegaly": 1,
    "Consolidation": 0,
    "Edema": 0,
    "Pleural Effusion": 0,
    "Pneumonia": 0,
    "Pneumothorax": 0,
    "Support Devices": 1,
    "No Finding": 0
  },

  "wrong_image_rel_path": "p00/p00000001/s00000001/11111111.jpg",
  "wrong_image_path": "/path/to/different_patient.jpg",
  "wrong_image_study_id": "s00000001",
  "wrong_image_subject_id": "p00000001",
  "wrong_image_dicom_id": "11111111-11111111-11111111-11111111-11111111",
  "wrong_image_view_position": "AP|PA",
  "wrong_image_strategy": "same_split_same_view_different_patient",

  "blank_image_path": null,

  "subset_role": "dev|main|audit",
  "build_seed": 123,
  "row_version": "v1"
}
```

`wrong_image_path` must not point to the same study. Prefer avoiding the same patient as well.

Recommended wrong-image assignment priority:

1. Same official split.
2. Same view position.
3. Different study.
4. Different patient.
5. Similar broad label profile if possible.

The wrong-image mapping should be deterministic under the build seed.

`blank_image_path` may be null if blank images are generated later by the inference layer.

If labels are unavailable for a row, the pipeline should either use an empty label dictionary or a consistent label dictionary with null values. Avoid mixing inconsistent label keys across rows.

## Prompt Template

Use the same task framing as the HTML project spec:

```text
You are an expert radiology assistant. Given the chest X-ray and the clinical indication below, write a concise, professional radiology report.

Clinical indication:
{clinical_indication}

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

If `clinical_indication` is unavailable, use one of the following strategies consistently:

1. Omit the clinical indication block entirely.
2. Use `Clinical indication: Not provided.`
3. Build two prompt variants, one with indication and one without, and record the prompt variant in the inference output.

Prompt construction should live in `src/medspec/data/` or `src/medspec/inference/`, not inside Slurm scripts.

The reference report should never be included in the generation prompt. It is only used for evaluation.

## Visual Condition Mapping

The subset should make these conditions possible:

- `target_image_no_spec`: target receives correct image, no speculative decoding.
- `draft_image_target_image`: draft and target both receive correct image.
- `draft_noimage_target_image`: target receives correct image, draft receives text-only prompt.
- `draft_blankimage_target_image`: target receives correct image, draft receives blank image.
- `draft_wrongimage_target_image`: target receives correct image, draft receives wrong image.
- `target_noimage_no_spec`: target receives text-only prompt, no speculative decoding.
- `draft_noimage_target_noimage`: draft and target both receive text-only prompt.

The pipeline only needs to provide the image paths and metadata. The inference layer decides which image is passed to draft and target.

The same 500 studies should be used for every condition. This is necessary for paired comparisons of:

- Report quality.
- Draft-target agreement.
- Accepted token rate.
- Wall-clock latency.
- Target model calls.
- Throughput.
- Failure modes from missing or misleading visual context.

Condition-specific outputs should be saved separately, but they should retain the original `study_id`, `subject_id`, `dicom_id`, and subset row metadata.

## Validation Gates

Before any Slurm inference run:

- Verify every `image_path` exists.
- Verify every row has a non-empty `reference_report`.
- Verify no duplicate `study_id` rows unless explicitly requested.
- Verify label keys are consistent across rows when labels are present.
- Verify all main examples have a valid selected frontal image.
- Verify every wrong image exists.
- Verify no wrong image comes from the same study.
- Verify wrong images preferably do not come from the same patient.
- Verify wrong-image view positions match the correct-image view positions when possible.
- Verify no study appears in more than one subset role unless explicitly requested.
- Verify the 500-study main subset remains unchanged once frozen.
- Save a small manifest with counts by split, view, label, report length, and subset role.

Recommended validation outputs:

```text
data/validation/
  main_500_validation_report.json
  main_500_validation_errors.jsonl
  main_500_label_distribution.png
  main_500_view_distribution.png
  main_500_report_length_distribution.png
```

The validation script should fail loudly if required fields are missing or if any required condition cannot be constructed.

## Output Location

At the end of this phase, the generated subset files should be written to the project-level `data/` folder so they can be downloaded, versioned, transferred to the cluster, and reused by later phases.

Expected outputs:

```text
data/
  medspec_mimic_main_500.jsonl
  medspec_mimic_dev.jsonl
  medspec_mimic_audit.jsonl
  medspec_mimic_manifest.json
  medspec_mimic_selected_studies.txt
  medspec_mimic_excluded_studies.jsonl
```

Expected validation outputs:

```text
data/validation/
  main_500_validation_report.json
  main_500_validation_errors.jsonl
  main_500_label_distribution.png
  main_500_view_distribution.png
  main_500_report_length_distribution.png
```

The build script should create the `data/` directory if it does not already exist.

The validation script should create the `data/validation/` directory if it does not already exist.

Later inference, evaluation, and Slurm scripts should read from these generated JSONL files rather than rebuilding the subset.

## Example Command

```bash
python scripts/build_mimic_subset.py \
  --image-root /path/to/mimic-cxr-jpg/files \
  --metadata-csv /path/to/mimic-cxr-2.0.0-metadata.csv \
  --split-csv /path/to/mimic-cxr-2.0.0-split.csv \
  --reports-root /path/to/mimic-cxr-reports/files \
  --labels-csv /path/to/mimic-cxr-2.0.0-chexpert.csv \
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

Optional additional command for validation:

```bash
python scripts/validate_mimic_subset.py \
  --subset data/medspec_mimic_main_500.jsonl \
  --image-root /path/to/mimic-cxr-jpg/files \
  --strict \
  --out data/validation/main_500_validation_report.json
```

## Done Criteria

- A development subset can be generated and validated.
- A frozen 500-study main evaluation subset can be generated reproducibly.
- Every row has a correct-image path, reference report, selected frontal image identifier, and wrong-image mapping.
- The schema is stable enough for inference and evaluation.
- The subset manifest exposes counts needed for methods and limitations sections.
- The same 500 studies can be reused across all visual and speculative decoding conditions.
- Validation fails before inference if required files, reports, labels, or wrong-image mappings are missing.
- All generated JSONL, manifest, selected-study, exclusion, and validation files are saved under the project-level `data/` folder and are ready to download or transfer to the cluster.