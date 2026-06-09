# Implementation Checklist

This checklist is the execution order for turning the MedSpec-Bench plan into code and Slurm jobs.

## Phase 0: Repo And Environment

Implementation tasks:

- Create `src/medspec/` package structure.
- Create `scripts/` and `scripts/slurm/`.
- Create `slurm_logs/`, `outputs/`, and `results/` directories or document that scripts create them at runtime.
- Install MedSpec in editable mode.
- Install the repo-local `vllm/` fork in editable mode.
- Run focused vLLM multimodal speculative decoding tests.

Acceptance criteria:

- `python -c "import medspec"` works.
- The vLLM Python API imports in the benchmark environment.
- `pytest tests/v1/spec_decode/test_multimodal_text_only_draft.py -v` passes inside `vllm/`.
- Slurm templates share one environment setup file.

## Phase 1: Data Pipeline

Implementation tasks:

- Implement MIMIC metadata loading.
- Implement report section extraction for findings and impression.
- Select one frontal image per study.
- Generate wrong-image mappings across studies, preferably across patients.
- Define and validate the subset JSONL schema.
- Add `scripts/build_mimic_subset.py`.

Acceptance criteria:

- A 50-100 study development subset can be generated.
- Every row has `study_id`, `image_path`, `reference_report`, and `wrong_image_path`.
- Dataset validation catches missing images, empty reports, duplicate studies, and invalid wrong-image mappings.
- A manifest reports counts by split, view position, label, and subset role.

## Phase 2: vLLM Inference

Implementation tasks:

- Implement visual-condition definitions.
- Implement prompt construction.
- Implement vLLM target and draft model loading.
- Implement speculative config construction.
- Implement baseline and speculative generation.
- Extract or record timing, throughput, and acceptance metrics.
- Add `scripts/smoke_test_pairs.py`.
- Add `scripts/run_inference.py`.

Acceptance criteria:

- Baseline image-target inference runs on 5 examples.
- `draft_image_target_image` runs on 5 examples for at least one compatible pair.
- `draft_noimage_target_image` runs or fails with a documented vLLM/model compatibility reason.
- Output JSONL rows include run metadata, generated text, timing fields, and acceptance fields.
- Failed examples are logged without corrupting completed rows.

## Phase 3: Slurm Scripts

Implementation tasks:

- Add `scripts/slurm/env.sh`.
- Add smoke-test Slurm template.
- Add inference Slurm template.
- Add evaluation Slurm template.
- Add figure-generation Slurm template.
- Ensure job names and run IDs encode condition, GPU, batch size, and spec-token count.

Acceptance criteria:

- Slurm logs go to `slurm_logs/`.
- GPU type can be selected from `a6000`, `h200`, `a100`, and `l40s`.
- A smoke-test job can run on the cluster.
- An inference job can run on the development subset.
- Jobs fail early when required model or dataset paths are missing.

## Phase 4: Evaluation

Implementation tasks:

- Implement generated-report to reference-report matching.
- Integrate CheXbert or CheXpert-label evaluation.
- Add optional RadGraph evaluation.
- Implement metric merging.
- Implement quality-retained speedup calculation.
- Implement bootstrap confidence intervals.

Acceptance criteria:

- Every completed generation row can be evaluated or receives an explicit evaluation error.
- Merged metrics include latency, tokens per second, acceptance rate, clinical-label F1, and quality-retained speedup.
- Results can be exported as JSONL and CSV.
- Bootstrap intervals are computed over studies.

## Phase 5: Experiments And Analysis

Implementation tasks:

- Run compatibility smoke tests for planned model pairs.
- Run the minimum viable matrix on the development subset.
- Run the main benchmark for at least one model pair.
- Generate figures and tables.
- Select qualitative examples for the paper.

Acceptance criteria:

- Table 1 reports model-pair compatibility.
- Table 2 reports main latency, speedup, acceptance, and quality metrics.
- Table 3 reports error categories for key conditions.
- Figures can be regenerated from saved `results/` artifacts.
- Paper claims distinguish raw speedup from quality-retained speedup.

## Stop-Go Gates

Do not launch main 500-1,000 study jobs until:

- The development subset validates cleanly.
- One baseline run and one speculative run complete.
- The output schema has been consumed by evaluation code.
- Slurm resource requests are known to be sufficient for the selected model pair.

Do not add optional experiments until:

- The minimum viable matrix runs end-to-end.
- Evaluation metrics are merged.
- At least one main figure can be generated.

## Minimum Deliverable

The minimum successful project deliverable is:

- One validated MIMIC-CXR-JPG subset.
- One compatible draft-target model pair via vLLM, starting with `Qwen/Qwen3-VL-2B-Instruct` → `Qwen/Qwen3-VL-8B-Instruct`.
- Three core conditions: `target_image_no_spec`, `draft_image_target_image`, and `draft_noimage_target_image`.
- Latency, acceptance, and clinical-label quality metrics.
- A quality-retained speedup table.
- A short qualitative analysis of image-aware versus no-image drafting.
