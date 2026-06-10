# Phase 2: vLLM Inference

## Goal

Implement MedSpec inference wrappers that run baseline and speculative decoding conditions through the repo-local `vllm/` fork, while logging generated reports, latency, throughput, GPU memory, and draft-token acceptance metrics.

MedSpec should not reimplement speculative decoding. It should prepare prompts and visual inputs, call vLLM, and normalize outputs into stable benchmark schemas.

All benchmark inference must run through the repo-local vLLM Python API. Hugging Face model IDs are passed as vLLM model identifiers. Do not use `transformers.generate()` or other Hugging Face-only inference paths for benchmark results.

**Phase 2 delivers the inference stack and dev-subset validation.** Full 500-study production runs, Slurm launchers, evaluation, and paper figures belong in Phases 3–5. See `phase_5_experiments_and_analysis.md` for the complete experiment matrix and run stages.

All primary experiments use `batch_size=1`. Do not include batch-size sweeps in this phase.

## Scope Boundary

| In scope for Phase 2 | Deferred to later phases |
| --- | --- |
| Inference modules and CLIs | Slurm templates (`phase_3_slurm_scripts.md`) |
| Smoke tests and compatibility CSV | Full 500-study main benchmark (`phase_5_experiments_and_analysis.md`) |
| Dev-subset end-to-end runs for minimum matrix | CheXbert / quality metrics (`phase_4_evaluation.md`) |
| Output schema, validation, run metadata | Figures, tables, bootstrap CIs (`phase_5_experiments_and_analysis.md`) |
| Spike proofs for multimodal + speculative vLLM paths | Wrong-image / blank-image main runs until minimum matrix passes |

## Core Experimental Questions

This phase should make it possible to test:

- Whether speculative decoding accelerates medical VLM report generation.
- Whether draft-model visual context improves draft-target agreement.
- Whether text-only draft models can still provide useful speculation for multimodal targets.
- Whether incorrect or blank visual context harms acceptance rate, latency, or output quality.
- Whether general-domain and medical-domain draft-target pairs behave differently.

These questions are answered by the experiment runs planned in Phase 5, not by Phase 2 implementation alone.

## Planned Model Pairs

Use the smaller model as draft and the larger model as target within each domain.

| Domain | Role | Model ID |
| --- | --- | --- |
| General | Draft | `Qwen/Qwen3-VL-2B-Instruct` |
| General | Target | `Qwen/Qwen3-VL-8B-Instruct` |
| Medical | Draft | `OctoMed/OctoMed-4B` |
| Medical | Target | `OctoMed/OctoMed-8B` |

Configured draft-target pairs:

| `model_pair` ID | Draft | Target | Priority |
| --- | --- | --- | --- |
| `qwen3vl_2b_to_8b` | `Qwen/Qwen3-VL-2B-Instruct` | `Qwen/Qwen3-VL-8B-Instruct` | Required general baseline |
| `octomed_4b_to_8b` | `OctoMed/OctoMed-4B` | `OctoMed/OctoMed-8B` | Required medical pair |
| `qwen3vl_2b_to_octomed_8b` | `Qwen/Qwen3-VL-2B-Instruct` | `OctoMed/OctoMed-8B` | Cross-domain pair; smoke-test only until compatibility passes |

OctoMed is assumed to be fine-tuned from Qwen3 and to share the same tokenizer and vocabulary within the medical pair. **Do not assume cross-domain compatibility.** `compatibility.py` must verify tokenizer and vocabulary metadata for every pair and record failures in the compatibility CSV. This phase should not include n-gram speculation as a fallback or comparison condition.

## Reuse From Phase 1

Do not duplicate Phase 1 definitions. Import and extend existing modules:

| Phase 1 module | Phase 2 usage |
| --- | --- |
| `src/medspec/data/visual_conditions.py` | Source of truth for condition names and target/draft input routing |
| `src/medspec/data/prompt.py` | Source of truth for `REPORT_PROMPT_TEMPLATE` and `build_report_prompt()` |
| `src/medspec/data/schema.py` | `SubsetRow` input schema |
| `src/medspec/data/reports.py` | Optional parsing of generated findings/impression from model output |
| `src/medspec/data/validation.py` | Subset validation before inference |

`inference/conditions.py` should re-export or wrap `VISUAL_CONDITIONS` and add inference-specific helpers (image path resolution, vLLM request assembly). It should not redefine condition names.

`inference/prompts.py` should call `build_report_prompt()` and add only vLLM-specific message formatting (chat template, multimodal placeholders).

## Planned Modules

Reusable code belongs under `src/medspec/inference/`:

```text
src/medspec/inference/
  conditions.py      # wraps data/visual_conditions; resolves image paths per condition
  prompts.py         # wraps data/prompt; builds vLLM multimodal prompts
  model_pairs.py     # target/draft pair configs and IDs
  vllm_client.py     # LLM construction, sampling, speculative_config
  runner.py          # iterate JSONL, warmup, timed generation, error handling
  outputs.py         # normalize vLLM responses into JSONL rows
  timing.py          # wall-clock, CUDA sync, vLLM metric extraction
  compatibility.py   # tokenizer/vocab/processor/load checks (library functions)
  logging.py         # run-level structured logs and warnings
```

Start with `vllm_client.py`, `runner.py`, and `outputs.py`. Add `timing.py` and `logging.py` when `runner.py` grows beyond a single module.

The user-facing CLIs should be:

```text
scripts/smoke_test_pairs.py
scripts/run_inference.py
scripts/validate_inference_outputs.py
```

Recommended responsibilities:

- `conditions.py`: map `VisualCondition` + `SubsetRow` to target/draft image paths and visual-context labels.
- `prompts.py`: build vLLM-ready prompt strings and multimodal payloads from subset rows.
- `model_pairs.py`: define target/draft model pair configs.
- `vllm_client.py`: construct vLLM engines and sampling/speculation configs.
- `runner.py`: execute inference over JSONL subsets; orchestrate warmup and repeats.
- `timing.py`: measure wall-clock, TTFT, decode, throughput, and memory.
- `logging.py`: write structured run logs and warnings.
- `outputs.py`: normalize vLLM outputs into stable JSONL rows.
- `compatibility.py`: check tokenizer, vocabulary, processor, and vLLM load compatibility.

## vLLM Integration

Use the vLLM Python API as the default offline path:

```python
from vllm import LLM, SamplingParams
```

Target model construction should support:

- Model path or Hugging Face model ID.
- Model revision or local checkpoint path.
- Tensor parallel size.
- Draft tensor parallel size.
- Maximum model length.
- Maximum number of batched tokens.
- Multimodal processor options.
- GPU memory utilization.
- Quantization options if needed.
- `speculative_config` for draft-model speculation.

Draft-model speculative config should be generated from explicit MedSpec arguments:

```json
{
  "method": "draft_model",
  "model": "<draft_model>",
  "num_speculative_tokens": 4
}
```

All vLLM construction arguments should be saved in a run-level `run_config.json`.

### Multimodal Request Contract

This is the highest-risk integration point. Document and implement one explicit path for Qwen3-VL and OctoMed:

1. Build the text prompt with `build_report_prompt(clinical_indication=row.clinical_indication)`.
2. For image conditions, pass the resolved JPEG path through vLLM's multimodal API (typically `multi_modal_data={"image": ...}` on the generate request, or the equivalent supported by the repo-local fork).
3. For `no_image` inputs, omit image data from the request entirely. Do not pass a placeholder image unless vLLM requires one; if it does, document the fallback in `run_config.json`.
4. Use the model's chat template / processor through vLLM rather than hand-building raw token sequences.
5. Record processor options (max pixels, image resize policy) in `run_config.json`.

Engine layout:

- Prefer a single `LLM` instance with `speculative_config` when running speculative conditions (target + draft loaded together).
- Record peak GPU memory and model load time in smoke/compatibility output; Phase 3 Slurm templates need these estimates.

Cross-domain note: if `qwen3vl_2b_to_octomed_8b` fails tokenizer or vocabulary checks, mark it `not_recommended` in the compatibility CSV and skip dev/main runs until resolved.

## Conditions

Implement all conditions as first-class values by wrapping `src/medspec/data/visual_conditions.py`. Do not scatter ad hoc condition strings through scripts.

| Condition | Target input | Draft input | Speculation |
| --- | --- | --- | --- |
| `target_image_no_spec` | Prompt + correct image | None | Off |
| `target_noimage_no_spec` | Prompt only | None | Off |
| `draft_image_target_image` | Prompt + correct image | Prompt + correct image | Draft model |
| `draft_noimage_target_image` | Prompt + correct image | Prompt only | Draft model |
| `draft_blankimage_target_image` | Prompt + correct image | Prompt + blank image | Draft model |
| `draft_wrongimage_target_image` | Prompt + correct image | Prompt + wrong image | Draft model |
| `draft_noimage_target_noimage` | Prompt only | Prompt only | Draft model |

### Execution Tiers

Implement routing for all seven conditions in code. Execute in tiers:

**Tier 1 — minimum viable matrix (required for Phase 2 done):**

- `target_image_no_spec`
- `draft_image_target_image`
- `draft_noimage_target_image`
- `target_noimage_no_spec`
- `draft_noimage_target_noimage`

**Tier 2 — after Tier 1 passes on dev (Phase 5 Stage D):**

- `draft_wrongimage_target_image`
- `draft_blankimage_target_image`

The same 500 studies should be used across all main conditions for paired comparisons (Phase 5). Phase 2 validates on the dev subset only.

The repo-local vLLM fork contains support for text-only draft behavior with multimodal targets. Expose that through `draft_noimage_target_image` and log enough metadata (`draft_visual_context`, processor flags) to distinguish it from image-aware draft runs.

### Image Path Resolution

`conditions.py` resolves paths from `SubsetRow`:

| Input type | Source field |
| --- | --- |
| `correct_image` | `row.image_path` |
| `wrong_image` | `row.wrong_image_path` |
| `blank_image` | generated or cached blank image (see below) |
| `no_image` | no image passed to vLLM |

Populate `wrong_image_study_id` in output rows when the draft uses a wrong image.

### Blank Image Generation

Phase 1 rows may have `blank_image_path: null`. The inference layer creates blank images when needed:

1. On first use, generate a single-channel black JPEG matching the target image dimensions of the current example (or a fixed 512×512 fallback if dimensions are unavailable).
2. Cache under `outputs/_assets/blank_<width>x<height>.jpg` and reuse across runs.
3. Record the resolved path in output rows as `draft_image_path`.
4. Do not mutate Phase 1 JSONL files.

## Required Baselines

Each target model needs target-only baselines for speedup computation in Phase 4/5:

| Baseline run ID prefix | Target | Condition |
| --- | --- | --- |
| `qwen3vl_8b_main_target_image_no_spec` | `Qwen/Qwen3-VL-8B-Instruct` | `target_image_no_spec` |
| `qwen3vl_8b_main_target_noimage_no_spec` | `Qwen/Qwen3-VL-8B-Instruct` | `target_noimage_no_spec` |
| `octomed_8b_main_target_image_no_spec` | `OctoMed/OctoMed-8B` | `target_image_no_spec` |
| `octomed_8b_main_target_noimage_no_spec` | `OctoMed/OctoMed-8B` | `target_noimage_no_spec` |

Phase 2 must support these conditions in code. Running them on the full 500-study main subset is a Phase 5 activity.

## Generated Report Parsing

Output rows include `generated_report`, `generated_findings`, and `generated_impression`.

1. Always store the raw `generated_report` from vLLM.
2. Attempt to parse findings and impression with the same section logic used in `src/medspec/data/reports.py` (Markdown `**Findings:**` / `**Impression:**` headers).
3. If parsing fails, set `generated_findings` and `generated_impression` to `null` and record a warning in `validation_report.json`. Do not drop the row.
4. Phase 4 may fall back to evaluating the full `generated_report` when section parsing fails.

## Acceptance Metrics

Read acceptance metrics from vLLM outputs when the repo-local fork exposes them. Map to output fields as follows:

| Output field | vLLM source (when available) |
| --- | --- |
| `accepted_tokens` | cumulative accepted draft tokens for the request |
| `proposed_tokens` | cumulative proposed draft tokens for the request |
| `acceptance_rate` | `accepted_tokens / proposed_tokens` when `proposed_tokens > 0` |
| `mean_accepted_tokens_per_step` | per-request mean from speculative decoding stats |

Implementation notes:

- Inspect `RequestOutput` / completion metrics returned by the repo-local fork after each generation. Name the exact attribute(s) in code comments once confirmed during the Phase 2 spike.
- For non-speculative conditions, set acceptance fields to `null`.
- If metrics are unavailable for a speculative run, set fields to `null`, log a warning, and preserve the row.

## Smoke Tests

Before dev-subset inference, `scripts/smoke_test_pairs.py` should test each draft-target pair on 2–5 examples from the dev subset.

Smoke-test checks:

- Target model loads in repo-local vLLM.
- Draft model loads when speculation is enabled.
- Tokenizer compatibility is recorded.
- Vocabulary-size compatibility is recorded.
- Target multimodal processor accepts correct images.
- Draft multimodal processor accepts correct images when required.
- Draft can run text-only when required.
- Blank-image inputs are accepted when required.
- Wrong-image inputs are accepted when required.
- One baseline output is generated.
- One speculative output is generated.
- Peak GPU memory and model load time are recorded.
- Acceptance metrics are present or a clear warning is recorded.
- Output schema validation passes.

Output:

```text
results/compatibility/model_pair_compatibility.csv
```

Suggested columns:

- `draft_model`
- `target_model`
- `condition`
- `tokenizer_compatible`
- `vocab_compatible`
- `target_multimodal`
- `draft_multimodal`
- `target_loads`
- `draft_loads`
- `speculation_enabled`
- `peak_gpu_memory_mb`
- `model_load_time_s`
- `smoke_generation_ok`
- `acceptance_metrics_available`
- `recommended_status`
- `failure_stage`
- `notes`

`compatibility.py` provides library functions; `smoke_test_pairs.py` orchestrates checks and writes the CSV.

## Sampling Defaults

Use deterministic generation:

- `temperature=0`
- `top_p=1.0`
- `max_tokens=256`
- Stop sequences only if needed to prevent chatter.
- Fixed prompt template version: `prompt_id=report_generation_v1`, `prompt_version=v1`.
- Fixed model revision or checkpoint path.

Prompt variant for missing clinical indication: use `Clinical indication: Not provided.` via `build_report_prompt()`. Do not build alternate prompt variants in Phase 2.

Run defaults by stage:

| Stage | Subset | `repeats` | Purpose |
| --- | --- | --- | --- |
| Spike | 1–2 examples | 1 | Prove multimodal + speculative vLLM path |
| Smoke | 2–5 examples | 1 | Compatibility CSV |
| Phase 2 dev validation | dev (50–100 studies) | 1 | Schema and routing stability |
| Phase 5 main benchmark | main (500 studies) | 3 | Final timing (see `phase_5_experiments_and_analysis.md`) |

Do not run batch-size sweeps in this phase.

## Output Schema

Each generated row should include:

```json
{
  "run_id": "qwen3vl_2b_to_8b_dev_draft_image_target_image_bs1_k4_r1",
  "row_id": "s00000000_qwen3vl_2b_to_8b_draft_image_target_image_r1",
  "study_id": "s00000000",
  "subject_id": "p00000000",
  "dicom_id": "00000000-00000000-00000000-00000000-00000000",
  "repeat_index": 1,

  "subset_role": "dev",
  "model_pair": "qwen3vl_2b_to_8b",
  "target_model": "Qwen/Qwen3-VL-8B-Instruct",
  "draft_model": "Qwen/Qwen3-VL-2B-Instruct",

  "condition": "draft_image_target_image",
  "speculation_method": "draft_model",
  "draft_visual_context": "correct_image",
  "target_visual_context": "correct_image",
  "num_speculative_tokens": 4,
  "batch_size": 1,

  "prompt_id": "report_generation_v1",
  "prompt_version": "v1",
  "prompt": "...",

  "target_image_path": "/path/to/correct.jpg",
  "target_image_rel_path": "p00/p00000000/s00000000/00000000.jpg",
  "draft_image_path": "/path/to/correct.jpg",
  "draft_image_rel_path": "p00/p00000000/s00000000/00000000.jpg",
  "wrong_image_study_id": null,

  "generated_report": "...",
  "generated_findings": "...",
  "generated_impression": "...",
  "finish_reason": "...",

  "num_prompt_tokens": 0,
  "num_generated_tokens": 0,
  "num_image_tokens": null,

  "latency_total_ms": 0,
  "ttft_ms": null,
  "prefill_ms": null,
  "decode_ms": null,
  "inter_token_latency_ms": null,
  "tokens_per_second": 0.0,

  "accepted_tokens": null,
  "proposed_tokens": null,
  "acceptance_rate": null,
  "mean_accepted_tokens_per_step": null,

  "peak_gpu_memory_mb": null,
  "cuda_device_name": "NVIDIA A100",
  "is_warmup": false,
  "error": null
}
```

Field notes:

- `run_id` encodes pair, subset role, condition, batch size, spec tokens, and repeat policy. GPU type is recorded in `run_config.json` and per-row `cuda_device_name`, not hard-coded into `run_id`.
- When `repeats > 1`, write one row per study per repeat with `repeat_index` and a distinct `row_id` suffix (`_r1`, `_r2`, …).
- Set `is_warmup=true` on warmup rows; exclude warmup rows from timing summaries and Phase 4/5 aggregates.
- If an acceptance metric is unavailable, record `null` and preserve the run.

## Run-Level Metadata

Every inference output directory should contain:

```text
outputs/<run_id>/
  generations.jsonl
  run_config.json
  timing_summary.json
  stderr.log
  stdout.log
  validation_report.json
```

`run_config.json` should include:

- MedSpec git commit.
- Repo-local vLLM git commit.
- vLLM branch name.
- CUDA version.
- Python version.
- GPU type and `cuda_device_name`.
- Number of GPUs.
- Target model ID and revision.
- Draft model ID and revision.
- Tensor parallel settings.
- Speculative config.
- Sampling params.
- Prompt version.
- Dataset path.
- Dataset hash.
- Condition.
- Batch size.
- Number of repeats.
- Warmup example count.
- Full command-line invocation.

## Output Validation

`scripts/validate_inference_outputs.py` checks each run directory:

1. Required files exist (`generations.jsonl`, `run_config.json`, `timing_summary.json`, `validation_report.json`).
2. Every JSONL row has required fields and valid types.
3. Cross-field invariants hold:
   - Non-speculative conditions have `draft_model=null` and acceptance fields `null`.
   - Speculative conditions have a non-null `draft_model`.
   - `draft_visual_context` and `target_visual_context` match the condition definition.
   - Warmup rows have `is_warmup=true`.
4. Failed rows have non-null `error` and null or partial generation fields.
5. Write results to `validation_report.json` with pass/fail counts and error samples.

Run validation automatically at the end of `run_inference.py` and standalone via the CLI.

## Timing Rules

For timing quality:

- Warm up every model pair and condition with at least one generation before timed runs.
- Write warmup rows with `is_warmup=true`; exclude them from `timing_summary.json` aggregates.
- Synchronize CUDA before and after timed calls when measuring local latency.
- Record wall-clock end-to-end latency.
- Record vLLM-provided metrics when available (`ttft_ms`, `prefill_ms`, `decode_ms`).
- Use `repeats=1` during Phase 2 dev validation; use `repeats=3` for Phase 5 main timing runs.
- Report median and interquartile range in Phase 5 analysis.
- Keep raw per-example timing rows, not just aggregate summaries.

Primary reported metrics (aggregated in `timing_summary.json`):

- Median end-to-end latency.
- Median TTFT.
- Median tokens/sec.
- Median acceptance rate (speculative runs only).
- Median accepted tokens per decoding step.
- Peak GPU memory.
- Failure rate.

## Unit Tests

Add CPU-only tests under `tests/` (no GPU required):

- Condition → image path resolution for all seven conditions.
- Prompt construction from a fixture `SubsetRow`.
- Output row construction from mock vLLM responses.
- `run_config.json` serialization.
- Validation invariants in `validate_inference_outputs.py`.
- Blank image cache path logic.

## Implementation Order

1. **Spike:** one `target_image_no_spec` generation on dev with `Qwen/Qwen3-VL-8B-Instruct`.
2. **Spike:** one `draft_image_target_image` with `qwen3vl_2b_to_8b`; confirm acceptance metrics surface.
3. Implement `conditions.py`, `prompts.py`, `vllm_client.py`.
4. Implement `outputs.py`, `timing.py`, and output schema.
5. Implement `runner.py` with warmup exclusion and repeat handling.
6. Add `validate_inference_outputs.py`.
7. Add `smoke_test_pairs.py` and `compatibility.py`.
8. Run smoke tests for all three pairs → compatibility CSV.
9. Run Tier 1 minimum matrix on dev subset with `qwen3vl_2b_to_8b`, `repeats=1`.
10. Hand off to Phase 3 (Slurm) and Phase 5 (main benchmark).

## Example Commands

Smoke test all configured pairs:

```bash
python scripts/smoke_test_pairs.py \
  --subset data/medspec_mimic_dev.jsonl \
  --max-examples 5 \
  --out results/compatibility/model_pair_compatibility.csv
```

Dev baseline, general target, image condition:

```bash
python scripts/run_inference.py \
  --subset data/medspec_mimic_dev.jsonl \
  --subset-role dev \
  --target-model Qwen/Qwen3-VL-8B-Instruct \
  --condition target_image_no_spec \
  --batch-size 1 \
  --max-new-tokens 256 \
  --repeats 1 \
  --out outputs/qwen3vl_8b_dev_target_image_no_spec
```

Dev speculative image-aware draft, general pair:

```bash
python scripts/run_inference.py \
  --subset data/medspec_mimic_dev.jsonl \
  --subset-role dev \
  --target-model Qwen/Qwen3-VL-8B-Instruct \
  --draft-model Qwen/Qwen3-VL-2B-Instruct \
  --condition draft_image_target_image \
  --num-speculative-tokens 4 \
  --batch-size 1 \
  --max-new-tokens 256 \
  --repeats 1 \
  --out outputs/qwen3vl_2b_to_8b_dev_draft_image_target_image
```

Dev no-image draft, image target:

```bash
python scripts/run_inference.py \
  --subset data/medspec_mimic_dev.jsonl \
  --subset-role dev \
  --target-model Qwen/Qwen3-VL-8B-Instruct \
  --draft-model Qwen/Qwen3-VL-2B-Instruct \
  --condition draft_noimage_target_image \
  --num-speculative-tokens 4 \
  --batch-size 1 \
  --max-new-tokens 256 \
  --repeats 1 \
  --out outputs/qwen3vl_2b_to_8b_dev_draft_noimage_target_image
```

Validate a completed run:

```bash
python scripts/validate_inference_outputs.py \
  --run-dir outputs/qwen3vl_2b_to_8b_dev_draft_image_target_image
```

Full 500-study commands with `repeats=3` and all model pairs are documented in `phase_5_experiments_and_analysis.md`.

## Output Location

Phase 2 dev outputs:

```text
outputs/
  qwen3vl_8b_dev_target_image_no_spec/
    generations.jsonl
    run_config.json
    timing_summary.json
    validation_report.json
    stdout.log
    stderr.log

  qwen3vl_2b_to_8b_dev_draft_image_target_image/
    ...

results/compatibility/
  model_pair_compatibility.csv
```

Main 500-study outputs follow the same layout under `outputs/` and are produced in Phase 5.

## Done Criteria

- Spike proves multimodal baseline and speculative generation through repo-local vLLM.
- Smoke tests identify runnable target-only baselines and draft-model speculative pairs.
- Compatibility CSV includes load time and peak GPU memory for Slurm sizing.
- Every visual condition maps to explicit target and draft inputs via `conditions.py`.
- Phase 1 modules are reused; condition and prompt definitions are not duplicated.
- Every run uses `batch_size=1`.
- Every run writes `generations.jsonl`, `run_config.json`, `timing_summary.json`, and `validation_report.json`.
- Inference outputs conform to the stable JSONL schema.
- Warmup rows are flagged and excluded from timing summaries.
- Timing and acceptance fields are logged consistently enough for Phase 4 and Phase 5.
- Acceptance metrics are logged when available and explicitly set to `null` with warnings when unavailable.
- Tier 1 minimum matrix runs end-to-end on the dev subset for `qwen3vl_2b_to_8b`.
- Failed examples are logged without corrupting completed rows.
- CPU unit tests cover condition routing, output normalization, and validation.
- Cross-domain pair is smoke-tested; dev/main runs proceed only if compatibility passes.
