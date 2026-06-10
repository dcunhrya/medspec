# Phase 2: vLLM Inference

## Goal

Implement MedSpec inference wrappers that run baseline and speculative decoding conditions through the repo-local `vllm/` fork, while logging generated reports, latency, throughput, GPU memory, and draft-token acceptance metrics.

MedSpec should not reimplement speculative decoding. It should prepare prompts and visual inputs, call vLLM, and normalize outputs into stable benchmark schemas.

All benchmark inference must run through the repo-local vLLM Python API. Hugging Face model IDs are passed as vLLM model identifiers. Do not use `transformers.generate()` or other Hugging Face-only inference paths for benchmark results.

The first full benchmark should run on the frozen 500-study subset generated in Phase 1.

All primary experiments should use `batch_size=1`. Do not include batch-size sweeps in this phase.

## Core Experimental Question

This phase should make it possible to test:

- Whether speculative decoding accelerates medical VLM report generation.
- Whether draft-model visual context improves draft-target agreement.
- Whether text-only draft models can still provide useful speculation for multimodal targets.
- Whether incorrect or blank visual context harms acceptance rate, latency, or output quality.
- Whether general-domain and medical-domain draft-target pairs behave differently.

## Planned Model Pairs

Use the smaller model as draft and the larger model as target within each domain.

| Domain | Role | Model ID |
| --- | --- | --- |
| General | Draft | `Qwen/Qwen3-VL-2B-Instruct` |
| General | Target | `Qwen/Qwen3-VL-8B-Instruct` |
| Medical | Draft | `OctoMed/OctoMed-4B` |
| Medical | Target | `OctoMed/OctoMed-8B` |

Run these draft-target pairs:

| `model_pair` ID | Draft | Target | Priority |
| --- | --- | --- | --- |
| `qwen3vl_2b_to_8b` | `Qwen/Qwen3-VL-2B-Instruct` | `Qwen/Qwen3-VL-8B-Instruct` | Required general baseline |
| `octomed_4b_to_8b` | `OctoMed/OctoMed-4B` | `OctoMed/OctoMed-8B` | Required medical pair |
| `qwen3vl_2b_to_octomed_8b` | `Qwen/Qwen3-VL-2B-Instruct` | `OctoMed/OctoMed-8B` | Required cross-domain draft pair |

OctoMed is assumed to be fine-tuned from Qwen3 and to share the same tokenizer and vocabulary. The pipeline should still record tokenizer and vocabulary metadata for reproducibility, but this phase should not include n-gram speculation as a fallback or comparison condition.

## Planned Modules

Reusable code belongs under `src/medspec/inference/`:

```text
src/medspec/inference/
  conditions.py
  prompts.py
  runner.py
  vllm_client.py
  logging.py
  timing.py
  model_pairs.py
  outputs.py
  compatibility.py
```

The user-facing CLIs should be:

```text
scripts/smoke_test_pairs.py
scripts/run_inference.py
scripts/validate_inference_outputs.py
```

Recommended responsibilities:

- `conditions.py`: define visual/speculative conditions.
- `prompts.py`: build prompt strings from Phase 1 JSONL rows.
- `model_pairs.py`: define target/draft model pair configs.
- `vllm_client.py`: construct vLLM engines and sampling/speculation configs.
- `runner.py`: execute inference over JSONL subsets.
- `timing.py`: measure wall-clock, TTFT, decode, throughput, and memory.
- `logging.py`: write structured logs and warnings.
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

## Conditions

Implement conditions as first-class enum-like values rather than ad hoc strings scattered through scripts.

| Condition | Target input | Draft input | Speculation |
| --- | --- | --- | --- |
| `target_image_no_spec` | Prompt + correct image | None | Off |
| `target_noimage_no_spec` | Prompt only | None | Off |
| `draft_image_target_image` | Prompt + correct image | Prompt + correct image | Draft model |
| `draft_noimage_target_image` | Prompt + correct image | Prompt only | Draft model |
| `draft_blankimage_target_image` | Prompt + correct image | Prompt + blank image | Draft model |
| `draft_wrongimage_target_image` | Prompt + correct image | Prompt + wrong image | Draft model |
| `draft_noimage_target_noimage` | Prompt only | Prompt only | Draft model |

The same 500 studies should be used across all conditions for paired comparisons.

The repo-local vLLM fork contains support for text-only draft behavior with multimodal targets. MedSpec should expose that behavior through the `draft_noimage_target_image` condition and log enough metadata to distinguish it from image-aware draft runs.

## Required Baselines

Each target model should have target-only baselines:

| Baseline | Target | Visual Context |
| --- | --- | --- |
| `qwen3vl_8b_image_no_spec` | `Qwen/Qwen3-VL-8B-Instruct` | Correct image |
| `qwen3vl_8b_noimage_no_spec` | `Qwen/Qwen3-VL-8B-Instruct` | No image |
| `octomed_8b_image_no_spec` | `OctoMed/OctoMed-8B` | Correct image |
| `octomed_8b_noimage_no_spec` | `OctoMed/OctoMed-8B` | No image |

These baselines are required to separate target-model behavior from speculative-decoding behavior.

## Smoke Tests

Before full inference, `scripts/smoke_test_pairs.py` should test each draft-target pair on a very small subset, ideally 2-5 examples.

Smoke-test checks:

- Target model loads in repo-local vLLM.
- Draft model loads in repo-local vLLM when speculation is enabled.
- Tokenizer compatibility is recorded.
- Vocabulary-size compatibility is recorded.
- Target multimodal processor accepts correct images.
- Draft multimodal processor accepts correct images when required.
- Draft can run text-only when required.
- Blank-image inputs are accepted when required.
- Wrong-image inputs are accepted when required.
- One baseline output is generated.
- One speculative output is generated.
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
- `smoke_generation_ok`
- `acceptance_metrics_available`
- `recommended_status`
- `failure_stage`
- `notes`

## Sampling Defaults

Use deterministic generation for the primary benchmark:

- `temperature=0`
- `top_p=1.0`
- `max_tokens=192` or `256`
- Stop sequences only if needed to prevent chatter.
- Fixed prompt template version.
- Fixed model revision or checkpoint path.

Primary benchmark defaults:

- `batch_size=1`
- `num_speculative_tokens=4`
- `repeats=3` for final timing runs.

Do not run batch-size sweeps in this phase. All main experiments should use batch size 1 to keep latency, acceptance-rate, and visual-condition comparisons clean.

## Output Schema

Each generated row should include:

```json
{
  "run_id": "qwen3vl_2b_to_8b_main_draft_image_target_image_a100_bs1_k4",
  "row_id": "s00000000_qwen3vl_2b_to_8b_draft_image_target_image",
  "study_id": "s00000000",
  "subject_id": "p00000000",
  "dicom_id": "00000000-00000000-00000000-00000000-00000000",

  "subset_role": "main",
  "model_pair": "qwen3vl_2b_to_8b",
  "target_model": "Qwen/Qwen3-VL-8B-Instruct",
  "draft_model": "Qwen/Qwen3-VL-2B-Instruct",

  "condition": "draft_image_target_image",
  "speculation_method": "draft_model",
  "draft_visual_context": "correct_image|no_image|wrong_image|blank_image|none",
  "target_visual_context": "correct_image|no_image",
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
  "error": null
}
```

If an acceptance metric is unavailable from vLLM for a given path, record `null` and preserve the run instead of silently dropping it.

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
- GPU type.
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
- Full command-line invocation.

## Timing Rules

For timing quality:

- Warm up every model pair and condition before measurement.
- Synchronize CUDA before and after timed calls when measuring local latency.
- Record wall-clock end-to-end latency.
- Record vLLM-provided metrics when available.
- Run at least three repeats for final timing conditions.
- Report median and interquartile range in analysis.
- Separate prefill-heavy effects from decode-heavy effects whenever possible.
- Keep raw per-example timing rows, not just aggregate summaries.

Primary reported metrics:

- Median end-to-end latency.
- Median TTFT.
- Median tokens/sec.
- Median acceptance rate.
- Median accepted tokens per decoding step.
- Peak GPU memory.
- Failure rate.

## Example Commands

Smoke test all configured pairs:

```bash
python scripts/smoke_test_pairs.py \
  --subset data/medspec_mimic_dev.jsonl \
  --max-examples 5 \
  --out results/compatibility/model_pair_compatibility.csv
```

Baseline general target, image condition, no speculation:

```bash
python scripts/run_inference.py \
  --subset data/medspec_mimic_main_500.jsonl \
  --subset-role main \
  --target-model Qwen/Qwen3-VL-8B-Instruct \
  --condition target_image_no_spec \
  --batch-size 1 \
  --max-new-tokens 192 \
  --repeats 3 \
  --out outputs/qwen3vl_8b_main_target_image_no_spec
```

Baseline medical target, image condition, no speculation:

```bash
python scripts/run_inference.py \
  --subset data/medspec_mimic_main_500.jsonl \
  --subset-role main \
  --target-model OctoMed/OctoMed-8B \
  --condition target_image_no_spec \
  --batch-size 1 \
  --max-new-tokens 192 \
  --repeats 3 \
  --out outputs/octomed_8b_main_target_image_no_spec
```

Speculative image-aware draft, general pair:

```bash
python scripts/run_inference.py \
  --subset data/medspec_mimic_main_500.jsonl \
  --subset-role main \
  --target-model Qwen/Qwen3-VL-8B-Instruct \
  --draft-model Qwen/Qwen3-VL-2B-Instruct \
  --condition draft_image_target_image \
  --num-speculative-tokens 4 \
  --batch-size 1 \
  --max-new-tokens 192 \
  --repeats 3 \
  --out outputs/qwen3vl_2b_to_8b_main_draft_image_target_image
```

Speculative image-aware draft, medical pair:

```bash
python scripts/run_inference.py \
  --subset data/medspec_mimic_main_500.jsonl \
  --subset-role main \
  --target-model OctoMed/OctoMed-8B \
  --draft-model OctoMed/OctoMed-4B \
  --condition draft_image_target_image \
  --num-speculative-tokens 4 \
  --batch-size 1 \
  --max-new-tokens 192 \
  --repeats 3 \
  --out outputs/octomed_4b_to_8b_main_draft_image_target_image
```

Speculative no-image draft, image target:

```bash
python scripts/run_inference.py \
  --subset data/medspec_mimic_main_500.jsonl \
  --subset-role main \
  --target-model Qwen/Qwen3-VL-8B-Instruct \
  --draft-model Qwen/Qwen3-VL-2B-Instruct \
  --condition draft_noimage_target_image \
  --num-speculative-tokens 4 \
  --batch-size 1 \
  --max-new-tokens 192 \
  --repeats 3 \
  --out outputs/qwen3vl_2b_to_8b_main_draft_noimage_target_image
```

Speculative wrong-image draft, image target:

```bash
python scripts/run_inference.py \
  --subset data/medspec_mimic_main_500.jsonl \
  --subset-role main \
  --target-model Qwen/Qwen3-VL-8B-Instruct \
  --draft-model Qwen/Qwen3-VL-2B-Instruct \
  --condition draft_wrongimage_target_image \
  --num-speculative-tokens 4 \
  --batch-size 1 \
  --max-new-tokens 192 \
  --repeats 3 \
  --out outputs/qwen3vl_2b_to_8b_main_draft_wrongimage_target_image
```

Speculative cross-domain draft, medical target:

```bash
python scripts/run_inference.py \
  --subset data/medspec_mimic_main_500.jsonl \
  --subset-role main \
  --target-model OctoMed/OctoMed-8B \
  --draft-model Qwen/Qwen3-VL-2B-Instruct \
  --condition draft_noimage_target_image \
  --num-speculative-tokens 4 \
  --batch-size 1 \
  --max-new-tokens 192 \
  --repeats 3 \
  --out outputs/qwen3vl_2b_to_octomed_8b_main_draft_noimage_target_image
```

## Output Location

At the end of this phase, all inference outputs should be saved under the project-level `outputs/` folder.

Expected structure:

```text
outputs/
  qwen3vl_8b_main_target_image_no_spec/
    generations.jsonl
    run_config.json
    timing_summary.json
    validation_report.json
    stdout.log
    stderr.log

  qwen3vl_2b_to_8b_main_draft_image_target_image/
    generations.jsonl
    run_config.json
    timing_summary.json
    validation_report.json
    stdout.log
    stderr.log
```

Compatibility results should be saved under:

```text
results/compatibility/
  model_pair_compatibility.csv
```

The generated `outputs/` and `results/compatibility/` folders should be downloadable from the working environment after the scripts complete.

## Done Criteria

- Smoke tests identify runnable target-only baselines and draft-model speculative pairs.
- Every visual condition maps to explicit target and draft inputs.
- Every run uses `batch_size=1`.
- Every run writes `generations.jsonl`, `run_config.json`, `timing_summary.json`, and `validation_report.json`.
- Inference outputs conform to a stable JSONL schema.
- Timing and acceptance fields are logged consistently enough for Phase 4 and Phase 5.
- Acceptance metrics are logged when available and explicitly set to `null` with warnings when unavailable.
- The same frozen 500 studies are used across all main conditions.
- Target-only image and no-image baselines exist for every target model.
- General, medical, and cross-domain draft-target model pairs are tested on the development subset before the full main run.
- Full main-run outputs are saved under `outputs/` and are ready to download or transfer.
