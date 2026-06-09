# Phase 2: vLLM Inference

## Goal

Implement MedSpec inference wrappers that run baseline and speculative decoding conditions through the repo-local `vllm/` fork, while logging latency, generated text, and draft-token acceptance metrics.

MedSpec should not reimplement speculative decoding. It should prepare prompts and visual inputs, call vLLM, and normalize the outputs into benchmark schemas.

All benchmark inference must run through the repo-local vLLM Python API. Hugging Face model IDs are passed as vLLM model identifiers; do not use `transformers` `generate()` or other Hugging Face-only inference paths.

## Planned Model Pairs

Use the smaller model as draft and the larger model as target within each domain.

| Domain | Role | Model ID |
| --- | --- | --- |
| General | Draft (2B) | `Qwen/Qwen3-VL-2B-Instruct` |
| General | Target (8B) | `Qwen/Qwen3-VL-8B-Instruct` |
| Medical | Draft (4B) | `OctoMed/OctoMed-4B` |
| Medical | Target (8B) | `OctoMed/OctoMed-8B` |

Run these draft-target pairs in order:

| `model_pair` ID | Draft | Target | Priority |
| --- | --- | --- | --- |
| `qwen3vl_2b_to_8b` | `Qwen/Qwen3-VL-2B-Instruct` | `Qwen/Qwen3-VL-8B-Instruct` | Required baseline |
| `qwen3vl_2b_to_octomed_8b` | `Qwen/Qwen3-VL-2B-Instruct` | `OctoMed/OctoMed-8B` | Required if compatible |
| `octomed_4b_to_8b` | `OctoMed/OctoMed-4B` | `OctoMed/OctoMed-8B` | Optional |

Record tokenizer and vocabulary compatibility for cross-domain pairs as experimental results.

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
```

The user-facing CLIs should be:

```text
scripts/smoke_test_pairs.py
scripts/run_inference.py
```

## vLLM Integration

Use the vLLM Python API as the default offline path:

```python
from vllm import LLM, SamplingParams
```

Target model construction should support:

- Model path or Hugging Face model ID.
- Tensor parallel size if needed.
- Maximum model length.
- Multimodal processor options.
- `speculative_config` for draft-model or n-gram speculation.

Speculative config should be generated from explicit MedSpec arguments:

```json
{
  "method": "draft_model",
  "model": "<draft_model>",
  "num_speculative_tokens": 4
}
```

For fallback runs, support n-gram speculation if vLLM supports it for the target:

```json
{
  "method": "ngram",
  "num_speculative_tokens": 4,
  "prompt_lookup_max": 4
}
```

## Conditions

Implement conditions as first-class enum-like values rather than ad hoc strings scattered through scripts.

| Condition | Target input | Draft input | Speculation |
| --- | --- | --- | --- |
| `target_image_no_spec` | Prompt + correct image | None | Off |
| `draft_image_target_image` | Prompt + correct image | Prompt + correct image | Draft model |
| `draft_noimage_target_image` | Prompt + correct image | Prompt only | Draft model |
| `target_noimage_no_spec` | Prompt only | None | Off |
| `draft_noimage_target_noimage` | Prompt only | Prompt only | Draft model |
| `draft_blankimage_target_image` | Prompt + correct image | Prompt + blank image | Draft model |

The repo-local vLLM fork contains support for text-only draft behavior with multimodal targets. MedSpec should expose that behavior through the `draft_noimage_target_image` condition and log enough metadata to distinguish it from image-aware draft runs.

## Smoke Tests

Before full inference, `scripts/smoke_test_pairs.py` should test each draft-target pair on a very small subset.

Smoke-test checks:

- Target loads in vLLM.
- Draft loads in vLLM when speculation is enabled.
- Tokenizer and vocabulary compatibility are acceptable for draft-model speculation.
- Multimodal processor handles the selected image inputs.
- One baseline output is generated.
- One speculative output is generated.
- Acceptance metrics are present or a clear warning is recorded.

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
- `vllm_loads`
- `smoke_generation_ok`
- `acceptance_metrics_available`
- `recommended_status`
- `notes`

## Sampling Defaults

Use deterministic generation for the benchmark:

- `temperature=0`
- `max_tokens=256`
- Stop sequences only if they are needed to prevent chatter.

Keep the first full benchmark at:

- `batch_size=1`
- `num_speculative_tokens=4`

Then add:

- `batch_size=4`
- `num_speculative_tokens=8`

## Output Schema

Each generated row should include:

```json
{
  "run_id": "qwen3vl_2b_to_8b_dev_draft_image_target_image_a100_bs1_k4",
  "study_id": "s00000000",
  "model_pair": "qwen3vl_2b_to_8b",
  "target_model": "Qwen/Qwen3-VL-8B-Instruct",
  "draft_model": "Qwen/Qwen3-VL-2B-Instruct",
  "condition": "draft_image_target_image",
  "draft_visual_context": "correct_image|no_image|wrong_image|blank_image|none",
  "target_visual_context": "correct_image|no_image",
  "num_speculative_tokens": 4,
  "batch_size": 1,
  "prompt": "...",
  "generated_report": "...",
  "finish_reason": "...",
  "num_generated_tokens": 0,
  "latency_total_ms": 0,
  "ttft_ms": 0,
  "decode_ms": 0,
  "tokens_per_second": 0.0,
  "accepted_tokens": 0,
  "proposed_tokens": 0,
  "acceptance_rate": 0.0,
  "peak_gpu_memory_mb": 0,
  "error": null
}
```

If an acceptance metric is unavailable from vLLM for a given path, record `null` and preserve the run instead of silently dropping it.

## Timing Rules

For timing quality:

- Warm up every model pair and condition.
- Synchronize CUDA before and after timed calls when measuring local latency.
- Record wall-clock end-to-end latency.
- Record vLLM-provided metrics when available.
- Run at least three repeats for final timing conditions.
- Report median and interquartile range in analysis.

## Example Commands

Baseline (general target, no speculation):

```bash
python scripts/run_inference.py \
  --subset data/medspec_mimic_subset.jsonl \
  --subset-role dev \
  --target-model Qwen/Qwen3-VL-8B-Instruct \
  --condition target_image_no_spec \
  --batch-size 1 \
  --max-new-tokens 192 \
  --out outputs/dev_baseline
```

Speculative image-aware draft (general pair):

```bash
python scripts/run_inference.py \
  --subset data/medspec_mimic_subset.jsonl \
  --subset-role dev \
  --target-model Qwen/Qwen3-VL-8B-Instruct \
  --draft-model Qwen/Qwen3-VL-2B-Instruct \
  --condition draft_image_target_image \
  --num-speculative-tokens 4 \
  --batch-size 1 \
  --out outputs/dev_image_draft
```

Speculative no-image draft (general draft, medical target):

```bash
python scripts/run_inference.py \
  --subset data/medspec_mimic_subset.jsonl \
  --subset-role dev \
  --target-model OctoMed/OctoMed-8B \
  --draft-model Qwen/Qwen3-VL-2B-Instruct \
  --condition draft_noimage_target_image \
  --num-speculative-tokens 4 \
  --batch-size 1 \
  --out outputs/dev_noimage_draft
```

## Done Criteria

- Smoke tests identify at least one runnable draft-target pair or a documented fallback.
- Every visual condition maps to explicit target and draft inputs.
- Inference outputs conform to a stable JSONL schema.
- Timing and acceptance fields are logged consistently enough for Phase 4 and Phase 5.
