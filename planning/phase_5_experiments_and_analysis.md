# Phase 5: Experiments And Analysis

## Goal

Run a compact, paper-ready experiment matrix that answers whether visual context changes draft-target agreement and whether any speculative decoding speedup preserves clinical report quality.

## Experimental Questions

The main comparisons are:

- Does an image-aware draft improve acceptance compared with a no-image draft when the target sees the image?
- Are no-image speedups clinically meaningful or mostly language-prior acceleration?
- Does a general draft accelerate a medical target as well as a general target?
- Which conditions produce quality-retained speedup?

## Model-Pair Order

All inference runs through vLLM. Use the smaller model as draft and the larger model as target.

| Domain | Role | Model ID |
| --- | --- | --- |
| General | Draft (2B) | `Qwen/Qwen3-VL-2B-Instruct` |
| General | Target (8B) | `Qwen/Qwen3-VL-8B-Instruct` |
| Medical | Draft (4B) | `OctoMed/OctoMed-4B` |
| Medical | Target (8B) | `OctoMed/OctoMed-8B` |

Run model pairs in this order:

1. `qwen3vl_2b_to_8b`: `Qwen/Qwen3-VL-2B-Instruct` draft → `Qwen/Qwen3-VL-8B-Instruct` target.
2. `qwen3vl_2b_to_octomed_8b`: `Qwen/Qwen3-VL-2B-Instruct` draft → `OctoMed/OctoMed-8B` target, if tokenizer and vLLM compatibility allow.
3. `octomed_4b_to_8b`: `OctoMed/OctoMed-4B` draft → `OctoMed/OctoMed-8B` target, only after the first two are stable.
4. N-gram or draft-free speculation fallback if draft-model compatibility blocks the medical target.

Compatibility failures should be reported as results, not hidden.

## Minimum Viable Matrix

Run this first on the development subset:

| Condition | Batch size | Spec tokens | Purpose |
| --- | --- | --- | --- |
| `target_image_no_spec` | 1 | 0 | Grounded quality and latency baseline. |
| `draft_image_target_image` | 1 | 4 | Main grounded speculation condition. |
| `draft_noimage_target_image` | 1 | 4 | Tests whether draft needs visual context. |
| `target_noimage_no_spec` | 1 | 0 | Language-prior baseline. |
| `draft_noimage_target_noimage` | 1 | 4 | No-image speculation control. |

Add only after the minimum matrix works:

| Condition | Batch size | Spec tokens | Purpose |
| --- | --- | --- | --- |
| `draft_wrongimage_target_image` | 1 | 4 | Visual mismatch stress test. |
| `draft_blankimage_target_image` | 1 | 4 | Separates image-token mechanics from image content. |
| Main conditions | 1 | 8 | Speculation depth ablation. |
| Main conditions | 4 | 4 | Batch-size sensitivity. |

## Run Stages

### Stage A: Development Smoke

Subset: 5 studies.

Purpose:

- Validate model loading.
- Validate prompt and image routing.
- Verify generated text is parseable.
- Verify timing and acceptance fields are populated.

Do not proceed until this stage works or has a documented fallback.

### Stage B: Development Benchmark

Subset: 50-100 studies.

Purpose:

- Stabilize schemas.
- Inspect output quality manually.
- Estimate runtime and memory requirements.
- Tune Slurm resources.

### Stage C: Main Benchmark

Subset: 500 studies (`data/medspec_mimic_main_500.jsonl`).

Purpose:

- Produce main latency, acceptance, and quality results.
- Generate paper figures and tables.

Settings:

- `batch_size=1`
- `num_speculative_tokens=4`
- `max_new_tokens=256`
- `repeats=3` for timing runs (one JSONL row per study per repeat; aggregate medians in analysis)
- `temperature=0`, `top_p=1.0`
- Exclude warmup rows (`is_warmup=true`) from timing aggregates
- Preferred GPU: `a100` for stable timing; record `cuda_device_name` in every row

Run ID pattern:

```text
<pair_or_baseline>_main_<condition>_bs1_k4
```

Example: `qwen3vl_2b_to_8b_main_draft_image_target_image_bs1_k4`

GPU type is recorded in `run_config.json`, not embedded in `run_id`.

### Stage D: Optional Extensions

Run only after the main benchmark is complete:

- Wrong-image and blank-image controls.
- Batch size 4 or 8.
- Speculative tokens 8.
- Medical-to-medical model pair.
- Additional quality metrics.

## Full Main-Benchmark Run Matrix

Run every row on the frozen 500-study main subset. Submit via Phase 3 Slurm templates once Stage B completes.

### Required Target-Only Baselines

These separate target-model behavior from speculative-decoding effects. Speedup in Phase 4 is computed against the matching baseline (same target model, visual context, GPU, batch size, and sampling settings).

| Run ID prefix | Target | Condition |
| --- | --- | --- |
| `qwen3vl_8b_main_target_image_no_spec` | `Qwen/Qwen3-VL-8B-Instruct` | `target_image_no_spec` |
| `qwen3vl_8b_main_target_noimage_no_spec` | `Qwen/Qwen3-VL-8B-Instruct` | `target_noimage_no_spec` |
| `octomed_8b_main_target_image_no_spec` | `OctoMed/OctoMed-8B` | `target_image_no_spec` |
| `octomed_8b_main_target_noimage_no_spec` | `OctoMed/OctoMed-8B` | `target_noimage_no_spec` |

### Speculative Runs by Model Pair

**Pair 1: `qwen3vl_2b_to_8b`** (run first; required for minimum deliverable)

| Condition | Priority |
| --- | --- |
| `draft_image_target_image` | Required |
| `draft_noimage_target_image` | Required |
| `draft_noimage_target_noimage` | Required (baseline: `target_noimage_no_spec`) |
| `draft_wrongimage_target_image` | Stage D |
| `draft_blankimage_target_image` | Stage D |

**Pair 2: `qwen3vl_2b_to_octomed_8b`** (only if compatibility CSV marks pair as recommended)

| Condition | Priority |
| --- | --- |
| `draft_noimage_target_image` | Required cross-domain test |
| `draft_image_target_image` | If load succeeds |

**Pair 3: `octomed_4b_to_8b`** (after Pair 1 is stable)

| Condition | Priority |
| --- | --- |
| `draft_image_target_image` | Required |
| `draft_noimage_target_image` | Required |
| `draft_noimage_target_noimage` | Required |
| `draft_wrongimage_target_image` | Stage D |
| `draft_blankimage_target_image` | Stage D |

### Compute Budget (Planning Estimate)

Approximate generation count for Stage C core matrix (Tier 1 only, no Stage D):

- 4 baselines × 500 studies × 3 repeats = 6,000 generations
- Pair 1: 3 speculative conditions × 500 × 3 = 4,500
- Pair 3: 3 speculative conditions × 500 × 3 = 4,500 (if run)
- Pair 2: 1–2 conditions × 500 × 3 = 1,500–3,000 (if compatible)

Total Tier 1 main benchmark: roughly 16,000–18,000 generations before evaluation. Stage D and additional pairs increase this substantially. Use Stage B dev runs to estimate wall-clock time per study before launching the full grid.

## Main-Benchmark Example Commands

All commands use `--subset data/medspec_mimic_main_500.jsonl`, `--subset-role main`, `--batch-size 1`, `--max-new-tokens 256`, and `--repeats 3`. Launch through `scripts/slurm/submit_inference.sbatch` in production.

General target baseline, image condition:

```bash
python scripts/run_inference.py \
  --subset data/medspec_mimic_main_500.jsonl \
  --subset-role main \
  --target-model Qwen/Qwen3-VL-8B-Instruct \
  --condition target_image_no_spec \
  --batch-size 1 \
  --max-new-tokens 256 \
  --repeats 3 \
  --out outputs/qwen3vl_8b_main_target_image_no_spec
```

General target baseline, no-image condition:

```bash
python scripts/run_inference.py \
  --subset data/medspec_mimic_main_500.jsonl \
  --subset-role main \
  --target-model Qwen/Qwen3-VL-8B-Instruct \
  --condition target_noimage_no_spec \
  --batch-size 1 \
  --max-new-tokens 256 \
  --repeats 3 \
  --out outputs/qwen3vl_8b_main_target_noimage_no_spec
```

Medical target baselines:

```bash
python scripts/run_inference.py \
  --subset data/medspec_mimic_main_500.jsonl \
  --subset-role main \
  --target-model OctoMed/OctoMed-8B \
  --condition target_image_no_spec \
  --batch-size 1 \
  --max-new-tokens 256 \
  --repeats 3 \
  --out outputs/octomed_8b_main_target_image_no_spec

python scripts/run_inference.py \
  --subset data/medspec_mimic_main_500.jsonl \
  --subset-role main \
  --target-model OctoMed/OctoMed-8B \
  --condition target_noimage_no_spec \
  --batch-size 1 \
  --max-new-tokens 256 \
  --repeats 3 \
  --out outputs/octomed_8b_main_target_noimage_no_spec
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
  --max-new-tokens 256 \
  --repeats 3 \
  --out outputs/qwen3vl_2b_to_8b_main_draft_image_target_image
```

Speculative no-image draft, image target, general pair:

```bash
python scripts/run_inference.py \
  --subset data/medspec_mimic_main_500.jsonl \
  --subset-role main \
  --target-model Qwen/Qwen3-VL-8B-Instruct \
  --draft-model Qwen/Qwen3-VL-2B-Instruct \
  --condition draft_noimage_target_image \
  --num-speculative-tokens 4 \
  --batch-size 1 \
  --max-new-tokens 256 \
  --repeats 3 \
  --out outputs/qwen3vl_2b_to_8b_main_draft_noimage_target_image
```

Speculative no-image draft and target, general pair:

```bash
python scripts/run_inference.py \
  --subset data/medspec_mimic_main_500.jsonl \
  --subset-role main \
  --target-model Qwen/Qwen3-VL-8B-Instruct \
  --draft-model Qwen/Qwen3-VL-2B-Instruct \
  --condition draft_noimage_target_noimage \
  --num-speculative-tokens 4 \
  --batch-size 1 \
  --max-new-tokens 256 \
  --repeats 3 \
  --out outputs/qwen3vl_2b_to_8b_main_draft_noimage_target_noimage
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
  --max-new-tokens 256 \
  --repeats 3 \
  --out outputs/octomed_4b_to_8b_main_draft_image_target_image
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
  --max-new-tokens 256 \
  --repeats 3 \
  --out outputs/qwen3vl_2b_to_octomed_8b_main_draft_noimage_target_image
```

Stage D wrong-image and blank-image commands follow the same pattern with `--condition draft_wrongimage_target_image` or `--condition draft_blankimage_target_image`.

## Stop-Go Gates

Do not launch Stage C until:

- Phase 2 Tier 1 minimum matrix passes on the dev subset.
- Phase 3 Slurm smoke test completes on the cluster.
- Phase 4 evaluation code consumes at least one dev inference output.
- Stage B provides per-study runtime and peak GPU memory estimates.

Do not launch Stage D until Stage C evaluation metrics are merged and at least one main figure can be generated.

## Required Figures

Figure 1: benchmark schematic.

Show correct image, no image, wrong image, and blank image routed into draft and target paths, with outputs feeding latency, acceptance, and quality metrics.

Figure 2: acceptance by visual condition.

Compare `draft_image_target_image`, `draft_noimage_target_image`, and optional mismatch controls.

Figure 3: quality-retained speedup.

Show speedup bars and mark whether the condition preserves clinical-label quality.

Figure 4: quality vs latency.

Plot clinical quality metric against latency or throughput for each condition.

Figure 5: qualitative examples.

Show reference report, image-target output, no-image output, and mismatch-condition output for selected studies.

## Required Tables

Table 1: model-pair compatibility.

Columns:

- Draft model.
- Target model.
- Tokenizer or vocabulary compatibility.
- vLLM load status.
- Multimodal support status.
- Use in paper.
- Notes.

Table 2: main benchmark results.

Columns:

- Model pair.
- Condition.
- GPU.
- Batch size.
- Spec tokens.
- Median latency.
- Tokens per second.
- Acceptance rate.
- Speedup.
- CheXbert or CheXpert F1.
- Quality-retained speedup.

Table 3: error analysis.

Columns:

- Condition.
- Missed findings.
- False positives.
- Generic output rate.
- Refusal or hedging rate.
- Example study IDs.

## Analysis Modules

Reusable code belongs under `src/medspec/analysis/`:

```text
src/medspec/analysis/
  aggregate.py
  figures.py
  tables.py
  examples.py
  statistics.py
```

The user-facing CLI should be:

```text
scripts/make_figures.py
```

## Example Analysis Command

```bash
python scripts/make_figures.py \
  --results results/merged_metrics.csv \
  --out results/paper_assets \
  --baseline-condition target_image_no_spec
```

## Interpretation Rules

Frame outcomes carefully:

- Faster and quality-preserving: useful grounded acceleration.
- Faster but clinically degraded: not a valid deployment speedup.
- Faster only in no-image controls: evidence of language-prior acceleration, not grounded acceleration.
- Lower acceptance for general-to-medical than general-to-general: evidence that domain specialization changes target token distribution.
- Compatibility failure: practical deployment constraint and valid finding for the benchmark.

## Done Criteria

- Minimum viable matrix runs on the development subset.
- Main benchmark runs for at least one model pair.
- Results include latency, acceptance, and clinical quality.
- Figures and tables can be regenerated from saved outputs.
- Paper claims are supported by paired comparisons and confidence intervals where possible.
