# Phase 3: Slurm Scripts

## Goal

Create cluster-ready launchers for data preparation, smoke tests, inference, evaluation, and figure generation. Slurm scripts should live under `scripts/`, call Python CLIs, and keep all reusable logic in `src/medspec/`.

## Script Layout

```text
scripts/
  build_mimic_subset.py
  smoke_test_pairs.py
  run_inference.py
  evaluate_chexbert.py
  evaluate_radgraph.py
  make_figures.py
  slurm/
    env.sh
    submit_smoke_test.sbatch
    submit_inference.sbatch
    submit_evaluation.sbatch
    submit_figures.sbatch
```

`scripts/slurm/env.sh` should centralize environment setup:

```bash
#!/usr/bin/env bash
set -euo pipefail

cd /pasteur/u/rdcunha/code/medspec
source .venv/bin/activate
export PYTHONPATH="/pasteur/u/rdcunha/code/medspec/src:${PYTHONPATH:-}"
```

Add module loads or CUDA-specific setup here once the working cluster environment is known.

## Base Slurm Header

Use this pattern for GPU jobs:

```bash
#!/usr/bin/env bash
#SBATCH -p pasteur
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --account=pasteur
#SBATCH -J medspec_job
#SBATCH -N 1
#SBATCH --output=./slurm_logs/medspec_job-%j-out.txt
#SBATCH --error=./slurm_logs/medspec_job-%j-err.txt

set -euo pipefail
source scripts/slurm/env.sh
```

Supported GPU values:

- `a6000`
- `h200`
- `a100`
- `l40s`

Because `#SBATCH` directives are parsed before shell variables are expanded, create separate templates or generate temporary job files when changing GPU type, job name, memory, or time.

## Submission Strategy

Use small smoke-test jobs before long inference jobs.

Recommended order:

1. CPU or short GPU subset validation.
2. vLLM regression test for multimodal speculative decoding.
3. Model-pair smoke test on 5 examples.
4. Development inference on 50-100 examples.
5. Main inference on 500-1,000 examples.
6. Evaluation jobs.
7. Figure and table generation.

## Smoke Test Job

Target file:

```text
scripts/slurm/submit_smoke_test.sbatch
```

Example body:

```bash
python scripts/smoke_test_pairs.py \
  --subset data/medspec_mimic_subset.jsonl \
  --subset-role dev \
  --n 5 \
  --target-model "${TARGET_MODEL}" \
  --draft-model "${DRAFT_MODEL}" \
  --conditions target_image_no_spec,draft_image_target_image,draft_noimage_target_image \
  --out results/compatibility
```

If environment variables are used for model paths, validate they are set at the top of the script:

```bash
: "${TARGET_MODEL:?Set TARGET_MODEL}"
: "${DRAFT_MODEL:?Set DRAFT_MODEL}"
```

Default model IDs for vLLM inference (Hugging Face IDs passed to vLLM, not `transformers` generate):

| `model_pair` | `DRAFT_MODEL` | `TARGET_MODEL` |
| --- | --- | --- |
| `qwen3vl_2b_to_8b` | `Qwen/Qwen3-VL-2B-Instruct` | `Qwen/Qwen3-VL-8B-Instruct` |
| `qwen3vl_2b_to_octomed_8b` | `Qwen/Qwen3-VL-2B-Instruct` | `OctoMed/OctoMed-8B` |
| `octomed_4b_to_8b` | `OctoMed/OctoMed-4B` | `OctoMed/OctoMed-8B` |

Example exports for the required general baseline:

```bash
export DRAFT_MODEL="Qwen/Qwen3-VL-2B-Instruct"
export TARGET_MODEL="Qwen/Qwen3-VL-8B-Instruct"
```

## Inference Job

Target file:

```text
scripts/slurm/submit_inference.sbatch
```

Example body:

```bash
python scripts/run_inference.py \
  --subset "${SUBSET_PATH}" \
  --subset-role "${SUBSET_ROLE}" \
  --target-model "${TARGET_MODEL}" \
  --draft-model "${DRAFT_MODEL:-}" \
  --condition "${CONDITION}" \
  --num-speculative-tokens "${NUM_SPECULATIVE_TOKENS}" \
  --batch-size "${BATCH_SIZE}" \
  --max-new-tokens "${MAX_NEW_TOKENS}" \
  --run-id "${RUN_ID}" \
  --out "outputs/${RUN_ID}"
```

Required variables:

- `SUBSET_PATH`
- `SUBSET_ROLE`
- `TARGET_MODEL`
- `CONDITION`
- `NUM_SPECULATIVE_TOKENS`
- `BATCH_SIZE`
- `MAX_NEW_TOKENS` (default: `256`)
- `RUN_ID`

`DRAFT_MODEL` is required only for draft-model speculative conditions.

## Evaluation Job

Target file:

```text
scripts/slurm/submit_evaluation.sbatch
```

CheXbert/CheXpert evaluation:

```bash
python scripts/evaluate_chexbert.py \
  --pred "outputs/${RUN_ID}/generations.jsonl" \
  --refs "${SUBSET_PATH}" \
  --out "results/${RUN_ID}/chexbert_metrics.jsonl"
```

Optional RadGraph evaluation:

```bash
python scripts/evaluate_radgraph.py \
  --pred "outputs/${RUN_ID}/generations.jsonl" \
  --refs "${SUBSET_PATH}" \
  --out "results/${RUN_ID}/radgraph_metrics.jsonl"
```

## Figure Job

Target file:

```text
scripts/slurm/submit_figures.sbatch
```

Example body:

```bash
python scripts/make_figures.py \
  --results results/merged_metrics.csv \
  --out results/figures
```

Figure generation should usually be CPU-only unless a metric dependency requires GPU.

## Job Naming

Use compact names that reveal the run:

```text
ms_<pair>_<condition>_<gpu>_bs<batch>_k<spec_tokens>
```

Example:

```text
ms_qwen3vl_2b_to_8b_imgdraft_a100_bs1_k4
```

Use the same value as `RUN_ID` where possible.

## GPU Defaults

Suggested defaults for planning:

| GPU | Use | Notes |
| --- | --- | --- |
| `a6000` | Development and small model-pair smoke tests | Good first target when available. |
| `l40s` | Development or medium inference | Good alternative to `a6000`. |
| `a100` | Main benchmark runs | Strong default for stable timing. |
| `h200` | Large model pairs or throughput sweeps | Reserve for models that need more memory. |

## Done Criteria

- Slurm templates cover smoke tests, inference, evaluation, and figures.
- Every job writes logs to `slurm_logs/`.
- GPU type, condition, batch size, and speculative-token count are reflected in job names or run IDs.
- Scripts call `src/medspec/` functionality rather than embedding benchmark logic in shell.
