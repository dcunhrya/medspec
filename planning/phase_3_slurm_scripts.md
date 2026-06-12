# Phase 3: Slurm Scripts

## Goal

Create cluster-ready Slurm launchers for the working MedSpec Phase 0-2 data and inference stack.

Phase 3 is now an integration phase, not a greenfield implementation phase. Phase 0-2 already provide the MIMIC subset builders, subset validators, vLLM inference runner, compatibility smoke tests, inference-output validation, and a small number of ad hoc Slurm jobs. This phase should standardize those pieces into reproducible cluster workflows.

The Slurm scripts should:

- Live under `scripts/slurm/`.
- Source the existing `scripts/slurm/env.sh`.
- Call Python CLIs under `scripts/`.
- Keep all reusable benchmark logic in `src/medspec/`.
- Write stdout and stderr under `slurm_logs/`.
- Write inference artifacts under `outputs/`.
- Write derived analysis artifacts under `results/`.
- Avoid printing protected report text, full prompts, reference reports, or generated reports to Slurm logs.

## Current Phase 0-2 Baseline

Composer 2.5 should implement Phase 3 against the repository as it exists now.

Existing reusable code:

```text
src/medspec/data/
  mimic.py
  prompt.py
  reports.py
  schema.py
  validation.py
  visual_conditions.py

src/medspec/inference/
  compatibility.py
  conditions.py
  env.py
  logging.py
  model_pairs.py
  outputs.py
  prompts.py
  runner.py
  schema.py
  timing.py
  validation.py
  vllm_client.py
```

Existing user-facing CLIs:

```text
scripts/build_mimic_subset.py
scripts/validate_mimic_subset.py
scripts/smoke_test_pairs.py
scripts/run_inference.py
scripts/validate_inference_outputs.py
scripts/run_tier1_dev_matrix.py
```

Existing Phase 0/2 Slurm files:

```text
scripts/slurm/env.sh
scripts/slurm/submit_vllm_regression.sbatch
scripts/slurm/submit_smoke_test_pairs_a6000.sbatch
scripts/slurm/submit_phase2_qwen3vl_tier1_a6000.sbatch
```

Existing standard inference output directory shape:

```text
outputs/<run_id>/
  generations.jsonl
  run_config.json
  timing_summary.json
  validation_report.json
  warnings.jsonl        # optional
  stdout.log            # optional
  stderr.log            # optional
```

Existing data artifacts may already be present:

```text
data/medspec_mimic_dev.jsonl
data/medspec_mimic_main_500.jsonl
data/medspec_mimic_audit.jsonl
```

Do not assume these files are always present on a fresh checkout or a new cluster working directory. Slurm jobs should check required inputs and fail with clear errors.

## Design Principles

- Use Slurm only as an execution layer.
- Keep reusable logic in `src/medspec/`.
- Keep user-facing Python entry points in `scripts/`.
- Keep job-specific configuration in CSV files, JSON files, or environment variables.
- Use fixed `batch_size=1` for all benchmark inference runs.
- Use job arrays for repeated condition/model-pair runs.
- Use one GPU per inference job unless tensor parallelism is explicitly required.
- Use run IDs and job names that encode model pair, condition, GPU, batch size, and speculative-token count.
- Do not duplicate benchmark condition logic in shell.
- Do not duplicate vLLM speculative decoding logic in MedSpec or shell scripts.
- Do not print full prompts, reference reports, generated reports, or raw MIMIC report text to Slurm logs.
- Save enough run metadata to reproduce model, dataset, condition, hardware, vLLM arguments, sampling settings, and cache locations.

## Implementation Strategy

Implement Phase 3 in this order:

1. Extend existing Slurm environment support.
2. Add `scripts/slurm/log_env.sh`.
3. Add safe Python helpers for reading run-matrix CSV rows and launching inference.
4. Add missing resume/skip-existing support to `scripts/run_inference.py` and `src/medspec/inference/runner.py`, or remove those flags from templates until implemented.
5. Add standardized subset build and subset validation sbatch files.
6. Add standardized smoke-test sbatch files using the current `smoke_test_pairs.py` interface.
7. Add single-run and array inference sbatch files.
8. Add post-inference output validation to inference jobs.
9. Add config CSV examples for dev and main run matrices.
10. Leave CheXbert, RadGraph, metric merging, and figure sbatch files as Phase 4/5 placeholders until the corresponding Python CLIs exist.

Do not implement evaluation Slurm jobs in Phase 3 unless these CLIs exist first:

```text
scripts/evaluate_chexbert.py
scripts/evaluate_radgraph.py
scripts/merge_metrics.py
scripts/make_figures.py
```

## Target File Layout

Phase 3 should produce this layout.

```text
configs/
  run_matrix_dev.csv
  run_matrix_main.csv
  model_pairs.csv              # optional; only add if needed by launcher code
  conditions.csv               # optional; only add if needed by launcher code

scripts/
  launch_inference_row.py      # new safe helper for one run-matrix row
  inspect_run_matrix.py        # optional helper to count/validate matrix rows

scripts/slurm/
  env.sh                       # already exists; extend carefully
  log_env.sh                   # new

  submit_build_subset.sbatch   # new
  submit_validate_subset.sbatch

  submit_smoke_test_pairs.sbatch
  submit_inference.sbatch
  submit_inference_array.sbatch

  README.md                    # optional but recommended

  # Existing Phase 0/2 jobs to keep unless superseded:
  submit_vllm_regression.sbatch
  submit_smoke_test_pairs_a6000.sbatch
  submit_phase2_qwen3vl_tier1_a6000.sbatch
```

Do not add these Phase 4/5 files until their Python CLIs exist:

```text
scripts/slurm/submit_eval_chexbert.sbatch
scripts/slurm/submit_eval_radgraph.sbatch
scripts/slurm/submit_merge_metrics.sbatch
scripts/slurm/submit_figures_cpu.sbatch
```

## Environment Setup

The repository already has `scripts/slurm/env.sh`. Do not replace it with a simpler version.

The current file handles important cluster concerns:

- Resolves `MEDSPEC_REPO_ROOT`.
- Uses `.venv/bin/python` through `MEDSPEC_PYTHON`.
- Sets `PYTHONSAFEPATH=1` to avoid unsafe import behavior.
- Redirects AFS `HOME` to a repo-local runtime home when needed.
- Sets model and Hugging Face caches under `/pasteur/u/rdcunha/models`.
- Sets Triton and XDG cache directories away from AFS quota-sensitive locations.
- Sets quiet vLLM/Hugging Face progress logging defaults.
- Creates `outputs/`, `results/`, and `slurm_logs/`.
- Defines `medspec_python()` for running Python from `src/` when needed.

Phase 3 may extend `env.sh`, but should preserve all of that behavior.

Required Phase 3 updates to `env.sh`:

```bash
mkdir -p \
  "${MEDSPEC_REPO_ROOT}/outputs" \
  "${MEDSPEC_REPO_ROOT}/results" \
  "${MEDSPEC_REPO_ROOT}/results/compatibility" \
  "${MEDSPEC_REPO_ROOT}/slurm_logs"
```

If a new job needs a CUDA module or cluster-specific module, add it to `env.sh` with a comment explaining why. Do not add module loads speculatively if current vLLM jobs work with precompiled wheels.

## Environment Logging

Create `scripts/slurm/log_env.sh`.

Every GPU job should call this after sourcing `env.sh`. CPU jobs may also call it, but GPU jobs must.

Requirements:

- Use `set -euo pipefail`.
- Print date, host, working directory, Slurm job metadata, Python path, Python version, Git commit, Git dirty status, cache locations, vLLM import path, vLLM version, CUDA availability, and `nvidia-smi`.
- Do not fail the job just because optional diagnostics fail.
- Do not print environment variables wholesale. Some environments can contain credentials.
- Do not print prompts, reports, dataset rows, or generated text.

Recommended implementation:

```bash
#!/usr/bin/env bash
set -euo pipefail

echo "===== MedSpec environment ====="
echo "Date: $(date)"
echo "Host: $(hostname)"
echo "Working directory: $(pwd)"
echo "Slurm job id: ${SLURM_JOB_ID:-unset}"
echo "Slurm job name: ${SLURM_JOB_NAME:-unset}"
echo "Slurm array task id: ${SLURM_ARRAY_TASK_ID:-unset}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"

echo "===== Python ====="
echo "MEDSPEC_PYTHON: ${MEDSPEC_PYTHON:-unset}"
if [[ -n "${MEDSPEC_PYTHON:-}" && -x "${MEDSPEC_PYTHON}" ]]; then
  "${MEDSPEC_PYTHON}" --version || true
  "${MEDSPEC_PYTHON}" - <<'PY' || true
import sys
print("sys.executable:", sys.executable)
print("sys.path[0]:", sys.path[0] if sys.path else "")
PY
else
  python --version || true
  which python || true
fi

echo "===== Git ====="
git rev-parse HEAD || true
git status --short || true

if [[ -d "vllm/.git" ]]; then
  echo "===== repo-local vLLM git ====="
  git -C vllm rev-parse HEAD || true
  git -C vllm status --short || true
fi

echo "===== Caches ====="
echo "MEDSPEC_MODEL_CACHE_DIR: ${MEDSPEC_MODEL_CACHE_DIR:-unset}"
echo "HF_HOME: ${HF_HOME:-unset}"
echo "HF_HUB_CACHE: ${HF_HUB_CACHE:-unset}"
echo "TRITON_CACHE_DIR: ${TRITON_CACHE_DIR:-unset}"
echo "XDG_CACHE_HOME: ${XDG_CACHE_HOME:-unset}"

echo "===== vLLM import ====="
"${MEDSPEC_PYTHON:-python}" - <<'PY' || true
try:
    import vllm
    print("vllm file:", vllm.__file__)
    print("vllm version:", getattr(vllm, "__version__", "unknown"))
except Exception as exc:
    print("vllm import failed:", repr(exc))
PY

echo "===== GPU ====="
nvidia-smi || true
```

Standard GPU job prologue:

```bash
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/slurm/env.sh
bash scripts/slurm/log_env.sh
```

## Base Slurm Headers

Use separate templates or generated job files for different GPU types. Slurm parses `#SBATCH` lines before shell variables are expanded, so this will not work:

```bash
#SBATCH --gres=gpu:${GPU}:1
```

Supported GPU names for this project:

```text
a6000
h200
a100
l40s
```

Recommended GPU header for A6000 development jobs:

```bash
#!/usr/bin/env bash
#SBATCH -p pasteur
#SBATCH --account=pasteur
#SBATCH -N 1
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH -J medspec_gpu_a6000
#SBATCH --output=slurm_logs/%x-%j-out.txt
#SBATCH --error=slurm_logs/%x-%j-err.txt

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/slurm/env.sh
bash scripts/slurm/log_env.sh
```

Recommended CPU header:

```bash
#!/usr/bin/env bash
#SBATCH -p pasteur
#SBATCH --account=pasteur
#SBATCH -N 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH -J medspec_cpu
#SBATCH --output=slurm_logs/%x-%j-out.txt
#SBATCH --error=slurm_logs/%x-%j-err.txt

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/slurm/env.sh
```

For production sweeps, choose one of these strategies:

- One run matrix per GPU type, submitted to an sbatch file with the matching hard-coded `--gres`.
- A small job-generation script that writes temporary sbatch files with a concrete `#SBATCH --gres=gpu:<type>:1`.

Do not put mixed GPU types in one Slurm array unless the submission wrapper groups rows by GPU type first.

## Existing CLI Interfaces

The Slurm scripts must use the current CLI flags unless the implementation also changes those CLIs.

### `scripts/build_mimic_subset.py`

Current important flags:

```text
--image-root PATH
--metadata-csv PATH
--reports-root PATH
--reports-csv PATH
--split-csv PATH
--labels-csv PATH
--n-main INT             default: 500
--n-dev INT              default: 100
--n-audit INT            default: 0
--main-split STR         default: test
--prefer-view AP|PA      default: PA
--min-report-words INT   default: 20
--wrong-image-strategy STR
--seed INT               default: 13
--frontal-only
--allow-non-frontal
--skip-validation
--manifest-out PATH
--plots-dir PATH
--out PATH
--out-dir PATH           default: data
```

Phase 3 should either use the current defaults or explicitly pass all experiment-defining values. For reproducibility, pass `--seed`, `--n-main`, `--n-dev`, and `--n-audit` explicitly.

### `scripts/validate_mimic_subset.py`

Use this for subset validation jobs. Confirm current flags during implementation, then wire the sbatch job to the actual parser.

Expected usage:

```bash
"${MEDSPEC_PYTHON}" scripts/validate_mimic_subset.py \
  --subset data/medspec_mimic_main_500.jsonl \
  --image-root "${MIMIC_IMAGE_ROOT}" \
  --strict \
  --out data/validation/main_500_validation_report.json
```

### `scripts/smoke_test_pairs.py`

Current interface:

```text
--subset PATH                          required
--max-examples INT                     default: 5
--max-new-tokens INT                   default: 32
--enforce-eager
--max-model-len INT                    default: 4096
--gpu-memory-utilization FLOAT         default: 0.9
--pairs COMMA_SEPARATED_PAIR_IDS       default: all MODEL_PAIRS
--out PATH                             default: results/compatibility/model_pair_compatibility.csv
```

Do not call this script with `--n`, `--subset-role`, `--target-model`, `--draft-model`, `--conditions`, `--batch-size`, or `--num-speculative-tokens` unless the CLI is extended first.

Current smoke coverage:

- Baseline `target_image_no_spec`.
- One speculative condition per pair.
- Cross-domain pairs use `draft_noimage_target_image`.

Required Phase 3 improvement:

- Add either an extension to `smoke_test_pairs.py` or a new CLI that can smoke-test every visual routing condition in `src/medspec/data/visual_conditions.py`.
- The full routing smoke should cover:
  - `target_image_no_spec`
  - `target_noimage_no_spec`
  - `draft_image_target_image`
  - `draft_noimage_target_image`
  - `draft_noimage_target_noimage`
  - `draft_blankimage_target_image`
  - `draft_wrongimage_target_image`

It is acceptable to keep the current model-pair compatibility smoke as the first gate, then add full routing smoke as a second gate for model pairs that pass compatibility.

### `scripts/run_inference.py`

Current important flags:

```text
--subset PATH                              required
--subset-role STR
--target-model STR                         required
--target-model-revision STR
--draft-model STR
--draft-model-revision STR
--condition STR                            required
--num-speculative-tokens INT               default: 4
--batch-size INT                           default: 1
--max-new-tokens INT                       default: 256
--repeats INT                              default: 1
--tensor-parallel-size INT                 default: 1
--draft-tensor-parallel-size INT
--gpu-memory-utilization FLOAT             default: 0.9
--max-model-len INT                        default: 4096
--max-num-batched-tokens INT
--quantization STR
--enforce-eager
--allowed-local-media-path STR
--run-id STR
--out PATH                                 required
--max-examples INT
--no-warmup
--skip-subset-validation
```

Current missing flags:

```text
--resume
--skip-existing
```

Do not include `--resume` or `--skip-existing` in sbatch files until they are implemented.

Required Phase 3 improvement:

- Add `--resume` to allow a run directory with partial `generations.jsonl` to continue.
- Add `--skip-existing` to skip completed study/repeat rows.
- Define how warmup rows behave during resume. Recommended: never require warmup rows for completion; if a run is resumed and has completed benchmark rows, skip warmup by default.
- Preserve failed rows with explicit errors. Do not silently drop failed rows.
- Keep `batch_size=1` enforced.

### `scripts/validate_inference_outputs.py`

Use this after every inference job.

Current interface:

```text
--run-dir PATH        required
--write-report
```

Current behavior prints the full JSON validation report to stdout. Ensure the validation report never includes prompt text, generated report text, or reference report text before calling it from Slurm. If that guarantee changes, add a quiet mode such as:

```text
--quiet
```

Recommended post-inference call:

```bash
"${MEDSPEC_PYTHON}" scripts/validate_inference_outputs.py \
  --run-dir "outputs/${RUN_ID}" \
  --write-report
```

## Run Matrix

Use CSV files to define inference jobs. The matrix should describe benchmark runs, not Slurm mechanics.

Required columns:

```text
run_id
subset_path
subset_role
model_pair
target_model
draft_model
condition
num_speculative_tokens
max_new_tokens
gpu
max_model_len
gpu_memory_utilization
enforce_eager
max_examples
```

Column rules:

- `run_id` must be unique.
- `subset_path` should usually be `data/medspec_mimic_dev.jsonl` or `data/medspec_mimic_main_500.jsonl`.
- `subset_role` should match the subset rows being selected, such as `dev` or `main`.
- `model_pair` is a short label used in run IDs and logs.
- `draft_model` should be empty for target-only baseline conditions.
- `condition` must be a valid visual condition known to MedSpec.
- `num_speculative_tokens` must be `0` for target-only baselines.
- `num_speculative_tokens` should usually be `4` for speculative runs.
- `gpu` must be one of `a6000`, `h200`, `a100`, or `l40s`.
- `max_examples` may be empty for full subset runs.
- `enforce_eager` should be `true` or `false`.

Recommended `configs/run_matrix_dev.csv`:

```csv
run_id,subset_path,subset_role,model_pair,target_model,draft_model,condition,num_speculative_tokens,max_new_tokens,gpu,max_model_len,gpu_memory_utilization,enforce_eager,max_examples
qwen3vl_2b_to_8b_dev_target_image_no_spec_a6000_bs1_k0,data/medspec_mimic_dev.jsonl,dev,qwen3vl_2b_to_8b,Qwen/Qwen3-VL-8B-Instruct,,target_image_no_spec,0,256,a6000,2048,0.9,true,10
qwen3vl_2b_to_8b_dev_target_noimage_no_spec_a6000_bs1_k0,data/medspec_mimic_dev.jsonl,dev,qwen3vl_2b_to_8b,Qwen/Qwen3-VL-8B-Instruct,,target_noimage_no_spec,0,256,a6000,2048,0.9,true,10
qwen3vl_2b_to_8b_dev_draft_image_target_image_a6000_bs1_k4,data/medspec_mimic_dev.jsonl,dev,qwen3vl_2b_to_8b,Qwen/Qwen3-VL-8B-Instruct,Qwen/Qwen3-VL-2B-Instruct,draft_image_target_image,4,256,a6000,2048,0.9,true,10
qwen3vl_2b_to_8b_dev_draft_noimage_target_image_a6000_bs1_k4,data/medspec_mimic_dev.jsonl,dev,qwen3vl_2b_to_8b,Qwen/Qwen3-VL-8B-Instruct,Qwen/Qwen3-VL-2B-Instruct,draft_noimage_target_image,4,256,a6000,2048,0.9,true,10
qwen3vl_2b_to_8b_dev_draft_noimage_target_noimage_a6000_bs1_k4,data/medspec_mimic_dev.jsonl,dev,qwen3vl_2b_to_8b,Qwen/Qwen3-VL-8B-Instruct,Qwen/Qwen3-VL-2B-Instruct,draft_noimage_target_noimage,4,256,a6000,2048,0.9,true,10
```

Recommended minimum `configs/run_matrix_main.csv` after dev passes:

```csv
run_id,subset_path,subset_role,model_pair,target_model,draft_model,condition,num_speculative_tokens,max_new_tokens,gpu,max_model_len,gpu_memory_utilization,enforce_eager,max_examples
qwen3vl_2b_to_8b_main_target_image_no_spec_a100_bs1_k0,data/medspec_mimic_main_500.jsonl,main,qwen3vl_2b_to_8b,Qwen/Qwen3-VL-8B-Instruct,,target_image_no_spec,0,256,a100,4096,0.9,false,
qwen3vl_2b_to_8b_main_target_noimage_no_spec_a100_bs1_k0,data/medspec_mimic_main_500.jsonl,main,qwen3vl_2b_to_8b,Qwen/Qwen3-VL-8B-Instruct,,target_noimage_no_spec,0,256,a100,4096,0.9,false,
qwen3vl_2b_to_8b_main_draft_image_target_image_a100_bs1_k4,data/medspec_mimic_main_500.jsonl,main,qwen3vl_2b_to_8b,Qwen/Qwen3-VL-8B-Instruct,Qwen/Qwen3-VL-2B-Instruct,draft_image_target_image,4,256,a100,4096,0.9,false,
qwen3vl_2b_to_8b_main_draft_noimage_target_image_a100_bs1_k4,data/medspec_mimic_main_500.jsonl,main,qwen3vl_2b_to_8b,Qwen/Qwen3-VL-8B-Instruct,Qwen/Qwen3-VL-2B-Instruct,draft_noimage_target_image,4,256,a100,4096,0.9,false,
qwen3vl_2b_to_8b_main_draft_noimage_target_noimage_a100_bs1_k4,data/medspec_mimic_main_500.jsonl,main,qwen3vl_2b_to_8b,Qwen/Qwen3-VL-8B-Instruct,Qwen/Qwen3-VL-2B-Instruct,draft_noimage_target_noimage,4,256,a100,4096,0.9,false,
octomed_4b_to_8b_main_target_image_no_spec_a100_bs1_k0,data/medspec_mimic_main_500.jsonl,main,octomed_4b_to_8b,OctoMed/OctoMed-8B,,target_image_no_spec,0,256,a100,4096,0.9,false,
octomed_4b_to_8b_main_target_noimage_no_spec_a100_bs1_k0,data/medspec_mimic_main_500.jsonl,main,octomed_4b_to_8b,OctoMed/OctoMed-8B,,target_noimage_no_spec,0,256,a100,4096,0.9,false,
octomed_4b_to_8b_main_draft_image_target_image_a100_bs1_k4,data/medspec_mimic_main_500.jsonl,main,octomed_4b_to_8b,OctoMed/OctoMed-8B,OctoMed/OctoMed-4B,draft_image_target_image,4,256,a100,4096,0.9,false,
octomed_4b_to_8b_main_draft_noimage_target_image_a100_bs1_k4,data/medspec_mimic_main_500.jsonl,main,octomed_4b_to_8b,OctoMed/OctoMed-8B,OctoMed/OctoMed-4B,draft_noimage_target_image,4,256,a100,4096,0.9,false,
octomed_4b_to_8b_main_draft_noimage_target_noimage_a100_bs1_k4,data/medspec_mimic_main_500.jsonl,main,octomed_4b_to_8b,OctoMed/OctoMed-8B,OctoMed/OctoMed-4B,draft_noimage_target_noimage,4,256,a100,4096,0.9,false,
```

Add blank-image and wrong-image conditions only after the minimum matrix passes end to end:

```text
draft_blankimage_target_image
draft_wrongimage_target_image
```

## Safe Run-Matrix Launcher

Do not use shell `eval` to turn CSV rows into shell variables.

Create `scripts/launch_inference_row.py`. This script should read one row from a matrix CSV and invoke `scripts/run_inference.py` with a normal Python `subprocess.run([...], check=False)` argument list.

Required CLI:

```text
scripts/launch_inference_row.py MATRIX_CSV --row-index N
```

Behavior:

- Treat `--row-index` as 1-based to match `SLURM_ARRAY_TASK_ID`.
- Validate that required columns are present.
- Validate row index range.
- Validate condition by importing `medspec.inference.conditions.get_condition`.
- Validate `batch_size=1` implicitly by always passing `--batch-size 1`.
- Validate target-only conditions have empty `draft_model`.
- Validate speculative conditions have non-empty `draft_model`.
- Validate `num_speculative_tokens=0` when `draft_model` is empty.
- Validate `subset_path` exists before launching inference.
- Create `outputs/<run_id>` parent directory if needed.
- Build an argv list for `scripts/run_inference.py`.
- Pass `--draft-model` only when non-empty.
- Pass `--max-examples` only when the CSV cell is non-empty.
- Pass `--enforce-eager` only when the CSV value is true.
- Pass `--resume` and `--skip-existing` only after those flags exist.
- After inference succeeds, run `scripts/validate_inference_outputs.py --run-dir outputs/<run_id> --write-report`.
- Return the inference exit code if inference fails.
- Return the validation exit code if validation fails.

Recommended pseudocode:

```python
row = read_csv_row(matrix_csv, row_index)
condition = get_condition(row["condition"])
draft_model = row["draft_model"].strip() or None

if condition.uses_speculative_decoding and not draft_model:
    raise SystemExit("Speculative condition requires draft_model")
if not condition.uses_speculative_decoding and draft_model:
    raise SystemExit("Target-only condition must not set draft_model")

cmd = [
    sys.executable,
    str(repo_root / "scripts" / "run_inference.py"),
    "--subset", row["subset_path"],
    "--subset-role", row["subset_role"],
    "--target-model", row["target_model"],
    "--condition", row["condition"],
    "--num-speculative-tokens", row["num_speculative_tokens"],
    "--batch-size", "1",
    "--max-new-tokens", row["max_new_tokens"],
    "--max-model-len", row["max_model_len"],
    "--gpu-memory-utilization", row["gpu_memory_utilization"],
    "--run-id", row["run_id"],
    "--out", f"outputs/{row['run_id']}",
]
```

If `--resume` and `--skip-existing` are implemented, append:

```python
cmd.extend(["--resume", "--skip-existing"])
```

## Subset Build Job

Create `scripts/slurm/submit_build_subset.sbatch`.

This is CPU-only.

Required environment variables:

```bash
: "${MIMIC_IMAGE_ROOT:?Set MIMIC_IMAGE_ROOT}"
: "${MIMIC_METADATA_CSV:?Set MIMIC_METADATA_CSV}"
: "${MIMIC_SPLIT_CSV:?Set MIMIC_SPLIT_CSV}"
: "${MIMIC_REPORTS_ROOT:?Set MIMIC_REPORTS_ROOT}"
: "${MIMIC_LABELS_CSV:?Set MIMIC_LABELS_CSV}"
```

Recommended body:

```bash
"${MEDSPEC_PYTHON}" scripts/build_mimic_subset.py \
  --image-root "${MIMIC_IMAGE_ROOT}" \
  --metadata-csv "${MIMIC_METADATA_CSV}" \
  --split-csv "${MIMIC_SPLIT_CSV}" \
  --reports-root "${MIMIC_REPORTS_ROOT}" \
  --labels-csv "${MIMIC_LABELS_CSV}" \
  --n-main "${MEDSPEC_N_MAIN:-500}" \
  --n-dev "${MEDSPEC_N_DEV:-100}" \
  --n-audit "${MEDSPEC_N_AUDIT:-100}" \
  --main-split "${MEDSPEC_MAIN_SPLIT:-test}" \
  --frontal-only \
  --prefer-view "${MEDSPEC_PREFER_VIEW:-PA}" \
  --min-report-words "${MEDSPEC_MIN_REPORT_WORDS:-20}" \
  --wrong-image-strategy "${MEDSPEC_WRONG_IMAGE_STRATEGY:-same_split_same_view_different_patient}" \
  --seed "${MEDSPEC_SUBSET_SEED:-13}" \
  --out-dir data
```

Notes:

- The current CLI default for `--seed` is `13`.
- The current CLI default for `--n-audit` is `0`.
- This job explicitly passes `--n-audit 100` by default because the benchmark plan wants an audit subset.
- Keep dataset paths out of source code. Pass them through environment variables.

## Subset Validation Job

Create `scripts/slurm/submit_validate_subset.sbatch`.

This is CPU-only.

Required environment variables:

```bash
: "${SUBSET_PATH:?Set SUBSET_PATH}"
: "${MIMIC_IMAGE_ROOT:?Set MIMIC_IMAGE_ROOT}"
```

Recommended body:

```bash
OUT_PATH="${VALIDATION_OUT:-data/validation/$(basename "${SUBSET_PATH}" .jsonl)_validation_report.json}"
mkdir -p "$(dirname "${OUT_PATH}")"

"${MEDSPEC_PYTHON}" scripts/validate_mimic_subset.py \
  --subset "${SUBSET_PATH}" \
  --image-root "${MIMIC_IMAGE_ROOT}" \
  --strict \
  --out "${OUT_PATH}"
```

Submission example:

```bash
SUBSET_PATH=data/medspec_mimic_main_500.jsonl \
MIMIC_IMAGE_ROOT=/path/to/mimic-cxr-jpg/files \
sbatch scripts/slurm/submit_validate_subset.sbatch
```

## vLLM Regression Gate

Keep `scripts/slurm/submit_vllm_regression.sbatch` as an early GPU environment gate.

Run this before model-pair smoke tests when:

- A new virtual environment is created.
- The repo-local vLLM fork changes.
- CUDA, PyTorch, or vLLM dependencies change.
- Jobs move to a new GPU type.

Phase 3 does not need to rewrite this job unless it does not source the current `env.sh` or does not write to `slurm_logs/`.

## Smoke Test Job

Create `scripts/slurm/submit_smoke_test_pairs.sbatch`.

This should wrap the existing `scripts/smoke_test_pairs.py` CLI.

Required environment variables:

```bash
: "${SUBSET_PATH:=data/medspec_mimic_dev.jsonl}"
: "${SMOKE_OUT:=results/compatibility/model_pair_compatibility_${MEDSPEC_GPU_TYPE:-a6000}.csv}"
```

Recommended body:

```bash
if [[ ! -f "${SUBSET_PATH}" ]]; then
  echo "Missing smoke subset: ${SUBSET_PATH}" >&2
  exit 1
fi

mkdir -p "$(dirname "${SMOKE_OUT}")"

"${MEDSPEC_PYTHON}" scripts/smoke_test_pairs.py \
  --subset "${SUBSET_PATH}" \
  --max-examples "${MEDSPEC_SMOKE_MAX_EXAMPLES:-5}" \
  --max-new-tokens "${MEDSPEC_SMOKE_MAX_NEW_TOKENS:-32}" \
  --max-model-len "${MEDSPEC_SMOKE_MAX_MODEL_LEN:-2048}" \
  --gpu-memory-utilization "${MEDSPEC_GPU_MEMORY_UTILIZATION:-0.9}" \
  --pairs "${MEDSPEC_SMOKE_PAIRS:-qwen3vl_2b_to_8b,octomed_4b_to_8b,qwen3vl_2b_to_octomed_8b}" \
  --out "${SMOKE_OUT}" \
  ${MEDSPEC_ENFORCE_EAGER:+--enforce-eager}

if [[ ! -s "${SMOKE_OUT}" ]]; then
  echo "Smoke test did not write non-empty CSV: ${SMOKE_OUT}" >&2
  exit 1
fi
```

Default policy:

- This job should fail if any selected pair fails smoke testing.
- Development workflows may override this behavior in separate ad hoc scripts, but the standardized Phase 3 job should be strict.

Required follow-up for full routing coverage:

- Extend smoke tests so a separate full routing smoke can run all seven conditions on a tiny subset.
- Do not block the first standardized Slurm smoke wrapper on that extension if the current compatibility smoke is already useful.

## Single Inference Job

Create `scripts/slurm/submit_inference.sbatch`.

This job runs one inference condition using environment variables. It is useful for debugging and one-off reruns.

Required environment variables:

```bash
: "${RUN_ID:?Set RUN_ID}"
: "${SUBSET_PATH:?Set SUBSET_PATH}"
: "${SUBSET_ROLE:?Set SUBSET_ROLE}"
: "${TARGET_MODEL:?Set TARGET_MODEL}"
: "${CONDITION:?Set CONDITION}"
```

Optional environment variables:

```bash
DRAFT_MODEL
NUM_SPECULATIVE_TOKENS=4
MAX_NEW_TOKENS=256
MAX_MODEL_LEN=4096
GPU_MEMORY_UTILIZATION=0.9
MAX_EXAMPLES
ENFORCE_EAGER=0
```

Recommended body:

```bash
if [[ ! -f "${SUBSET_PATH}" ]]; then
  echo "Missing subset: ${SUBSET_PATH}" >&2
  exit 1
fi

BATCH_SIZE=1
OUT_DIR="outputs/${RUN_ID}"

DRAFT_ARGS=()
if [[ -n "${DRAFT_MODEL:-}" ]]; then
  DRAFT_ARGS=(--draft-model "${DRAFT_MODEL}")
else
  NUM_SPECULATIVE_TOKENS=0
fi

EXTRA_ARGS=()
if [[ -n "${MAX_EXAMPLES:-}" ]]; then
  EXTRA_ARGS+=(--max-examples "${MAX_EXAMPLES}")
fi
if [[ "${ENFORCE_EAGER:-0}" == "1" || "${ENFORCE_EAGER:-false}" == "true" ]]; then
  EXTRA_ARGS+=(--enforce-eager)
fi

"${MEDSPEC_PYTHON}" scripts/run_inference.py \
  --subset "${SUBSET_PATH}" \
  --subset-role "${SUBSET_ROLE}" \
  --target-model "${TARGET_MODEL}" \
  "${DRAFT_ARGS[@]}" \
  --condition "${CONDITION}" \
  --num-speculative-tokens "${NUM_SPECULATIVE_TOKENS:-4}" \
  --batch-size "${BATCH_SIZE}" \
  --max-new-tokens "${MAX_NEW_TOKENS:-256}" \
  --max-model-len "${MAX_MODEL_LEN:-4096}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.9}" \
  --run-id "${RUN_ID}" \
  --out "${OUT_DIR}" \
  "${EXTRA_ARGS[@]}"

"${MEDSPEC_PYTHON}" scripts/validate_inference_outputs.py \
  --run-dir "${OUT_DIR}" \
  --write-report
```

Add `--resume --skip-existing` to the `run_inference.py` call only after those flags are implemented.

Submission example:

```bash
RUN_ID=qwen3vl_2b_to_8b_dev_draft_image_target_image_a6000_bs1_k4 \
SUBSET_PATH=data/medspec_mimic_dev.jsonl \
SUBSET_ROLE=dev \
TARGET_MODEL=Qwen/Qwen3-VL-8B-Instruct \
DRAFT_MODEL=Qwen/Qwen3-VL-2B-Instruct \
CONDITION=draft_image_target_image \
NUM_SPECULATIVE_TOKENS=4 \
MAX_EXAMPLES=10 \
ENFORCE_EAGER=1 \
sbatch scripts/slurm/submit_inference.sbatch
```

## Array Inference Job

Create `scripts/slurm/submit_inference_array.sbatch`.

This job should call `scripts/launch_inference_row.py`, not parse CSV rows in shell.

Example launch for a matrix with 10 rows:

```bash
sbatch --array=1-10 scripts/slurm/submit_inference_array.sbatch configs/run_matrix_dev.csv
```

Recommended body:

```bash
RUN_MATRIX="${1:?Pass run matrix CSV path}"

if [[ ! -f "${RUN_MATRIX}" ]]; then
  echo "Missing run matrix: ${RUN_MATRIX}" >&2
  exit 1
fi

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  echo "submit_inference_array.sbatch must be launched with --array" >&2
  exit 1
fi

"${MEDSPEC_PYTHON}" scripts/launch_inference_row.py \
  "${RUN_MATRIX}" \
  --row-index "${SLURM_ARRAY_TASK_ID}"
```

If the run matrix includes a `gpu` column, submit only rows that match the GPU hard-coded in the sbatch header. The launcher should validate this:

```text
If MEDSPEC_GPU_TYPE is set and row["gpu"] does not match it, fail with a clear error.
```

For example, an A100 array sbatch should set:

```bash
export MEDSPEC_GPU_TYPE=a100
```

and use:

```bash
#SBATCH --gres=gpu:a100:1
```

## Job Dependencies

Use small jobs before long jobs.

Recommended order:

1. Source-data checks if rebuilding subsets.
2. Subset build.
3. Subset validation.
4. vLLM regression gate.
5. Model-pair compatibility smoke.
6. Full routing smoke on the dev subset.
7. Development inference on 50-100 or fewer examples.
8. Main inference on the frozen 500-study subset.
9. Evaluation and figures in later phases.

Example dependency chain:

```bash
jid_validate=$(SUBSET_PATH=data/medspec_mimic_main_500.jsonl sbatch scripts/slurm/submit_validate_subset.sbatch | awk '{print $4}')
jid_smoke=$(sbatch --dependency=afterok:${jid_validate} scripts/slurm/submit_smoke_test_pairs.sbatch | awk '{print $4}')
jid_infer=$(sbatch --dependency=afterok:${jid_smoke} --array=1-10 scripts/slurm/submit_inference_array.sbatch configs/run_matrix_dev.csv | awk '{print $4}')
```

Do not launch main inference until dev inference has produced valid `validation_report.json` files for the same model pair and minimum condition matrix.

## Job Naming

Use compact names that reveal the run:

```text
medspec_<pair>_<condition>_<gpu>_bs1_k<spec_tokens>
```

Examples:

```text
medspec_qwen3vl_2b_to_8b_draft_image_target_image_a100_bs1_k4
medspec_qwen3vl_2b_to_8b_target_image_no_spec_a100_bs1_k0
```

Slurm job names have length limits and can be hard to read when too long. For array jobs, use a compact Slurm job name and rely on `run_id` for full detail:

```text
medspec_main_a100_array
```

Every `run_id` should include:

- Model pair.
- Subset role.
- Condition.
- GPU type.
- Batch size.
- Speculative-token count.

Recommended run ID pattern:

```text
<model_pair>_<subset_role>_<condition>_<gpu>_bs1_k<num_speculative_tokens>
```

## GPU Defaults

Suggested defaults:

```text
a6000: development, smoke tests, initial dev inference
l40s: development or fallback GPU
a100: main benchmark runs
h200: larger model pairs or memory-heavy follow-up runs
```

Use the same GPU type for all runs that will be compared for speedup. Speedup baselines must match target model, subset, GPU, batch size, max tokens, sampling settings, and vLLM arguments.

## Resume and Failure Handling

Phase 3 should not run large arrays without a clear restart story.

Required behavior before main inference:

- `run_inference.py --resume --skip-existing` is implemented, or the Slurm plan explicitly documents that failed/interrupted jobs must be rerun from scratch.
- The launcher checks whether `outputs/<run_id>/validation_report.json` exists and passed.
- If a run is already complete and valid, `--skip-existing` should avoid rerunning it.
- If a run is partially complete, `--resume` should continue missing benchmark rows.
- Failed rows should remain in `generations.jsonl` with explicit error fields.
- Validation should report row counts, missing study/repeat pairs, failed rows, timing fields, and acceptance fields.

Completion criteria for one inference run:

- `outputs/<run_id>/generations.jsonl` exists.
- `outputs/<run_id>/run_config.json` exists.
- `outputs/<run_id>/timing_summary.json` exists.
- `outputs/<run_id>/validation_report.json` exists.
- `validation_report.json` has `passed: true`.
- Non-warmup row count matches expected subset rows times repeats.
- Timing fields are present for successful rows.
- Acceptance fields are present for speculative rows or explicitly null with warnings.

## Log Safety

Slurm logs must not contain:

- Full reference reports.
- Full generated reports.
- Full prompts.
- Raw MIMIC report text.
- Clinical indication text if copied into prompt form.
- Patient-specific report content beyond IDs.

Slurm logs may contain:

- Run IDs.
- Study IDs.
- Counts.
- Error categories.
- File paths.
- Timing summaries.
- Environment summaries.
- Model IDs.
- GPU names.

Treat these directories as protected-data-derived unless proven otherwise:

```text
data/
outputs/
results/
slurm_logs/
```

Specific Phase 3 check:

- Before calling `validate_inference_outputs.py` from Slurm, verify its printed JSON report does not include prompt text, reference report text, or generated report text.
- If it ever does, add a quiet summary mode before using it in Slurm.

## Evaluation Jobs

Evaluation jobs are intentionally out of scope until Phase 4 CLIs exist.

When these scripts are implemented:

```text
scripts/evaluate_chexbert.py
scripts/evaluate_radgraph.py
scripts/merge_metrics.py
scripts/make_figures.py
```

then add:

```text
scripts/slurm/submit_eval_chexbert.sbatch
scripts/slurm/submit_eval_radgraph.sbatch
scripts/slurm/submit_merge_metrics.sbatch
scripts/slurm/submit_figures_cpu.sbatch
```

Expected future behavior:

- Evaluation jobs read completed inference outputs from `outputs/<run_id>/`.
- Evaluation jobs write standardized results under `results/<run_id>/`.
- Metric merging reads `outputs/` and `results/`.
- Figure generation reads merged metrics.
- CheXbert or CheXpert clinical-label agreement is the primary quality signal.
- RadGraph is optional and should not block the minimum viable benchmark.

Do not create placeholder sbatch files that call missing Python scripts.

## Done Criteria

Phase 3 is done when:

- `scripts/slurm/log_env.sh` exists and every GPU job calls it.
- Existing `scripts/slurm/env.sh` is preserved and extended only where needed.
- Subset build and subset validation can be submitted through Slurm.
- vLLM regression can be run as a Slurm gate.
- Model-pair smoke tests can be submitted through Slurm using the actual current CLI flags.
- Full routing smoke coverage is either implemented or explicitly tracked as the next inference-safety task.
- Single inference jobs can be submitted through Slurm.
- Array inference jobs can be launched from `configs/run_matrix_dev.csv` and `configs/run_matrix_main.csv`.
- The array launcher reads CSV rows in Python and does not use shell `eval`.
- Jobs validate required input files before starting expensive GPU work.
- Jobs write stdout and stderr to `slurm_logs/`.
- Jobs write inference artifacts to `outputs/<run_id>/`.
- Jobs run `validate_inference_outputs.py --write-report` after inference.
- Batch size is fixed at 1 for benchmark inference.
- GPU type, condition, model pair, and speculative-token count are reflected in run IDs.
- Large main sweeps either support resume/skip-existing or clearly document that they rerun from scratch.
- Slurm logs do not print protected report text, generated reports, reference reports, or full prompts.
- Evaluation and figure Slurm jobs are deferred until Phase 4/5 scripts exist.

## Composer 2.5 Implementation Checklist

Use this checklist when implementing Phase 3:

1. Read `scripts/slurm/env.sh` and preserve its existing cache and import-safety behavior.
2. Add `scripts/slurm/log_env.sh`.
3. Add `results/compatibility` creation to `env.sh`.
4. Add `configs/run_matrix_dev.csv`.
5. Add `configs/run_matrix_main.csv` with the minimum matrix only.
6. Add `scripts/launch_inference_row.py`.
7. Add tests or a dry-run mode for `launch_inference_row.py` if practical.
8. Decide whether to implement `--resume` and `--skip-existing` now.
9. If implementing resume, update `scripts/run_inference.py`, `src/medspec/inference/runner.py`, and inference validation together.
10. Add `scripts/slurm/submit_build_subset.sbatch`.
11. Add `scripts/slurm/submit_validate_subset.sbatch`.
12. Add `scripts/slurm/submit_smoke_test_pairs.sbatch`.
13. Add `scripts/slurm/submit_inference.sbatch`.
14. Add `scripts/slurm/submit_inference_array.sbatch`.
15. Update or add `scripts/slurm/README.md` with exact submission examples.
16. Run a syntax check on new Python scripts.
17. Run `bash -n` on new shell and sbatch scripts.
18. Run a small smoke job before any dev inference array.
19. Run the dev matrix before the main matrix.
20. Do not add evaluation sbatch files until evaluation CLIs exist.
