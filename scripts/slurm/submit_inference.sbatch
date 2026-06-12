#!/usr/bin/env bash
#SBATCH -p pasteur
#SBATCH --account=pasteur
#SBATCH -N 1
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH -J medspec_infer_a6000
#SBATCH --output=slurm_logs/%x-%j-out.txt
#SBATCH --error=slurm_logs/%x-%j-err.txt

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/slurm/env.sh
bash scripts/slurm/log_env.sh

: "${RUN_ID:?Set RUN_ID}"
: "${SUBSET_PATH:?Set SUBSET_PATH}"
: "${SUBSET_ROLE:?Set SUBSET_ROLE}"
: "${TARGET_MODEL:?Set TARGET_MODEL}"
: "${CONDITION:?Set CONDITION}"

if [[ ! -f "${SUBSET_PATH}" ]]; then
  echo "Missing subset: ${SUBSET_PATH}" >&2
  exit 1
fi

BATCH_SIZE=1
OUT_DIR="outputs/${RUN_ID}"
NUM_SPECULATIVE_TOKENS="${NUM_SPECULATIVE_TOKENS:-4}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.9}"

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

RESUME_ARGS=()
if [[ "${MEDSPEC_RESUME:-1}" == "1" ]]; then
  RESUME_ARGS=(--resume --skip-existing)
fi

"${MEDSPEC_PYTHON}" scripts/run_inference.py \
  --subset "${SUBSET_PATH}" \
  --subset-role "${SUBSET_ROLE}" \
  --target-model "${TARGET_MODEL}" \
  "${DRAFT_ARGS[@]}" \
  --condition "${CONDITION}" \
  --num-speculative-tokens "${NUM_SPECULATIVE_TOKENS}" \
  --batch-size "${BATCH_SIZE}" \
  --max-new-tokens "${MAX_NEW_TOKENS}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --run-id "${RUN_ID}" \
  --out "${OUT_DIR}" \
  "${RESUME_ARGS[@]}" \
  "${EXTRA_ARGS[@]}"

"${MEDSPEC_PYTHON}" scripts/validate_inference_outputs.py \
  --run-dir "${OUT_DIR}" \
  --write-report \
  --quiet
