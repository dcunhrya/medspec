#!/usr/bin/env bash
#SBATCH -p pasteur
#SBATCH --account=pasteur
#SBATCH -N 1
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH -J medspec_phase2_qwen3vl_2b_to_8b_tier1_a6000_bs1_k4
#SBATCH --output=slurm_logs/medspec_phase2_qwen3vl_2b_to_8b_tier1_a6000_bs1_k4-%j-out.txt
#SBATCH --error=slurm_logs/medspec_phase2_qwen3vl_2b_to_8b_tier1_a6000_bs1_k4-%j-err.txt

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/slurm/env.sh

export MEDSPEC_GPU_TYPE="a6000"
export MEDSPEC_MODEL_CACHE_DIR="${MEDSPEC_MODEL_CACHE_DIR:-/pasteur/u/rdcunha/models}"
export HF_HOME="${HF_HOME:-${MEDSPEC_MODEL_CACHE_DIR}}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export MEDSPEC_MAX_EXAMPLES="${MEDSPEC_MAX_EXAMPLES:-10}"
export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-WARNING}"
export HF_HUB_DISABLE_PROGRESS_BARS="${HF_HUB_DISABLE_PROGRESS_BARS:-1}"
export TQDM_DISABLE="${TQDM_DISABLE:-1}"
mkdir -p "${MEDSPEC_MODEL_CACHE_DIR}" "${HF_HOME}" "${HF_HUB_CACHE}" slurm_logs

if [[ ! -f "data/medspec_mimic_dev.jsonl" ]]; then
  echo "Missing required dev subset: data/medspec_mimic_dev.jsonl" >&2
  exit 1
fi

SMOKE_OUT="results/compatibility/model_pair_compatibility_a6000.csv"
mkdir -p "$(dirname "${SMOKE_OUT}")"

set +e
"${MEDSPEC_PYTHON}" scripts/smoke_test_pairs.py \
  --subset data/medspec_mimic_dev.jsonl \
  --max-examples "${MEDSPEC_SMOKE_MAX_EXAMPLES:-5}" \
  --max-new-tokens "${MEDSPEC_SMOKE_MAX_NEW_TOKENS:-32}" \
  --enforce-eager \
  --max-model-len "${MEDSPEC_SMOKE_MAX_MODEL_LEN:-2048}" \
  --gpu-memory-utilization "${MEDSPEC_GPU_MEMORY_UTILIZATION:-0.9}" \
  --out "${SMOKE_OUT}"
SMOKE_EXIT=$?
set -e

if [[ ! -s "${SMOKE_OUT}" ]]; then
  echo "Compatibility smoke test did not write ${SMOKE_OUT}" >&2
  exit 1
fi

if [[ "${SMOKE_EXIT}" -ne 0 ]]; then
  echo "Compatibility smoke test recorded failures; continuing to Tier 1 for runnable Qwen pair." >&2
fi

"${MEDSPEC_PYTHON}" scripts/run_tier1_dev_matrix.py
