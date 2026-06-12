#!/usr/bin/env bash
#SBATCH -p pasteur
#SBATCH --account=pasteur
#SBATCH -N 1
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH -J medspec_smoke_pairs_a6000
#SBATCH --output=slurm_logs/%x-%j-out.txt
#SBATCH --error=slurm_logs/%x-%j-err.txt

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/slurm/env.sh
bash scripts/slurm/log_env.sh

export MEDSPEC_GPU_TYPE="${MEDSPEC_GPU_TYPE:-a6000}"
SUBSET_PATH="${SUBSET_PATH:-data/medspec_mimic_dev.jsonl}"
SMOKE_OUT="${SMOKE_OUT:-results/compatibility/model_pair_compatibility_${MEDSPEC_GPU_TYPE}.csv}"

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
