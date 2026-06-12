#!/usr/bin/env bash
#SBATCH -p pasteur
#SBATCH --account=pasteur
#SBATCH -N 1
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH -J medspec_dev_a6000_array
#SBATCH --output=slurm_logs/%x-%A_%a-out.txt
#SBATCH --error=slurm_logs/%x-%A_%a-err.txt

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/slurm/env.sh
bash scripts/slurm/log_env.sh

export MEDSPEC_GPU_TYPE="${MEDSPEC_GPU_TYPE:-a6000}"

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
