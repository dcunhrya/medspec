#!/usr/bin/env bash
#SBATCH -p pasteur
#SBATCH --account=pasteur
#SBATCH -N 1
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH -J medspec_vllm_regression
#SBATCH --output=slurm_logs/medspec_vllm_regression-%j-out.txt
#SBATCH --error=slurm_logs/medspec_vllm_regression-%j-err.txt

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/slurm/env.sh
bash scripts/slurm/log_env.sh

cd "${MEDSPEC_REPO_ROOT}/vllm"
pytest tests/v1/spec_decode/test_multimodal_text_only_draft.py -v
