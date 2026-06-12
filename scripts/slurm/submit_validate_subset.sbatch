#!/usr/bin/env bash
#SBATCH -p pasteur
#SBATCH --account=pasteur
#SBATCH -N 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH -J medspec_validate_subset
#SBATCH --output=slurm_logs/%x-%j-out.txt
#SBATCH --error=slurm_logs/%x-%j-err.txt

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/slurm/env.sh

: "${SUBSET_PATH:?Set SUBSET_PATH}"
: "${MIMIC_IMAGE_ROOT:?Set MIMIC_IMAGE_ROOT}"

OUT_PATH="${VALIDATION_OUT:-data/validation/$(basename "${SUBSET_PATH}" .jsonl)_validation_report.json}"
mkdir -p "$(dirname "${OUT_PATH}")"

"${MEDSPEC_PYTHON}" scripts/validate_mimic_subset.py \
  --subset "${SUBSET_PATH}" \
  --image-root "${MIMIC_IMAGE_ROOT}" \
  --strict \
  --out "${OUT_PATH}"
