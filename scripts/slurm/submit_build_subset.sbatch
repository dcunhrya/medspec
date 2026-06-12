#!/usr/bin/env bash
#SBATCH -p pasteur
#SBATCH --account=pasteur
#SBATCH -N 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH -J medspec_build_subset
#SBATCH --output=slurm_logs/%x-%j-out.txt
#SBATCH --error=slurm_logs/%x-%j-err.txt

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/slurm/env.sh

: "${MIMIC_IMAGE_ROOT:?Set MIMIC_IMAGE_ROOT}"
: "${MIMIC_METADATA_CSV:?Set MIMIC_METADATA_CSV}"
: "${MIMIC_SPLIT_CSV:?Set MIMIC_SPLIT_CSV}"
: "${MIMIC_REPORTS_ROOT:?Set MIMIC_REPORTS_ROOT}"
: "${MIMIC_LABELS_CSV:?Set MIMIC_LABELS_CSV}"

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
