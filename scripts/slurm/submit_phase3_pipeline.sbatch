#!/usr/bin/env bash
#SBATCH -p pasteur
#SBATCH --account=pasteur
#SBATCH -N 1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH -J medspec_phase3_submit
#SBATCH --output=slurm_logs/%x-%j-out.txt
#SBATCH --error=slurm_logs/%x-%j-err.txt

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/slurm/env.sh

# Pass through launcher env vars set at sbatch time, e.g.:
#   sbatch --export=ALL,MEDSPEC_MAIN_ONLY=1 scripts/slurm/submit_phase3_pipeline.sbatch
#   sbatch --export=ALL,MEDSPEC_QUEUE_MAIN=1,MEDSPEC_SKIP_DEV=1 scripts/slurm/submit_phase3_pipeline.sbatch

bash scripts/slurm/submit_phase3_pipeline.sh
