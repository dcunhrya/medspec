#!/usr/bin/env bash
# Queue the Phase 3 MedSpec pipeline with Slurm dependencies.
#
# Run locally:
#   bash scripts/slurm/submit_phase3_pipeline.sh
#
# Run via Slurm (recommended on shared login nodes):
#   sbatch scripts/slurm/submit_phase3_pipeline.sbatch
#
# Main benchmark only (dev already passed):
#   sbatch --export=ALL,MEDSPEC_MAIN_ONLY=1 scripts/slurm/submit_phase3_pipeline.sbatch
#
# Full dev pipeline plus main:
#   sbatch --export=ALL,MEDSPEC_QUEUE_MAIN=1 scripts/slurm/submit_phase3_pipeline.sbatch
#
# Environment variables:
#   MEDSPEC_MAIN_ONLY=1     Skip dev steps; validate main subset and queue main array
#   MEDSPEC_QUEUE_MAIN=1    Queue main inference (after dev, or alone with SKIP_DEV)
#   MEDSPEC_SKIP_DEV=1      Skip dev validation/smoke/dev array (use with QUEUE_MAIN)
#   MEDSPEC_SKIP_VALIDATE=1 Skip subset validation jobs
#   MEDSPEC_REBUILD_SUBSET=1 Rebuild MIMIC subsets before validation

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

mkdir -p slurm_logs results/compatibility data/validation

MIMIC_IMAGE_ROOT="${MIMIC_IMAGE_ROOT:-/pasteur/u/rdcunha/data/mimic-cxr-jpg/2.1.0/files}"
MIMIC_METADATA_CSV="${MIMIC_METADATA_CSV:-/pasteur/u/rdcunha/data/mimic-cxr-jpg/2.1.0/mimic-cxr-2.0.0-metadata.csv.gz}"
MIMIC_SPLIT_CSV="${MIMIC_SPLIT_CSV:-/pasteur/u/rdcunha/data/mimic-cxr-jpg/2.1.0/mimic-cxr-2.0.0-split.csv.gz}"
MIMIC_REPORTS_ROOT="${MIMIC_REPORTS_ROOT:-/pasteur/u/rdcunha/data/mimic-cxr/2.1.0/files}"
MIMIC_LABELS_CSV="${MIMIC_LABELS_CSV:-/pasteur/u/rdcunha/data/mimic-cxr-jpg/2.1.0/mimic-cxr-2.0.0-chexpert.csv.gz}"

DEV_MATRIX="${DEV_MATRIX:-configs/run_matrix_dev.csv}"
MAIN_MATRIX="${MAIN_MATRIX:-configs/run_matrix_main.csv}"

if [[ "${MEDSPEC_MAIN_ONLY:-0}" == "1" ]]; then
  MEDSPEC_SKIP_DEV=1
  MEDSPEC_QUEUE_MAIN=1
fi

RUN_DEV=1
if [[ "${MEDSPEC_SKIP_DEV:-0}" == "1" ]]; then
  RUN_DEV=0
fi

QUEUE_MAIN=0
if [[ "${MEDSPEC_QUEUE_MAIN:-0}" == "1" ]]; then
  QUEUE_MAIN=1
fi

if [[ "${RUN_DEV}" == "1" && ! -f "${DEV_MATRIX}" ]]; then
  echo "Missing dev run matrix: ${DEV_MATRIX}" >&2
  exit 1
fi

if [[ "${QUEUE_MAIN}" == "1" && ! -f "${MAIN_MATRIX}" ]]; then
  echo "Missing main run matrix: ${MAIN_MATRIX}" >&2
  exit 1
fi

matrix_rows() {
  local matrix="$1"
  local gpu="$2"
  local count
  count="$("${REPO_ROOT}/.venv/bin/python" scripts/inspect_run_matrix.py "${matrix}" --gpu "${gpu}" 2>/dev/null | awk '/^Rows:/{print $2}')"
  if [[ -z "${count}" || "${count}" == "0" ]]; then
    count="$(tail -n +2 "${matrix}" | wc -l | tr -d ' ')"
  fi
  echo "${count}"
}

DEV_ROWS=0
MAIN_ROWS=0
if [[ "${RUN_DEV}" == "1" ]]; then
  DEV_ROWS="$(matrix_rows "${DEV_MATRIX}" a6000)"
fi
if [[ "${QUEUE_MAIN}" == "1" ]]; then
  MAIN_ROWS="$(matrix_rows "${MAIN_MATRIX}" a100)"
fi

echo "Phase 3 pipeline submission"
echo "  repo: ${REPO_ROOT}"
echo "  run_dev: ${RUN_DEV}"
echo "  queue_main: ${QUEUE_MAIN}"
if [[ "${RUN_DEV}" == "1" ]]; then
  echo "  dev matrix rows (a6000): ${DEV_ROWS}"
fi
if [[ "${QUEUE_MAIN}" == "1" ]]; then
  echo "  main matrix rows (a100): ${MAIN_ROWS}"
fi

DEP=""
JIDS=()

submit() {
  local name="$1"
  shift
  local cmd=(sbatch)
  if [[ -n "${DEP}" ]]; then
    cmd+=(--dependency="${DEP}")
  fi
  cmd+=("$@")
  local out
  out="$("${cmd[@]}")"
  local jid
  jid="$(awk '{print $4}' <<<"${out}")"
  echo "${name}: job ${jid}"
  JIDS+=("${jid}")
  DEP="afterok:${jid}"
}

if [[ "${MEDSPEC_REBUILD_SUBSET:-0}" == "1" ]]; then
  submit "build_subset" \
    --export=ALL,MIMIC_IMAGE_ROOT="${MIMIC_IMAGE_ROOT}",MIMIC_METADATA_CSV="${MIMIC_METADATA_CSV}",MIMIC_SPLIT_CSV="${MIMIC_SPLIT_CSV}",MIMIC_REPORTS_ROOT="${MIMIC_REPORTS_ROOT}",MIMIC_LABELS_CSV="${MIMIC_LABELS_CSV}" \
    scripts/slurm/submit_build_subset.sbatch
fi

if [[ "${RUN_DEV}" == "1" ]]; then
  if [[ "${MEDSPEC_SKIP_VALIDATE:-0}" != "1" ]]; then
    submit "validate_dev_subset" \
      --export=ALL,SUBSET_PATH=data/medspec_mimic_dev.jsonl,MIMIC_IMAGE_ROOT="${MIMIC_IMAGE_ROOT}" \
      scripts/slurm/submit_validate_subset.sbatch
  fi

  submit "vllm_regression" scripts/slurm/submit_vllm_regression.sbatch

  submit "smoke_test_pairs" \
    --export=ALL,MEDSPEC_GPU_TYPE=a6000,SUBSET_PATH=data/medspec_mimic_dev.jsonl,MEDSPEC_ENFORCE_EAGER=1 \
    scripts/slurm/submit_smoke_test_pairs.sbatch

  submit "dev_inference_array" \
    --array="1-${DEV_ROWS}" \
    --export=ALL,MEDSPEC_GPU_TYPE=a6000 \
    scripts/slurm/submit_inference_array.sbatch "${DEV_MATRIX}"
fi

if [[ "${QUEUE_MAIN}" == "1" ]]; then
  if [[ "${MAIN_ROWS}" == "0" ]]; then
    echo "Main matrix has no a100 rows; nothing to queue." >&2
    exit 1
  fi

  if [[ "${MEDSPEC_SKIP_VALIDATE:-0}" != "1" ]]; then
    submit "validate_main_subset" \
      --export=ALL,SUBSET_PATH=data/medspec_mimic_main_500.jsonl,MIMIC_IMAGE_ROOT="${MIMIC_IMAGE_ROOT}" \
      scripts/slurm/submit_validate_subset.sbatch
  fi

  submit "main_inference_array" \
    --array="1-${MAIN_ROWS}" \
    --export=ALL,MEDSPEC_GPU_TYPE=a100 \
    scripts/slurm/submit_inference_array_a100.sbatch "${MAIN_MATRIX}"
fi

if [[ "${#JIDS[@]}" -eq 0 ]]; then
  echo "No jobs queued. Set RUN_DEV (default) or MEDSPEC_QUEUE_MAIN=1 / MEDSPEC_MAIN_ONLY=1." >&2
  exit 1
fi

echo
echo "Queued Phase 3 jobs: ${JIDS[*]}"
echo "Monitor with: squeue -u ${USER}"
echo "Logs under: ${REPO_ROOT}/slurm_logs/"
