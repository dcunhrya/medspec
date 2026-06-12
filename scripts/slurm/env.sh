#!/usr/bin/env bash

set -euo pipefail

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  echo "scripts/slurm/env.sh must be sourced, not executed." >&2
  exit 1
fi

MEDSPEC_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export MEDSPEC_REPO_ROOT
MEDSPEC_PYTHON="${MEDSPEC_REPO_ROOT}/.venv/bin/python"

# Prevent the repo-local vllm/ checkout from shadowing the editable package when
# the current working directory is the repository root.
export PYTHONSAFEPATH=1

export MEDSPEC_RUNTIME_HOME="${MEDSPEC_RUNTIME_HOME:-${MEDSPEC_REPO_ROOT}/.runtime_home}"
mkdir -p "${MEDSPEC_RUNTIME_HOME}/.cache"
if [[ "${HOME:-}" == /afs/* ]]; then
  export HOME="${MEDSPEC_RUNTIME_HOME}"
fi

# AFS home quotas are too small for Hugging Face and GPU compiler caches.
export MEDSPEC_MODEL_CACHE_DIR="${MEDSPEC_MODEL_CACHE_DIR:-/pasteur/u/rdcunha/models}"
export HF_HOME="${HF_HOME:-${MEDSPEC_MODEL_CACHE_DIR}}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${MEDSPEC_REPO_ROOT}/.cache/triton}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${MEDSPEC_REPO_ROOT}/.cache}"
export XDG_CONFIG_HOME="${XDG_CONFIG_HOME:-${MEDSPEC_REPO_ROOT}/.cache/config}"
export VLLM_NO_USAGE_STATS="${VLLM_NO_USAGE_STATS:-1}"
export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-WARNING}"
export HF_HUB_DISABLE_PROGRESS_BARS="${HF_HUB_DISABLE_PROGRESS_BARS:-1}"
export TQDM_DISABLE="${TQDM_DISABLE:-1}"
mkdir -p "${MEDSPEC_MODEL_CACHE_DIR}" "${HF_HOME}" "${HF_HUB_CACHE}" "${TRITON_CACHE_DIR}" "${XDG_CONFIG_HOME}"

medspec_python() {
  (
    cd "${MEDSPEC_REPO_ROOT}/src"
    exec "${MEDSPEC_PYTHON}" "$@"
  )
}

if [[ -f "${MEDSPEC_REPO_ROOT}/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "${MEDSPEC_REPO_ROOT}/.venv/bin/activate"
fi

mkdir -p \
  "${MEDSPEC_REPO_ROOT}/outputs" \
  "${MEDSPEC_REPO_ROOT}/results" \
  "${MEDSPEC_REPO_ROOT}/results/compatibility" \
  "${MEDSPEC_REPO_ROOT}/slurm_logs"

# Pasteur GPU nodes expose a recent NVIDIA driver (CUDA 13.x). The repo-local
# vLLM fork is installed with precompiled cu130 wheels, so no module load is
# required for normal inference jobs. Add module loads here if a future build
# needs a cluster-provided CUDA toolkit instead of the bundled runtime.
