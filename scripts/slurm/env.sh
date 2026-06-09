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
  "${MEDSPEC_REPO_ROOT}/slurm_logs"

# Pasteur GPU nodes expose a recent NVIDIA driver (CUDA 13.x). The repo-local
# vLLM fork is installed with precompiled cu130 wheels, so no module load is
# required for normal inference jobs. Add module loads here if a future build
# needs a cluster-provided CUDA toolkit instead of the bundled runtime.
