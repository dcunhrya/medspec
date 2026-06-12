#!/usr/bin/env bash
set -euo pipefail

echo "===== MedSpec environment ====="
echo "Date: $(date)"
echo "Host: $(hostname)"
echo "Working directory: $(pwd)"
echo "Slurm job id: ${SLURM_JOB_ID:-unset}"
echo "Slurm job name: ${SLURM_JOB_NAME:-unset}"
echo "Slurm array task id: ${SLURM_ARRAY_TASK_ID:-unset}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"

echo "===== Python ====="
echo "MEDSPEC_PYTHON: ${MEDSPEC_PYTHON:-unset}"
if [[ -n "${MEDSPEC_PYTHON:-}" && -x "${MEDSPEC_PYTHON}" ]]; then
  "${MEDSPEC_PYTHON}" --version || true
  "${MEDSPEC_PYTHON}" - <<'PY' || true
import sys
print("sys.executable:", sys.executable)
print("sys.path[0]:", sys.path[0] if sys.path else "")
PY
else
  python --version || true
  which python || true
fi

echo "===== Git ====="
git rev-parse HEAD || true
git status --short || true

if [[ -d "vllm/.git" ]]; then
  echo "===== repo-local vLLM git ====="
  git -C vllm rev-parse HEAD || true
  git -C vllm status --short || true
fi

echo "===== Caches ====="
echo "MEDSPEC_MODEL_CACHE_DIR: ${MEDSPEC_MODEL_CACHE_DIR:-unset}"
echo "HF_HOME: ${HF_HOME:-unset}"
echo "HF_HUB_CACHE: ${HF_HUB_CACHE:-unset}"
echo "TRITON_CACHE_DIR: ${TRITON_CACHE_DIR:-unset}"
echo "XDG_CACHE_HOME: ${XDG_CACHE_HOME:-unset}"

echo "===== vLLM import ====="
"${MEDSPEC_PYTHON:-python}" - <<'PY' || true
try:
    import vllm
    print("vllm file:", vllm.__file__)
    print("vllm version:", getattr(vllm, "__version__", "unknown"))
except Exception as exc:
    print("vllm import failed:", repr(exc))
PY

echo "===== GPU ====="
nvidia-smi || true
