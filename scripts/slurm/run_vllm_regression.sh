#!/usr/bin/env bash
# Run the Phase 0 vLLM regression check locally on a GPU node.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck disable=SC1091
source "${REPO_ROOT}/scripts/slurm/env.sh"

cd "${REPO_ROOT}/vllm"
pytest tests/v1/spec_decode/test_multimodal_text_only_draft.py -v
