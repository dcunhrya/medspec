MedSpec-Bench
=============

MedSpec-Bench evaluates speculative decoding for radiology report generation.

## Repository Layout

| Path | Purpose |
| --- | --- |
| `src/medspec/` | Importable benchmark library code |
| `scripts/` | Thin CLIs and Slurm launchers |
| `scripts/slurm/` | Shared cluster environment and job templates |
| `vllm/` | Repo-local vLLM fork for multimodal speculative decoding |
| `planning/` | Phase-by-phase implementation docs |
| `data/` | Dataset subsets and manifests |
| `outputs/` | Raw model generations, timing, and run configs |
| `results/` | Evaluation metrics, figures, and tables |
| `slurm_logs/` | Slurm stdout and stderr |

Do not put durable benchmark logic in shell scripts or in the `vllm/` fork.

## Environment Setup

Use Python 3.11+ with [uv](https://docs.astral.sh/uv/). Set `UV_CACHE_DIR` to a
non-AFS path such as `/pasteur/u/rdcunha/uv_cache` before installing packages.

```bash
cd /pasteur/u/rdcunha/code/medspec
uv venv .venv --python 3.11
source .venv/bin/activate
export PYTHONSAFEPATH=1

# Install the repo-local vLLM fork first (Python-only build with precompiled CUDA).
VLLM_USE_PRECOMPILED=1 uv pip install --editable ./vllm --torch-backend=auto

# Install MedSpec and remaining dependencies.
uv pip install --editable ".[dev]"
```

For Slurm jobs and local GPU work, prefer sourcing the shared environment:

```bash
source scripts/slurm/env.sh
```

That activates `.venv`, exports `PYTHONSAFEPATH=1`, and defines
`medspec_python` for running Python from a safe working directory when the
repo root would otherwise shadow the editable vLLM package.

## Phase 0 Checks

```bash
source scripts/slurm/env.sh
medspec_python -c "import medspec; from vllm import LLM"
bash scripts/slurm/run_vllm_regression.sh
```

Submit the same regression through Slurm when needed:

```bash
sbatch scripts/slurm/submit_vllm_regression.sbatch
```

See `planning/phase_0_repo_and_environment.md` for artifact paths, Slurm
defaults, and default model IDs.
