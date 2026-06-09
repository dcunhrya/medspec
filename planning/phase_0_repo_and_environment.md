# Phase 0: Repository And Environment

## Goal

Establish a reproducible workspace for MedSpec-Bench before implementing data, inference, or evaluation code.

This phase should leave the repo ready for local smoke tests and Slurm jobs without mixing benchmark orchestration into the repo-local `vllm/` fork.

## Target Repository Layout

```text
medspec/
  planning/
  src/
    medspec/
      __init__.py
      config.py
      data/
      inference/
      evaluation/
      analysis/
      utils/
  scripts/
    build_mimic_subset.py
    smoke_test_pairs.py
    run_inference.py
    evaluate_chexbert.py
    evaluate_radgraph.py
    make_figures.py
    slurm/
      env.sh
      run_vllm_regression.sh
      submit_vllm_regression.sbatch
  vllm/
  data/
  outputs/
  results/
  slurm_logs/
```

`src/medspec/` should contain importable Python modules. `scripts/` should contain thin CLIs and Slurm launchers that call those modules. `vllm/` should be treated as the speculative decoding implementation dependency.

Later-phase script names appear in the layout above as placeholders; Phase 0 only requires the package skeleton, artifact directories, environment setup, and the vLLM regression launcher under `scripts/slurm/`.

## Source Ownership

- Put reusable benchmark code in `src/medspec/`.
- Put command-line entrypoints and Slurm launchers in `scripts/`.
- Keep Slurm launchers thin: parse inputs, set environment, call `src/medspec/`, and exit with clear status.
- Treat `vllm/` as the speculative decoding implementation dependency. Wrap its Python API instead of duplicating speculative decoding logic in MedSpec.
- Keep generated outputs under `outputs/` and `results/`, and Slurm logs under `slurm_logs/`.

Path helpers for these conventions live in `src/medspec/config.py`.

## Environment Setup

Use Python 3.11 or newer, matching `pyproject.toml`. Prefer [uv](https://docs.astral.sh/uv/) and store the uv cache on Pasteur rather than AFS:

```bash
export UV_CACHE_DIR="/pasteur/u/rdcunha/uv_cache"
cd /pasteur/u/rdcunha/code/medspec
uv venv .venv --python 3.11
source .venv/bin/activate
export PYTHONSAFEPATH=1
```

Install the repo-local vLLM fork in editable mode first:

```bash
VLLM_USE_PRECOMPILED=1 uv pip install --editable ./vllm --torch-backend=auto
```

Then install MedSpec and development dependencies:

```bash
uv pip install --editable ".[dev]"
```

`pyproject.toml` pins `vllm` to the local `./vllm` checkout through `[tool.uv.sources]`, so later `uv sync` commands do not pull the PyPI package.

Because the fork checkout also lives at `medspec/vllm/`, do not run plain
`python` from the repository root. `scripts/slurm/env.sh` exports
`PYTHONSAFEPATH=1` and defines `medspec_python`, which runs Python from
`src/` so the checkout directory does not shadow the editable package.
Regression and Slurm scripts run from `vllm/` or other safe directories.

Pasteur GPU nodes currently expose a recent NVIDIA driver (CUDA 13.x). The precompiled vLLM install uses bundled cu130 wheels, so no extra `module load` is required for normal jobs. Add module loads to `scripts/slurm/env.sh` only if a future source build needs a cluster-provided CUDA toolkit.

## vLLM Regression Checks

Before building MedSpec-specific inference, verify the multimodal speculative decoding branch still passes its focused checks.

Local GPU node:

```bash
source scripts/slurm/env.sh
bash scripts/slurm/run_vllm_regression.sh
```

Equivalent Slurm submission:

```bash
sbatch scripts/slurm/submit_vllm_regression.sbatch
```

Additional focused checks inside `vllm/`:

```bash
cd /pasteur/u/rdcunha/code/medspec/vllm
pytest tests/v1/spec_decode/test_eagle.py -v
```

GPU-heavy end-to-end checks should be run through Slurm when possible:

```bash
pytest tests/v1/e2e/spec_decode/test_spec_decode.py -v
```

## Slurm Defaults

Use the Pasteur account and partition for all job templates.

```bash
#SBATCH -p pasteur
#SBATCH --account=pasteur
#SBATCH -N 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
```

Supported GPU names:

- `a6000`
- `h200`
- `a100`
- `l40s`

GPU directives should be parameterized in scripts but render as:

```bash
#SBATCH --gres=gpu:a6000:1
```

## Log And Artifact Conventions

Slurm logs:

```text
slurm_logs/<job_name>-%j-out.txt
slurm_logs/<job_name>-%j-err.txt
```

Raw model outputs:

```text
outputs/<run_id>/generations.jsonl
outputs/<run_id>/timing.jsonl
outputs/<run_id>/run_config.json
```

Evaluation and analysis outputs:

```text
results/<run_id>/metrics.jsonl
results/<run_id>/merged_metrics.csv
results/<run_id>/figures/
results/<run_id>/tables/
```

Use `medspec.config.slurm_log_paths()`, `run_output_dir()`, and `run_results_dir()` when constructing these paths from Python.

## Configuration Strategy

Prefer explicit command-line arguments for scripts during the first implementation pass. If repeated runs become unwieldy, add small YAML or JSON configs under `configs/`, but keep the initial surface simple.

Every run should record:

- Git commit or branch for the MedSpec repo.
- vLLM branch or commit.
- Target model and draft model (vLLM model IDs, not a separate Hugging Face inference path).

Default vLLM model IDs:

| Domain | Role | Model ID |
| --- | --- | --- |
| General | Draft (2B) | `Qwen/Qwen3-VL-2B-Instruct` |
| General | Target (8B) | `Qwen/Qwen3-VL-8B-Instruct` |
| Medical | Draft (4B) | `OctoMed/OctoMed-4B` |
| Medical | Target (8B) | `OctoMed/OctoMed-8B` |
- Dataset subset path and size.
- Visual condition.
- GPU type.
- Batch size.
- `num_speculative_tokens`.
- Sampling parameters.

These defaults are also defined in `src/medspec/config.py`.

## Done Criteria

- `src/medspec/`, `scripts/`, `outputs/`, `results/`, and `slurm_logs/` ownership rules are documented.
- vLLM install and regression commands are captured.
- Slurm defaults and supported GPU names are documented.
- Future scripts have a shared convention for logs, artifacts, and run identifiers.

## Phase 0 Status

Implemented in the repository:

- Package skeleton under `src/medspec/` with shared path and model defaults in `config.py`.
- Artifact directories `data/`, `outputs/`, `results/`, and `slurm_logs/`.
- Shared Slurm environment in `scripts/slurm/env.sh` with `medspec_python` helper.
- vLLM regression launcher scripts in `scripts/slurm/`.
- Root `.venv` with Python 3.11, editable `./vllm`, and editable MedSpec install via uv.
- Focused regression test `tests/v1/spec_decode/test_multimodal_text_only_draft.py` passes locally on GPU.
