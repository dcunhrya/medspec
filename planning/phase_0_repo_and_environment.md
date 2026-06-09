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
  vllm/
  data/
  outputs/
  results/
  slurm_logs/
```

`src/medspec/` should contain importable Python modules. `scripts/` should contain thin CLIs and Slurm launchers that call those modules. `vllm/` should be treated as the speculative decoding implementation dependency.

## Environment Setup

Use Python 3.11 or newer, matching `pyproject.toml`.

Recommended setup commands:

```bash
cd /pasteur/u/rdcunha/code/medspec
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Install the repo-local vLLM fork in editable mode when running benchmark jobs:

```bash
cd /pasteur/u/rdcunha/code/medspec/vllm
python -m pip install -e .
```

If vLLM requires additional CUDA or build dependencies on the cluster, capture the working module load commands in `scripts/slurm/env.sh` during implementation.

## vLLM Regression Checks

Before building MedSpec-specific inference, verify the multimodal speculative decoding branch still passes its focused checks.

```bash
cd /pasteur/u/rdcunha/code/medspec/vllm
pytest tests/v1/spec_decode/test_multimodal_text_only_draft.py -v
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

## Configuration Strategy

Prefer explicit command-line arguments for scripts during the first implementation pass. If repeated runs become unwieldy, add small YAML or JSON configs under `configs/`, but keep the initial surface simple.

Every run should record:

- Git commit or branch for the MedSpec repo.
- vLLM branch or commit.
- Target model and draft model.
- Dataset subset path and size.
- Visual condition.
- GPU type.
- Batch size.
- `num_speculative_tokens`.
- Sampling parameters.

## Done Criteria

- `src/medspec/`, `scripts/`, `outputs/`, `results/`, and `slurm_logs/` ownership rules are documented.
- vLLM install and regression commands are captured.
- Slurm defaults and supported GPU names are documented.
- Future scripts have a shared convention for logs, artifacts, and run identifiers.
