# MedSpec Planning

This directory contains the implementation roadmap for MedSpec-Bench: a benchmark for visually grounded speculative decoding in medical vision-language report generation.

The research specification lives in `planning/project_plan.html`. The markdown files here translate that specification into a build plan for this repository, where reusable benchmark code belongs in `src/medspec/`, Slurm-facing scripts belong in `scripts/`, and multimodal speculative decoding is provided by the repo-local `vllm/` fork.

## Planning Documents

- `phase_0_repo_and_environment.md`: repository layout, Python and vLLM setup, Slurm conventions, and GPU defaults.
- `phase_1_data_pipeline.md`: MIMIC-CXR-JPG subset construction, JSONL schemas, visual-condition mappings, and validation gates.
- `phase_2_vllm_inference.md`: vLLM wrapper design, inference conditions, speculative decoding configuration, and output logging.
- `phase_3_slurm_scripts.md`: CLI scripts, `sbatch` templates, job naming, logs, and cluster execution patterns.
- `phase_4_evaluation.md`: clinical quality metrics, efficiency metrics, audit strategy, and merged metric schemas.
- `phase_5_experiments_and_analysis.md`: full main-benchmark run matrix, example commands, compute budget, aggregation, figures, and paper-ready tables.
- `implementation_checklist.md`: execution order and acceptance criteria for each phase.

## Repository Ownership Boundaries

Reusable MedSpec code should be implemented under `src/medspec/`. This includes dataset loading, prompt construction, visual-condition assignment, vLLM invocation wrappers, result parsing, metric aggregation, and plotting helpers.

Top-level `scripts/` should contain thin command-line entrypoints and Slurm launchers. Scripts may parse arguments, load configuration, call `src/medspec/`, and submit or run jobs, but they should not become the main home for benchmark logic.

The `vllm/` directory should be treated as the serving and speculative decoding dependency. MedSpec should wrap the vLLM Python API and existing multimodal speculative decoding implementation rather than duplicating it.

## Phase Flow

```mermaid
flowchart TD
    phase0["Phase 0: environment"] --> phase1["Phase 1: data pipeline"]
    phase1 --> phase2["Phase 2: vLLM inference"]
    phase2 --> phase3["Phase 3: Slurm jobs"]
    phase3 --> phase4["Phase 4: evaluation"]
    phase4 --> phase5["Phase 5: analysis and paper assets"]
```

## Minimum Viable Path

1. Build and validate a 50-100 study development subset.
2. Smoke test the general Qwen3-VL pair in vLLM: `Qwen/Qwen3-VL-2B-Instruct` draft → `Qwen/Qwen3-VL-8B-Instruct` target.
3. Run baseline image-target inference and one image-draft speculative condition.
4. Add no-image draft to image-target inference.
5. Evaluate clinical label agreement and latency/acceptance metrics.
6. Scale to 500-1,000 studies only after the smoke tests and schemas are stable.

## Required Slurm Assumptions

All cluster jobs should use the `pasteur` partition and account. GPU requests may target `a6000`, `h200`, `a100`, or `l40s`.

All Slurm logs should be written under `slurm_logs/`, and benchmark outputs should be written under `outputs/` or `results/` with run identifiers that encode the model pair, condition, GPU type, batch size, and speculative-token setting.
