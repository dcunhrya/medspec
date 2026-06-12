# MedSpec Phase 3 Slurm Jobs

Cluster launchers for subset validation, smoke tests, and inference arrays.

## Environment

Every GPU job sources `scripts/slurm/env.sh` and runs `scripts/slurm/log_env.sh`.

Model caches default to `/pasteur/u/rdcunha/models`.

## Quick start

Validate run matrices locally:

```bash
.venv/bin/python scripts/inspect_run_matrix.py configs/run_matrix_dev.csv --gpu a6000
.venv/bin/python scripts/inspect_run_matrix.py configs/run_matrix_main.csv --gpu a100
```

### Dev pipeline (validate → regression → smoke → dev array)

```bash
sbatch scripts/slurm/submit_phase3_pipeline.sbatch
```

Equivalent local launcher:

```bash
bash scripts/slurm/submit_phase3_pipeline.sh
```

### Main benchmark only (after dev passes)

```bash
sbatch --export=ALL,MEDSPEC_MAIN_ONLY=1 scripts/slurm/submit_phase3_pipeline.sbatch
```

This validates `data/medspec_mimic_main_500.jsonl` and queues the 10-run A100 array from `configs/run_matrix_main.csv`.

### Dev + main in one chain

```bash
sbatch --export=ALL,MEDSPEC_QUEUE_MAIN=1 scripts/slurm/submit_phase3_pipeline.sbatch
```

## Individual jobs

Validate dev subset:

```bash
SUBSET_PATH=data/medspec_mimic_dev.jsonl \
MIMIC_IMAGE_ROOT=/pasteur/u/rdcunha/data/mimic-cxr-jpg/2.1.0/files \
sbatch scripts/slurm/submit_validate_subset.sbatch
```

Smoke test model pairs on A6000:

```bash
sbatch --export=ALL,MEDSPEC_GPU_TYPE=a6000,MEDSPEC_ENFORCE_EAGER=1 \
  scripts/slurm/submit_smoke_test_pairs.sbatch
```

Dev inference array (5 conditions × 10 examples):

```bash
sbatch --array=1-5 --export=ALL,MEDSPEC_GPU_TYPE=a6000 \
  scripts/slurm/submit_inference_array.sbatch configs/run_matrix_dev.csv
```

Main inference array (500 studies × 10 conditions):

```bash
sbatch --array=1-10 --export=ALL,MEDSPEC_GPU_TYPE=a100 \
  scripts/slurm/submit_inference_array_a100.sbatch configs/run_matrix_main.csv
```

Single inference debug run:

```bash
RUN_ID=qwen3vl_2b_to_8b_dev_draft_image_target_image_a6000_bs1_k4 \
SUBSET_PATH=data/medspec_mimic_dev.jsonl \
SUBSET_ROLE=dev \
TARGET_MODEL=Qwen/Qwen3-VL-8B-Instruct \
DRAFT_MODEL=Qwen/Qwen3-VL-2B-Instruct \
CONDITION=draft_image_target_image \
NUM_SPECULATIVE_TOKENS=4 \
MAX_EXAMPLES=10 \
ENFORCE_EAGER=1 \
sbatch scripts/slurm/submit_inference.sbatch
```

## Run matrices

- `configs/run_matrix_dev.csv` — Tier 1 dev subset, A6000, 10 examples per condition
- `configs/run_matrix_main.csv` — 500-study main subset, A100, full runs

## Pipeline environment variables

| Variable | Effect |
| --- | --- |
| `MEDSPEC_MAIN_ONLY=1` | Main benchmark only (sets `SKIP_DEV` + `QUEUE_MAIN`) |
| `MEDSPEC_QUEUE_MAIN=1` | Queue main inference array |
| `MEDSPEC_SKIP_DEV=1` | Skip dev validation/smoke/dev array |
| `MEDSPEC_SKIP_VALIDATE=1` | Skip subset validation jobs |
| `MEDSPEC_REBUILD_SUBSET=1` | Rebuild MIMIC subsets first |

## Notes

- Inference jobs use `--resume --skip-existing` via `launch_inference_row.py`.
- Use `submit_inference_array.sbatch` for A6000 and `submit_inference_array_a100.sbatch` for A100.
- Evaluation Slurm jobs are deferred until Phase 4 CLIs exist.
