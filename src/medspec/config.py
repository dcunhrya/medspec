"""Shared repository conventions for MedSpec-Bench."""

from __future__ import annotations

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parents[1]

DATA_DIR = REPO_ROOT / "data"
OUTPUTS_DIR = REPO_ROOT / "outputs"
RESULTS_DIR = REPO_ROOT / "results"
SLURM_LOGS_DIR = REPO_ROOT / "slurm_logs"
MODEL_CACHE_DIR = Path("/pasteur/u/rdcunha/models")

SUPPORTED_GPUS = ("a6000", "h200", "a100", "l40s")

DEFAULT_MODEL_IDS = {
    "general_draft": "Qwen/Qwen3-VL-2B-Instruct",
    "general_target": "Qwen/Qwen3-VL-8B-Instruct",
    "medical_draft": "OctoMed/OctoMed-4B",
    "medical_target": "OctoMed/OctoMed-8B",
}


def ensure_runtime_directories() -> None:
    """Create local artifact directories used by scripts and Slurm jobs."""
    for path in (DATA_DIR, OUTPUTS_DIR, RESULTS_DIR, SLURM_LOGS_DIR, MODEL_CACHE_DIR):
        path.mkdir(parents=True, exist_ok=True)


def slurm_log_paths(job_name: str) -> tuple[Path, Path]:
    """Return stdout and stderr paths for a Slurm job name."""
    stdout = SLURM_LOGS_DIR / f"{job_name}-%j-out.txt"
    stderr = SLURM_LOGS_DIR / f"{job_name}-%j-err.txt"
    return stdout, stderr


def run_output_dir(run_id: str) -> Path:
    """Return the raw inference artifact directory for a run ID."""
    return OUTPUTS_DIR / run_id


def run_results_dir(run_id: str) -> Path:
    """Return the evaluation and analysis artifact directory for a run ID."""
    return RESULTS_DIR / run_id
