"""Stable JSONL schema for MedSpec inference outputs."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

PROMPT_ID = "report_generation_v1"
PROMPT_VERSION = "v1"
DEFAULT_MAX_NEW_TOKENS = 256
DEFAULT_NUM_SPECULATIVE_TOKENS = 4
DEFAULT_BATCH_SIZE = 1


@dataclass(slots=True)
class GenerationRow:
    """One study-level inference result."""

    run_id: str
    row_id: str
    study_id: str
    subject_id: str
    dicom_id: str
    repeat_index: int

    subset_role: str
    model_pair: str | None
    target_model: str
    draft_model: str | None

    condition: str
    speculation_method: str | None
    draft_visual_context: str
    target_visual_context: str
    num_speculative_tokens: int
    batch_size: int

    prompt_id: str
    prompt_version: str
    prompt: str

    target_image_path: str | None
    target_image_rel_path: str | None
    draft_image_path: str | None
    draft_image_rel_path: str | None
    wrong_image_study_id: str | None

    generated_report: str | None
    generated_findings: str | None
    generated_impression: str | None
    finish_reason: str | None

    num_prompt_tokens: int | None
    num_generated_tokens: int | None
    num_image_tokens: int | None

    latency_total_ms: float | None
    ttft_ms: float | None
    prefill_ms: float | None
    decode_ms: float | None
    inter_token_latency_ms: float | None
    tokens_per_second: float | None

    accepted_tokens: int | None
    proposed_tokens: int | None
    acceptance_rate: float | None
    mean_accepted_tokens_per_step: float | None

    peak_gpu_memory_mb: float | None
    cuda_device_name: str | None
    is_warmup: bool
    error: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


REQUIRED_GENERATION_FIELDS = frozenset(GenerationRow.__dataclass_fields__)


def write_generations_jsonl(rows: Iterable[GenerationRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row.to_dict(), sort_keys=True) + "\n")


def read_generations_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid generations JSONL row {line_number}: {exc}"
                ) from exc
    return rows


@dataclass(slots=True)
class RunConfig:
    """Run-level metadata persisted alongside generations."""

    run_id: str
    medspec_git_commit: str | None
    vllm_git_commit: str | None
    vllm_branch: str | None
    cuda_version: str | None
    python_version: str
    gpu_type: str | None
    cuda_device_name: str | None
    num_gpus: int
    target_model: str
    target_model_revision: str | None
    draft_model: str | None
    draft_model_revision: str | None
    tensor_parallel_size: int
    draft_tensor_parallel_size: int | None
    speculative_config: dict[str, Any] | None
    sampling_params: dict[str, Any]
    prompt_id: str
    prompt_version: str
    dataset_path: str
    dataset_hash: str
    condition: str
    batch_size: int
    num_repeats: int
    warmup_example_count: int
    command: str
    vllm_engine_args: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
