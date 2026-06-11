"""Normalize vLLM outputs into MedSpec generation rows."""

from __future__ import annotations

import hashlib
import json
import platform
import statistics
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from medspec.config import REPO_ROOT
from medspec.data.reports import parse_markdown_report_sections
from medspec.data.schema import SubsetRow
from medspec.inference.conditions import ResolvedInputs
from medspec.inference.model_pairs import resolve_model_pair
from medspec.inference.prompts import PromptBundle
from medspec.inference.schema import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_NUM_SPECULATIVE_TOKENS,
    GenerationRow,
    RunConfig,
    write_generations_jsonl,
    write_json,
)
from medspec.inference.timing import (
    SpeculativeMetrics,
    TimingSample,
    cuda_device_name,
    peak_gpu_memory_mb,
    summarize_timings,
)


@dataclass(frozen=True, slots=True)
class GenerationContext:
    run_id: str
    subset_role: str
    target_model: str
    draft_model: str | None
    condition: str
    num_speculative_tokens: int
    batch_size: int
    repeat_index: int
    is_warmup: bool


def build_generation_row(
    *,
    row: SubsetRow,
    context: GenerationContext,
    prompt_bundle: PromptBundle,
    resolved: ResolvedInputs,
    request_output: Any | None,
    timing: TimingSample | None,
    speculative: SpeculativeMetrics | None,
    error: str | None,
    peak_memory_mb: float | None = None,
) -> GenerationRow:
    generated_report: str | None = None
    generated_findings: str | None = None
    generated_impression: str | None = None
    finish_reason: str | None = None
    num_prompt_tokens: int | None = None
    num_generated_tokens: int | None = None

    if request_output is not None and error is None:
        outputs = getattr(request_output, "outputs", None) or []
        if outputs:
            completion = outputs[0]
            generated_report = getattr(completion, "text", None)
            finish_reason = str(getattr(completion, "finish_reason", "") or "") or None
            token_ids = getattr(completion, "token_ids", None)
            if token_ids is not None:
                num_generated_tokens = len(token_ids)
        if generated_report:
            findings, impression = parse_markdown_report_sections(generated_report)
            generated_findings = findings
            generated_impression = impression

        metrics = getattr(request_output, "metrics", None)
        if metrics is not None:
            num_prompt_tokens = getattr(metrics, "num_prompt_tokens", None)

    model_pair = resolve_model_pair(
        target_model=context.target_model,
        draft_model=context.draft_model,
    )
    speculation_method = "draft_model" if context.draft_model else None
    row_id = (
        f"{row.study_id}_{model_pair or 'baseline'}_{context.condition}"
        f"_r{context.repeat_index}"
    )

    timing_sample = timing or TimingSample(latency_total_ms=0.0)
    spec = speculative or SpeculativeMetrics(None, None, None, None)

    return GenerationRow(
        run_id=context.run_id,
        row_id=row_id,
        study_id=row.study_id,
        subject_id=row.subject_id,
        dicom_id=row.dicom_id,
        repeat_index=context.repeat_index,
        subset_role=context.subset_role,
        model_pair=model_pair,
        target_model=context.target_model,
        draft_model=context.draft_model,
        condition=context.condition,
        speculation_method=speculation_method,
        draft_visual_context=str(resolved.draft_visual_context),
        target_visual_context=str(resolved.target_visual_context),
        num_speculative_tokens=context.num_speculative_tokens,
        batch_size=context.batch_size,
        prompt_id=prompt_bundle.prompt_id,
        prompt_version=prompt_bundle.prompt_version,
        prompt=prompt_bundle.user_text,
        target_image_path=resolved.target_image_path,
        target_image_rel_path=resolved.target_image_rel_path,
        draft_image_path=resolved.draft_image_path,
        draft_image_rel_path=resolved.draft_image_rel_path,
        wrong_image_study_id=resolved.wrong_image_study_id,
        generated_report=generated_report,
        generated_findings=generated_findings,
        generated_impression=generated_impression,
        finish_reason=finish_reason,
        num_prompt_tokens=num_prompt_tokens,
        num_generated_tokens=num_generated_tokens,
        num_image_tokens=None,
        latency_total_ms=timing_sample.latency_total_ms,
        ttft_ms=timing_sample.ttft_ms,
        prefill_ms=timing_sample.prefill_ms,
        decode_ms=timing_sample.decode_ms,
        inter_token_latency_ms=timing_sample.inter_token_latency_ms,
        tokens_per_second=timing_sample.tokens_per_second,
        accepted_tokens=spec.accepted_tokens,
        proposed_tokens=spec.proposed_tokens,
        acceptance_rate=spec.acceptance_rate,
        mean_accepted_tokens_per_step=spec.mean_accepted_tokens_per_step,
        peak_gpu_memory_mb=peak_memory_mb if peak_memory_mb is not None else peak_gpu_memory_mb(),
        cuda_device_name=cuda_device_name(),
        is_warmup=context.is_warmup,
        error=error,
    )


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def build_run_config(
    *,
    run_id: str,
    target_model: str,
    draft_model: str | None,
    condition: str,
    dataset_path: Path,
    command: str,
    sampling_params: dict[str, Any],
    speculative_config: dict[str, Any] | None,
    vllm_engine_args: dict[str, Any],
    num_repeats: int,
    warmup_example_count: int,
    target_model_revision: str | None = None,
    draft_model_revision: str | None = None,
    draft_tensor_parallel_size: int | None = None,
    warnings: list[str] | None = None,
) -> RunConfig:
    return RunConfig(
        run_id=run_id,
        medspec_git_commit=_git_commit(REPO_ROOT),
        vllm_git_commit=_git_commit(REPO_ROOT / "vllm"),
        vllm_branch=_git_branch(REPO_ROOT / "vllm"),
        cuda_version=_cuda_version(),
        python_version=platform.python_version(),
        gpu_type=None,
        cuda_device_name=cuda_device_name(),
        num_gpus=1,
        target_model=target_model,
        target_model_revision=target_model_revision,
        draft_model=draft_model,
        draft_model_revision=draft_model_revision,
        tensor_parallel_size=int(vllm_engine_args.get("tensor_parallel_size", 1)),
        draft_tensor_parallel_size=draft_tensor_parallel_size,
        speculative_config=_json_safe(speculative_config) if speculative_config else None,
        sampling_params=sampling_params,
        prompt_id="report_generation_v1",
        prompt_version="v1",
        dataset_path=str(dataset_path.resolve()),
        dataset_hash=_hash_file(dataset_path),
        condition=condition,
        batch_size=int(vllm_engine_args.get("batch_size", DEFAULT_BATCH_SIZE)),
        num_repeats=num_repeats,
        warmup_example_count=warmup_example_count,
        command=command,
        vllm_engine_args=_json_safe(vllm_engine_args),
        warnings=warnings or [],
    )


def write_run_artifacts(
    run_dir: Path,
    *,
    rows: list[GenerationRow],
    run_config: RunConfig,
    validation_report: dict[str, Any],
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    write_generations_jsonl(rows, run_dir / "generations.jsonl")
    write_json(run_dir / "run_config.json", _json_safe(run_config.to_dict()))
    write_json(run_dir / "validation_report.json", _json_safe(validation_report))

    non_warmup_rows = [row for row in rows if not row.is_warmup]
    timed_rows = [row for row in non_warmup_rows if row.error is None]
    timing_samples = [
        TimingSample(
            latency_total_ms=row.latency_total_ms or 0.0,
            ttft_ms=row.ttft_ms,
            prefill_ms=row.prefill_ms,
            decode_ms=row.decode_ms,
            tokens_per_second=row.tokens_per_second,
            inter_token_latency_ms=row.inter_token_latency_ms,
        )
        for row in timed_rows
    ]
    acceptance_rates = [
        row.acceptance_rate for row in timed_rows if row.acceptance_rate is not None
    ]
    accepted_per_step = [
        row.mean_accepted_tokens_per_step
        for row in timed_rows
        if row.mean_accepted_tokens_per_step is not None
    ]
    peak_memory_values = [
        row.peak_gpu_memory_mb
        for row in rows
        if row.peak_gpu_memory_mb is not None
    ]
    summary = summarize_timings(timing_samples)
    if acceptance_rates:
        summary["median_acceptance_rate"] = statistics.median(acceptance_rates)
    else:
        summary["median_acceptance_rate"] = None
    if accepted_per_step:
        summary["median_accepted_tokens_per_step"] = statistics.median(accepted_per_step)
    else:
        summary["median_accepted_tokens_per_step"] = None
    summary["peak_gpu_memory_mb"] = max(peak_memory_values) if peak_memory_values else None
    summary["num_rows"] = len(rows)
    summary["num_timed_rows"] = len(timed_rows)
    summary["num_failed_rows"] = sum(1 for row in non_warmup_rows if row.error)
    summary["failure_rate"] = (
        summary["num_failed_rows"] / len(non_warmup_rows) if non_warmup_rows else None
    )
    write_json(run_dir / "timing_summary.json", summary)


def _git_commit(path: Path) -> str | None:
    if not path.exists():
        return None
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def _git_branch(path: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--abbrev-ref", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def _cuda_version() -> str | None:
    try:
        import torch

        return torch.version.cuda
    except ImportError:
        return None


def _hash_file(path: Path) -> str:
    if not path.exists():
        return "missing"
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
