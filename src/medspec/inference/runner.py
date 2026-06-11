"""Execute MedSpec inference over subset JSONL rows."""

from __future__ import annotations

import shlex
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from medspec.data.schema import SubsetRow
from medspec.inference.conditions import ResolvedInputs, get_condition, resolve_inputs
from medspec.inference.env import ensure_runtime_env
from medspec.inference.logging import append_warning, configure_run_logging, read_warnings
from medspec.inference.outputs import (
    GenerationContext,
    build_generation_row,
    build_run_config,
    write_run_artifacts,
)
from medspec.inference.prompts import build_prompt_bundle, build_vllm_request
from medspec.inference.schema import DEFAULT_BATCH_SIZE, DEFAULT_NUM_SPECULATIVE_TOKENS, write_json
from medspec.inference.timing import TimingSample, peak_gpu_memory_mb, reset_peak_gpu_memory
from medspec.inference.validation import validate_run_directory
from medspec.inference.vllm_client import MedSpecVLLMClient, VLLMEngineConfig


@dataclass(slots=True)
class InferenceJobResult:
    rows: list[Any]
    num_success: int
    num_failed: int
    load_time_s: float
    acceptance_metrics_seen: bool
    validation_report: dict[str, Any]


def run_inference_job(
    *,
    subset_rows: list[SubsetRow],
    run_dir: Path,
    target_model: str,
    draft_model: str | None,
    condition: str,
    subset_role: str,
    run_id: str | None = None,
    target_model_revision: str | None = None,
    draft_model_revision: str | None = None,
    num_speculative_tokens: int = DEFAULT_NUM_SPECULATIVE_TOKENS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_new_tokens: int = 256,
    repeats: int = 1,
    warmup: bool = True,
    tensor_parallel_size: int = 1,
    draft_tensor_parallel_size: int | None = None,
    gpu_memory_utilization: float = 0.9,
    allowed_local_media_path: str | None = None,
    enforce_eager: bool = False,
    max_model_len: int = 4096,
    max_num_batched_tokens: int | None = None,
    quantization: str | None = None,
    command: str | None = None,
    dataset_path: Path | None = None,
) -> InferenceJobResult:
    if batch_size != 1:
        raise ValueError("Phase 2 supports batch_size=1 only")
    if repeats < 1:
        raise ValueError("repeats must be >= 1")

    condition_obj = get_condition(condition)
    if condition_obj.uses_speculative_decoding and not draft_model:
        raise ValueError(f"Condition {condition} requires draft_model")

    resolved_run_id = run_id or run_dir.name
    ensure_runtime_env()
    logger = configure_run_logging(run_dir)
    warnings: list[str] = []

    effective_spec_tokens = num_speculative_tokens if draft_model else 0

    client = MedSpecVLLMClient(
        VLLMEngineConfig(
            target_model=target_model,
            draft_model=draft_model,
            condition=condition,
            target_model_revision=target_model_revision,
            draft_model_revision=draft_model_revision,
            num_speculative_tokens=num_speculative_tokens,
            max_new_tokens=max_new_tokens,
            tensor_parallel_size=tensor_parallel_size,
            draft_tensor_parallel_size=draft_tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            batch_size=batch_size,
            allowed_local_media_path=allowed_local_media_path,
            enforce_eager=enforce_eager,
            max_model_len=max_model_len,
            max_num_batched_tokens=max_num_batched_tokens,
            quantization=quantization,
        )
    )
    engine = None
    try:
        engine = client.load()
        logger.info(
            "Loaded target model %s in %.2fs",
            target_model,
            engine.load_time_s,
        )

        all_rows: list[Any] = []
        acceptance_metrics_seen = False

        if warmup and subset_rows:
            warmup_row = subset_rows[0]
            logger.info("Running warmup generation for study %s", warmup_row.study_id)
            all_rows.append(
                _generate_one(
                    client=client,
                    row=warmup_row,
                    context=GenerationContext(
                        run_id=resolved_run_id,
                        subset_role=subset_role,
                        target_model=target_model,
                        draft_model=draft_model,
                        condition=condition,
                        num_speculative_tokens=effective_spec_tokens,
                        batch_size=batch_size,
                        repeat_index=0,
                        is_warmup=True,
                    ),
                    warnings=warnings,
                )
            )

        for repeat_index in range(1, repeats + 1):
            for row in subset_rows:
                generation_row = _generate_one(
                    client=client,
                    row=row,
                    context=GenerationContext(
                        run_id=resolved_run_id,
                        subset_role=subset_role,
                        target_model=target_model,
                        draft_model=draft_model,
                        condition=condition,
                        num_speculative_tokens=effective_spec_tokens,
                        batch_size=batch_size,
                        repeat_index=repeat_index,
                        is_warmup=False,
                    ),
                    warnings=warnings,
                )
                if (
                    not generation_row.is_warmup
                    and generation_row.acceptance_rate is not None
                ):
                    acceptance_metrics_seen = True
                all_rows.append(generation_row)
    finally:
        client.shutdown()

    if engine is None:
        raise RuntimeError("Failed to load vLLM engine")

    for warning in warnings:
        append_warning(run_dir, warning)
        logger.warning(warning)

    cmd = command or " ".join(shlex.quote(part) for part in sys.argv)
    dataset = dataset_path or Path("unknown")
    run_config = build_run_config(
        run_id=resolved_run_id,
        target_model=target_model,
        draft_model=draft_model,
        condition=condition,
        dataset_path=dataset,
        command=cmd,
        sampling_params={
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": max_new_tokens,
        },
        speculative_config=engine.speculative_config,
        vllm_engine_args=engine.engine_args,
        num_repeats=repeats,
        warmup_example_count=1 if warmup and subset_rows else 0,
        target_model_revision=target_model_revision,
        draft_model_revision=draft_model_revision,
        draft_tensor_parallel_size=draft_tensor_parallel_size,
        warnings=warnings + read_warnings(run_dir),
    )
    write_run_artifacts(
        run_dir,
        rows=all_rows,
        run_config=run_config,
        validation_report={"passed": False, "pending": True},
    )
    validation_report = validate_run_directory(run_dir)
    write_json(run_dir / "validation_report.json", validation_report)

    num_failed = sum(1 for row in all_rows if row.error and not row.is_warmup)
    num_success = sum(
        1 for row in all_rows if not row.error and not row.is_warmup
    )
    return InferenceJobResult(
        rows=all_rows,
        num_success=num_success,
        num_failed=num_failed,
        load_time_s=engine.load_time_s,
        acceptance_metrics_seen=acceptance_metrics_seen,
        validation_report=validation_report,
    )


def _generate_one(
    *,
    client: MedSpecVLLMClient,
    row: SubsetRow,
    context: GenerationContext,
    warnings: list[str],
) -> Any:
    try:
        resolved = resolve_inputs(row, context.condition)
        if resolved.draft_image_routing == "draft_image_metadata_only":
            warnings.append(
                f"Study {row.study_id}: draft image path recorded but vLLM uses "
                "target image routing for this request"
            )
        prompt_bundle = build_prompt_bundle(
            clinical_indication=row.clinical_indication,
            target_model=context.target_model,
            resolved=resolved,
        )
        request = build_vllm_request(prompt_bundle, resolved)
        reset_peak_gpu_memory()
        request_output, timing, speculative = client.generate_with_metrics(request)
        if context.draft_model and not _has_acceptance_metrics(speculative):
            warnings.append(
                f"Study {row.study_id}: speculative acceptance metrics unavailable"
            )
        if timing.latency_total_ms <= 0:
            timing = TimingSample(latency_total_ms=0.0)
        return build_generation_row(
            row=row,
            context=context,
            prompt_bundle=prompt_bundle,
            resolved=resolved,
            request_output=request_output,
            timing=timing,
            speculative=speculative,
            error=None,
            peak_memory_mb=peak_gpu_memory_mb(),
        )
    except Exception as exc:
        warnings.append(f"Study {row.study_id} failed: {exc}")
        try:
            resolved = resolve_inputs(row, context.condition)
            prompt_bundle = build_prompt_bundle(
                clinical_indication=row.clinical_indication,
                target_model=context.target_model,
                resolved=resolved,
            )
        except Exception:
            resolved = _fallback_resolved_inputs(context.condition)
            prompt_bundle = build_prompt_bundle(
                clinical_indication=row.clinical_indication,
                target_model=context.target_model,
                resolved=resolved,
            )
        return build_generation_row(
            row=row,
            context=context,
            prompt_bundle=prompt_bundle,
            resolved=resolved,
            request_output=None,
            timing=None,
            speculative=None,
            error=str(exc),
            peak_memory_mb=peak_gpu_memory_mb(),
        )


def _has_acceptance_metrics(speculative: Any | None) -> bool:
    if speculative is None:
        return False
    return any(
        getattr(speculative, field) is not None
        for field in (
            "accepted_tokens",
            "proposed_tokens",
            "acceptance_rate",
            "mean_accepted_tokens_per_step",
        )
    )


def _fallback_resolved_inputs(condition_name: str) -> ResolvedInputs:
    condition = get_condition(condition_name)
    return ResolvedInputs(
        condition=condition,
        target_image_path=None,
        target_image_rel_path=None,
        draft_image_path=None,
        draft_image_rel_path=None,
        target_visual_context=condition.target_input,
        draft_visual_context=condition.draft_input or "none",
        wrong_image_study_id=None,
        draft_image_routing="unresolved_error",
    )
