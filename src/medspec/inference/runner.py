"""Execute MedSpec inference over subset JSONL rows."""

from __future__ import annotations

import json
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
from medspec.inference.schema import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_NUM_SPECULATIVE_TOKENS,
    GenerationRow,
    read_generations_jsonl,
    write_json,
)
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
    resume: bool = False,
    skip_existing: bool = False,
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

    if skip_existing and _run_is_complete(run_dir):
        logger.info("Run %s already complete; skipping inference", resolved_run_id)
        validation_report = validate_run_directory(run_dir)
        existing_rows = _load_existing_rows(run_dir)
        num_failed = sum(
            1 for row in existing_rows if row.get("error") and not row.get("is_warmup")
        )
        num_success = sum(
            1
            for row in existing_rows
            if not row.get("error") and not row.get("is_warmup")
        )
        return InferenceJobResult(
            rows=[_dict_to_generation_row(row) for row in existing_rows],
            num_success=num_success,
            num_failed=num_failed,
            load_time_s=0.0,
            acceptance_metrics_seen=any(
                row.get("acceptance_rate") is not None
                for row in existing_rows
                if not row.get("is_warmup")
            ),
            validation_report=validation_report,
        )

    existing_rows = _load_existing_rows(run_dir) if resume or skip_existing else []
    existing_by_key = _index_benchmark_rows(existing_rows)
    pending: list[tuple[int, SubsetRow]] = []
    for repeat_index in range(1, repeats + 1):
        for row in subset_rows:
            key = _benchmark_key(row.study_id, repeat_index)
            existing_row = existing_by_key.get(key)
            if _should_skip_row(existing_row, resume=resume, skip_existing=skip_existing):
                continue
            pending.append((repeat_index, row))

    do_warmup = warmup and subset_rows and not _has_benchmark_rows(existing_rows)
    pending_keys = {
        _benchmark_key(row.study_id, repeat_index) for repeat_index, row in pending
    }
    kept_rows = _kept_existing_rows(existing_rows, pending_keys=pending_keys)

    if not pending and not do_warmup:
        logger.info("No pending rows for run %s", resolved_run_id)
        merged_rows = [_dict_to_generation_row(row) for row in kept_rows]
        validation_report = validate_run_directory(run_dir)
        if not validation_report.get("passed"):
            write_json(run_dir / "validation_report.json", validation_report)
        num_failed = sum(1 for row in merged_rows if row.error and not row.is_warmup)
        num_success = sum(
            1 for row in merged_rows if not row.error and not row.is_warmup
        )
        return InferenceJobResult(
            rows=merged_rows,
            num_success=num_success,
            num_failed=num_failed,
            load_time_s=0.0,
            acceptance_metrics_seen=any(
                row.acceptance_rate is not None
                for row in merged_rows
                if not row.is_warmup
            ),
            validation_report=validation_report,
        )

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

        if do_warmup:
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

        for repeat_index, row in pending:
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
        warmup_example_count=1 if do_warmup else 0,
        target_model_revision=target_model_revision,
        draft_model_revision=draft_model_revision,
        draft_tensor_parallel_size=draft_tensor_parallel_size,
        warnings=warnings + read_warnings(run_dir),
    )
    write_run_artifacts(
        run_dir,
        rows=[_dict_to_generation_row(row) for row in kept_rows] + all_rows,
        run_config=run_config,
        validation_report={"passed": False, "pending": True},
    )
    validation_report = validate_run_directory(run_dir)
    write_json(run_dir / "validation_report.json", validation_report)

    num_failed = sum(
        1
        for row in kept_rows + [row.to_dict() for row in all_rows]
        if row.get("error") and not row.get("is_warmup")
    )
    num_success = sum(
        1
        for row in kept_rows + [row.to_dict() for row in all_rows]
        if not row.get("error") and not row.get("is_warmup")
    )
    merged_result_rows = [_dict_to_generation_row(row) for row in kept_rows] + all_rows
    return InferenceJobResult(
        rows=merged_result_rows,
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


def _benchmark_key(study_id: str, repeat_index: int) -> tuple[str, int]:
    return (study_id, repeat_index)


def _load_existing_rows(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "generations.jsonl"
    if not path.is_file():
        return []
    return read_generations_jsonl(path)


def _run_is_complete(run_dir: Path) -> bool:
    report_path = run_dir / "validation_report.json"
    if not report_path.is_file():
        return False
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    return bool(report.get("passed"))


def _index_benchmark_rows(rows: list[dict[str, Any]]) -> dict[tuple[str, int], dict[str, Any]]:
    indexed: dict[tuple[str, int], dict[str, Any]] = {}
    for row in rows:
        if row.get("is_warmup"):
            continue
        key = _benchmark_key(str(row["study_id"]), int(row["repeat_index"]))
        indexed[key] = row
    return indexed


def _has_benchmark_rows(rows: list[dict[str, Any]]) -> bool:
    return any(not row.get("is_warmup") for row in rows)


def _should_skip_row(
    existing_row: dict[str, Any] | None,
    *,
    resume: bool,
    skip_existing: bool,
) -> bool:
    if existing_row is None:
        return False
    if existing_row.get("error"):
        return not resume
    return resume or skip_existing


def _kept_existing_rows(
    existing_rows: list[dict[str, Any]],
    *,
    pending_keys: set[tuple[str, int]],
) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for row in existing_rows:
        if row.get("is_warmup"):
            continue
        key = _benchmark_key(str(row["study_id"]), int(row["repeat_index"]))
        if key in pending_keys:
            continue
        kept.append(row)
    warmup_rows = [row for row in existing_rows if row.get("is_warmup")]
    return warmup_rows + kept


def _dict_to_generation_row(row: dict[str, Any]) -> GenerationRow:
    fields = GenerationRow.__dataclass_fields__
    return GenerationRow(**{name: row.get(name) for name in fields})
