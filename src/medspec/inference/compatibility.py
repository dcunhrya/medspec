"""Model-pair compatibility checks for MedSpec smoke tests."""

from __future__ import annotations

import csv
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from medspec.data.schema import SubsetRow, write_jsonl
from medspec.inference.conditions import get_condition
from medspec.inference.model_pairs import MODEL_PAIRS, ModelPairConfig
from medspec.inference.timing import peak_gpu_memory_mb
from medspec.inference.tokenizer_utils import (
    ensure_tokenizer_config_compatible,
    is_extra_special_tokens_list_error,
    load_auto_tokenizer,
)


@dataclass(slots=True)
class CompatibilityResult:
    draft_model: str | None
    target_model: str
    condition: str
    tokenizer_compatible: bool | None
    vocab_compatible: bool | None
    target_multimodal: bool | None
    draft_multimodal: bool | None
    target_loads: bool
    draft_loads: bool
    speculation_enabled: bool
    peak_gpu_memory_mb: float | None
    model_load_time_s: float | None
    smoke_generation_ok: bool
    acceptance_metrics_available: bool | None
    recommended_status: str
    failure_stage: str | None
    notes: str


def check_tokenizer_compatibility(
    draft_model: str,
    target_model: str,
) -> tuple[bool | None, bool | None, str]:
    try:
        import transformers  # noqa: F401
    except ImportError:
        return None, None, "transformers not installed"

    notes: list[str] = []
    for model_id in (draft_model, target_model):
        if ensure_tokenizer_config_compatible(model_id):
            notes.append(
                f"Patched list-format extra_special_tokens in cache for {model_id}"
            )

    try:
        draft_tok = load_auto_tokenizer(draft_model)
        target_tok = load_auto_tokenizer(target_model)
    except Exception as exc:
        if is_extra_special_tokens_list_error(exc):
            note = (
                "AutoTokenizer compatibility check skipped after cache patch; "
                "continuing with vLLM load-only smoke test. "
                f"Original error: {exc}"
            )
            if notes:
                note = f"{' '.join(notes)} {note}"
            return None, None, note
        note = f"tokenizer load failed: {exc}"
        if notes:
            note = f"{' '.join(notes)} {note}"
        return None, None, note

    tokenizer_compatible = type(draft_tok) is type(target_tok) and getattr(
        draft_tok, "vocab_size", None
    ) == getattr(target_tok, "vocab_size", None)
    vocab_compatible = getattr(draft_tok, "vocab_size", None) == getattr(
        target_tok, "vocab_size", None
    )
    note = " ".join(notes)
    return tokenizer_compatible, vocab_compatible, note


def run_pair_smoke(
    pair: ModelPairConfig,
    *,
    subset_rows: list[SubsetRow],
    baseline_condition: str = "target_image_no_spec",
    speculative_condition: str = "draft_image_target_image",
    max_new_tokens: int = 32,
    enforce_eager: bool = False,
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.9,
) -> list[CompatibilityResult]:
    results: list[CompatibilityResult] = []
    example_rows = subset_rows[:1]
    if not example_rows:
        raise ValueError("Smoke test requires at least one subset row")

    tokenizer_compatible: bool | None = None
    vocab_compatible: bool | None = None
    notes = ""
    if pair.draft_model:
        tokenizer_compatible, vocab_compatible, note = check_tokenizer_compatibility(
            pair.draft_model,
            pair.target_model,
        )
        notes = note
    elif "OctoMed/" in pair.target_model:
        if ensure_tokenizer_config_compatible(pair.target_model):
            notes = (
                f"Patched list-format extra_special_tokens in cache for "
                f"{pair.target_model}"
            )

    baseline_result = _run_condition_smoke(
        pair=pair,
        rows=example_rows,
        condition=baseline_condition,
        draft_model=None,
        max_new_tokens=max_new_tokens,
        enforce_eager=enforce_eager,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        tokenizer_compatible=tokenizer_compatible,
        vocab_compatible=vocab_compatible,
        notes=notes,
    )
    results.append(baseline_result)

    if pair.draft_model:
        spec_condition = speculative_condition
        if pair.cross_domain:
            spec_condition = "draft_noimage_target_image"
        spec_result = _run_condition_smoke(
            pair=pair,
            rows=example_rows,
            condition=spec_condition,
            draft_model=pair.draft_model,
            max_new_tokens=max_new_tokens,
            enforce_eager=enforce_eager,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            tokenizer_compatible=tokenizer_compatible,
            vocab_compatible=vocab_compatible,
            notes=notes,
        )
        results.append(spec_result)

    return results


def _run_condition_smoke(
    *,
    pair: ModelPairConfig,
    rows: list[SubsetRow],
    condition: str,
    draft_model: str | None,
    max_new_tokens: int,
    enforce_eager: bool,
    max_model_len: int,
    gpu_memory_utilization: float,
    tokenizer_compatible: bool | None,
    vocab_compatible: bool | None,
    notes: str,
) -> CompatibilityResult:
    from medspec.inference.runner import run_inference_job

    condition_obj = get_condition(condition)
    speculation_enabled = condition_obj.uses_speculative_decoding
    failure_stage: str | None = None
    target_loads = False
    draft_loads = False
    smoke_generation_ok = False
    acceptance_metrics_available: bool | None = None
    load_time_s: float | None = None
    peak_mem: float | None = None
    local_notes = notes

    if pair.cross_domain and (tokenizer_compatible is False or vocab_compatible is False):
        return CompatibilityResult(
            draft_model=draft_model,
            target_model=pair.target_model,
            condition=condition,
            tokenizer_compatible=tokenizer_compatible,
            vocab_compatible=vocab_compatible,
            target_multimodal=None,
            draft_multimodal=None,
            target_loads=False,
            draft_loads=False,
            speculation_enabled=speculation_enabled,
            peak_gpu_memory_mb=None,
            model_load_time_s=None,
            smoke_generation_ok=False,
            acceptance_metrics_available=None,
            recommended_status="not_recommended",
            failure_stage="tokenizer",
            notes=(local_notes + " cross-domain tokenizer/vocab mismatch").strip(),
        )

    import tempfile

    with tempfile.TemporaryDirectory(prefix="medspec_smoke_") as tmp:
        tmp_path = Path(tmp)
        out_dir = tmp_path / f"{pair.pair_id}_{condition}"
        dataset_path = tmp_path / "smoke_subset.jsonl"
        write_jsonl(rows, dataset_path)
        start = time.perf_counter()
        try:
            result = run_inference_job(
                subset_rows=rows,
                run_dir=out_dir,
                target_model=pair.target_model,
                draft_model=draft_model,
                condition=condition,
                subset_role=rows[0].subset_role,
                max_new_tokens=max_new_tokens,
                repeats=1,
                warmup=False,
                enforce_eager=enforce_eager,
                max_model_len=max_model_len,
                gpu_memory_utilization=gpu_memory_utilization,
                dataset_path=dataset_path,
            )
            load_time_s = result.load_time_s
            target_loads = True
            draft_loads = draft_model is None or speculation_enabled
            smoke_generation_ok = result.num_success > 0
            peak_mem = peak_gpu_memory_mb()
            if speculation_enabled:
                acceptance_metrics_available = result.acceptance_metrics_seen
            recommended = "recommended" if smoke_generation_ok else "failed"
        except Exception as exc:
            failure_stage = "load" if load_time_s is None else "generate"
            local_notes = f"{local_notes} {exc}".strip()
            recommended = "not_recommended" if pair.cross_domain else "failed"
            return CompatibilityResult(
                draft_model=draft_model,
                target_model=pair.target_model,
                condition=condition,
                tokenizer_compatible=tokenizer_compatible,
                vocab_compatible=vocab_compatible,
                target_multimodal=True,
                draft_multimodal=draft_model is not None,
                target_loads=target_loads,
                draft_loads=draft_loads,
                speculation_enabled=speculation_enabled,
                peak_gpu_memory_mb=peak_mem,
                model_load_time_s=load_time_s,
                smoke_generation_ok=False,
                acceptance_metrics_available=acceptance_metrics_available,
                recommended_status=recommended,
                failure_stage=failure_stage,
                notes=local_notes,
            )
        finally:
            elapsed = time.perf_counter() - start
            if load_time_s is None:
                load_time_s = elapsed

    return CompatibilityResult(
        draft_model=draft_model,
        target_model=pair.target_model,
        condition=condition,
        tokenizer_compatible=tokenizer_compatible,
        vocab_compatible=vocab_compatible,
        target_multimodal=True,
        draft_multimodal=draft_model is not None,
        target_loads=target_loads,
        draft_loads=draft_loads,
        speculation_enabled=speculation_enabled,
        peak_gpu_memory_mb=peak_mem,
        model_load_time_s=load_time_s,
        smoke_generation_ok=smoke_generation_ok,
        acceptance_metrics_available=acceptance_metrics_available,
        recommended_status=recommended,
        failure_stage=failure_stage,
        notes=local_notes,
    )


def write_compatibility_csv(results: list[CompatibilityResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not results:
        return
    fieldnames = list(asdict(results[0]).keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow(asdict(result))


def smoke_all_pairs(
    subset_rows: list[SubsetRow],
    *,
    pair_ids: list[str] | None = None,
    max_new_tokens: int = 32,
    enforce_eager: bool = False,
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.9,
) -> list[CompatibilityResult]:
    selected = pair_ids or list(MODEL_PAIRS)
    all_results: list[CompatibilityResult] = []
    for pair_id in selected:
        pair = MODEL_PAIRS[pair_id]
        all_results.extend(
            run_pair_smoke(
                pair,
                subset_rows=subset_rows,
                max_new_tokens=max_new_tokens,
                enforce_eager=enforce_eager,
                max_model_len=max_model_len,
                gpu_memory_utilization=gpu_memory_utilization,
            )
        )
    return all_results
