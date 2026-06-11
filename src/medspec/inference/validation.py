"""Validate MedSpec inference output directories."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from medspec.data.visual_conditions import VISUAL_CONDITIONS
from medspec.inference.schema import REQUIRED_GENERATION_FIELDS, read_generations_jsonl


def validate_run_directory(run_dir: Path) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    errors: list[str] = []
    warnings: list[str] = []

    required_files = (
        "generations.jsonl",
        "run_config.json",
        "timing_summary.json",
        "validation_report.json",
    )
    for filename in required_files:
        if not (run_dir / filename).is_file():
            errors.append(f"missing required file: {filename}")

    rows: list[dict[str, Any]] = []
    generations_path = run_dir / "generations.jsonl"
    if generations_path.is_file():
        try:
            rows = read_generations_jsonl(generations_path)
        except ValueError as exc:
            errors.append(str(exc))

    for index, row in enumerate(rows, start=1):
        prefix = f"row {index} ({row.get('row_id', 'unknown')}):"
        missing = REQUIRED_GENERATION_FIELDS - row.keys()
        if missing:
            errors.append(f"{prefix} missing fields: {sorted(missing)}")
            continue
        errors.extend(_validate_row_invariants(row, prefix=prefix, warnings=warnings))

    passed = not errors
    return {
        "passed": passed,
        "run_dir": str(run_dir),
        "num_rows": len(rows),
        "num_errors": len(errors),
        "errors": errors[:50],
        "warnings": warnings[:50],
    }


def _validate_row_invariants(
    row: dict[str, Any],
    *,
    prefix: str,
    warnings: list[str],
) -> list[str]:
    errors: list[str] = []
    condition_name = str(row.get("condition", ""))
    condition = VISUAL_CONDITIONS.get(condition_name)
    if condition is None:
        errors.append(f"{prefix} unknown condition {condition_name!r}")
        return errors

    draft_model = row.get("draft_model")
    if condition.uses_speculative_decoding:
        if not draft_model:
            errors.append(f"{prefix} speculative condition missing draft_model")
        if row.get("speculation_method") != "draft_model":
            errors.append(f"{prefix} speculative condition must use draft_model")
        if row.get("num_speculative_tokens") in (None, 0):
            errors.append(f"{prefix} speculative condition missing num_speculative_tokens")
    elif draft_model is not None:
        errors.append(f"{prefix} non-speculative condition must have draft_model=null")
    elif row.get("speculation_method") is not None:
        errors.append(f"{prefix} non-speculative condition must have speculation_method=null")

    if not condition.uses_speculative_decoding:
        for field in (
            "accepted_tokens",
            "proposed_tokens",
            "acceptance_rate",
            "mean_accepted_tokens_per_step",
        ):
            if row.get(field) is not None:
                errors.append(f"{prefix} {field} must be null for non-speculative runs")

    expected_target = condition.target_input
    expected_draft = condition.draft_input or "none"
    if row.get("target_visual_context") != expected_target:
        errors.append(
            f"{prefix} target_visual_context expected {expected_target}, "
            f"got {row.get('target_visual_context')!r}"
        )
    if row.get("draft_visual_context") != expected_draft:
        errors.append(
            f"{prefix} draft_visual_context expected {expected_draft}, "
            f"got {row.get('draft_visual_context')!r}"
        )

    if row.get("batch_size") != 1:
        errors.append(f"{prefix} batch_size must be 1 for Phase 2")

    if row.get("is_warmup") and row.get("error"):
        warnings.append(f"{prefix} warmup row also has error set")

    if row.get("error"):
        if row.get("generated_report"):
            warnings.append(f"{prefix} failed row has generated_report")
    elif not row.get("generated_report"):
        warnings.append(f"{prefix} successful row missing generated_report")

    if (
        row.get("generated_report")
        and row.get("generated_findings") is None
        and row.get("generated_impression") is None
    ):
        warnings.append(f"{prefix} could not parse findings/impression sections")

    return errors
