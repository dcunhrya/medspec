from __future__ import annotations

import json
from pathlib import Path

import pytest

from medspec.data.reports import parse_markdown_report_sections
from medspec.data.schema import SubsetRow
from medspec.inference.conditions import get_or_create_blank_image, resolve_inputs
from medspec.inference.outputs import (
    GenerationContext,
    build_generation_row,
    build_run_config,
    write_run_artifacts,
)
from medspec.inference.prompts import build_prompt_bundle, build_vllm_request, format_qwen3_vl_prompt
from medspec.inference.schema import GenerationRow, RunConfig
from medspec.inference.validation import validate_run_directory


def _example_row(**overrides) -> SubsetRow:
    base = dict(
        study_id="s00000001",
        subject_id="p00000001",
        dicom_id="dicom-a",
        split="test",
        image_rel_path="p00/p00000001/s00000001/a.jpg",
        image_path="/tmp/a.jpg",
        view_position="PA",
        clinical_indication="Fever",
        reference_findings="Clear lungs.",
        reference_impression="No acute process.",
        reference_report="Findings: Clear lungs.\n\nImpression: No acute process.",
        raw_report="raw",
        wrong_image_rel_path="p00/p00000002/s00000002/b.jpg",
        wrong_image_path="/tmp/b.jpg",
        wrong_image_study_id="s00000002",
        subset_role="dev",
    )
    base.update(overrides)
    return SubsetRow(**base)


@pytest.mark.parametrize(
    "condition,expected_target,expected_draft",
    [
        ("target_image_no_spec", "/tmp/a.jpg", None),
        ("target_noimage_no_spec", None, None),
        ("draft_image_target_image", "/tmp/a.jpg", "/tmp/a.jpg"),
        ("draft_noimage_target_image", "/tmp/a.jpg", None),
        ("draft_noimage_target_noimage", None, None),
        ("draft_wrongimage_target_image", "/tmp/a.jpg", "/tmp/b.jpg"),
        ("draft_blankimage_target_image", "/tmp/a.jpg", "blank"),
    ],
)
def test_resolve_inputs_image_paths(
    condition: str,
    expected_target: str | None,
    expected_draft: str | None,
    tmp_path: Path,
) -> None:
    row = _example_row()
    resolved = resolve_inputs(row, condition, assets_dir=tmp_path / "assets")
    assert resolved.target_image_path == expected_target
    if expected_draft == "blank":
        assert resolved.draft_image_path is not None
        assert resolved.draft_image_path.endswith(".jpg")
        assert "blank_" in Path(resolved.draft_image_path).name
    else:
        assert resolved.draft_image_path == expected_draft


def test_blank_image_cache(tmp_path: Path) -> None:
    assets_dir = tmp_path / "assets"
    first = get_or_create_blank_image(None, assets_dir=assets_dir)
    second = get_or_create_blank_image(None, assets_dir=assets_dir)
    assert first == second
    assert first.name == "blank_512x512.jpg"


def test_build_prompt_bundle_uses_report_template() -> None:
    row = _example_row()
    resolved = resolve_inputs(row, "target_image_no_spec", assets_dir=Path("/tmp/assets"))
    bundle = build_prompt_bundle(
        clinical_indication=row.clinical_indication,
        target_model="Qwen/Qwen3-VL-8B-Instruct",
        resolved=resolved,
    )
    assert "Clinical indication:" in bundle.user_text
    assert "Fever" in bundle.user_text
    assert bundle.prompt_id == "report_generation_v1"
    assert "<|vision_start|>" in bundle.formatted_prompt


def test_format_qwen3_vl_prompt_text_only() -> None:
    prompt = format_qwen3_vl_prompt("Hello", include_vision_tokens=False)
    assert "<|vision_start|>" not in prompt
    assert "Hello" in prompt


def test_parse_markdown_report_sections() -> None:
    text = (
        "**Findings:**\n"
        "The lungs are clear.\n\n"
        "**Impression:**\n"
        "No acute cardiopulmonary abnormality."
    )
    findings, impression = parse_markdown_report_sections(text)
    assert findings == "The lungs are clear."
    assert impression == "No acute cardiopulmonary abnormality."


class _FakeCompletion:
    text = "**Findings:** Normal.\n\n**Impression:** Normal."
    finish_reason = "stop"
    token_ids = [1, 2, 3]


class _FakeMetrics:
    num_prompt_tokens = 10
    num_generation_tokens = 3


class _FakeRequestOutput:
    outputs = [_FakeCompletion()]
    metrics = _FakeMetrics()


def test_build_generation_row_from_mock_vllm_output() -> None:
    row = _example_row()
    resolved = resolve_inputs(row, "target_image_no_spec", assets_dir=Path("/tmp/assets"))
    bundle = build_prompt_bundle(
        clinical_indication=row.clinical_indication,
        target_model="Qwen/Qwen3-VL-8B-Instruct",
        resolved=resolved,
    )
    generation = build_generation_row(
        row=row,
        context=GenerationContext(
            run_id="test_run",
            subset_role="dev",
            target_model="Qwen/Qwen3-VL-8B-Instruct",
            draft_model=None,
            condition="target_image_no_spec",
            num_speculative_tokens=0,
            batch_size=1,
            repeat_index=1,
            is_warmup=False,
        ),
        prompt_bundle=bundle,
        resolved=resolved,
        request_output=_FakeRequestOutput(),
        timing=None,
        speculative=None,
        error=None,
    )
    assert isinstance(generation, GenerationRow)
    assert generation.generated_findings == "Normal."
    assert generation.generated_impression == "Normal."
    assert generation.accepted_tokens is None


def test_build_run_config_serializes_speculative_config_with_dtype(tmp_path: Path) -> None:
    import json

    import torch

    dataset = tmp_path / "dev.jsonl"
    dataset.write_text('{"study_id":"s1"}\n', encoding="utf-8")
    config = build_run_config(
        run_id="spec_run",
        target_model="Qwen/Qwen3-VL-8B-Instruct",
        draft_model="Qwen/Qwen3-VL-2B-Instruct",
        condition="draft_image_target_image",
        dataset_path=dataset,
        command="python scripts/run_inference.py",
        sampling_params={"max_tokens": 256},
        speculative_config={
            "method": "draft_model",
            "model": "Qwen/Qwen3-VL-2B-Instruct",
            "target_model_config": {"dtype": torch.float16},
        },
        vllm_engine_args={"tensor_parallel_size": 1, "batch_size": 1},
        num_repeats=1,
        warmup_example_count=0,
    )
    json.dumps(config.to_dict())


def test_build_run_config_serializes(tmp_path: Path) -> None:
    dataset = tmp_path / "dev.jsonl"
    dataset.write_text('{"study_id":"s1"}\n', encoding="utf-8")
    config = build_run_config(
        run_id="test_run",
        target_model="Qwen/Qwen3-VL-8B-Instruct",
        draft_model=None,
        condition="target_image_no_spec",
        dataset_path=dataset,
        command="python scripts/run_inference.py",
        sampling_params={"max_tokens": 256},
        speculative_config=None,
        vllm_engine_args={"tensor_parallel_size": 1, "batch_size": 1},
        num_repeats=1,
        warmup_example_count=1,
    )
    payload = config.to_dict()
    assert payload["run_id"] == "test_run"
    assert payload["dataset_hash"]
    assert payload["python_version"]


def test_build_vllm_request_omits_image_for_no_image_target() -> None:
    row = _example_row()
    resolved = resolve_inputs(row, "target_noimage_no_spec", assets_dir=Path("/tmp/assets"))
    bundle = build_prompt_bundle(
        clinical_indication=row.clinical_indication,
        target_model="Qwen/Qwen3-VL-8B-Instruct",
        resolved=resolved,
    )
    request = build_vllm_request(bundle, resolved)
    assert "multi_modal_data" not in request
    assert "<|vision_start|>" not in request["prompt"]


def test_write_run_artifacts_excludes_warmup_from_timing_summary(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    warmup = GenerationRow(
        run_id="run",
        row_id="warmup",
        study_id="s1",
        subject_id="p1",
        dicom_id="d1",
        repeat_index=0,
        subset_role="dev",
        model_pair=None,
        target_model="Qwen/Qwen3-VL-8B-Instruct",
        draft_model=None,
        condition="target_image_no_spec",
        speculation_method=None,
        draft_visual_context="none",
        target_visual_context="correct_image",
        num_speculative_tokens=0,
        batch_size=1,
        prompt_id="report_generation_v1",
        prompt_version="v1",
        prompt="prompt",
        target_image_path="/tmp/a.jpg",
        target_image_rel_path="a.jpg",
        draft_image_path=None,
        draft_image_rel_path=None,
        wrong_image_study_id=None,
        generated_report="warmup",
        generated_findings=None,
        generated_impression=None,
        finish_reason="stop",
        num_prompt_tokens=1,
        num_generated_tokens=1,
        num_image_tokens=None,
        latency_total_ms=999.0,
        ttft_ms=None,
        prefill_ms=None,
        decode_ms=None,
        inter_token_latency_ms=None,
        tokens_per_second=None,
        accepted_tokens=None,
        proposed_tokens=None,
        acceptance_rate=None,
        mean_accepted_tokens_per_step=None,
        peak_gpu_memory_mb=None,
        cuda_device_name=None,
        is_warmup=True,
        error=None,
    )
    timed = GenerationRow(
        **{
            **warmup.to_dict(),
            "row_id": "timed",
            "repeat_index": 1,
            "is_warmup": False,
            "latency_total_ms": 100.0,
            "generated_report": "timed",
        }
    )
    config = RunConfig(
        run_id="run",
        medspec_git_commit=None,
        vllm_git_commit=None,
        vllm_branch=None,
        cuda_version=None,
        python_version="3.11",
        gpu_type=None,
        cuda_device_name=None,
        num_gpus=1,
        target_model="Qwen/Qwen3-VL-8B-Instruct",
        target_model_revision=None,
        draft_model=None,
        draft_model_revision=None,
        tensor_parallel_size=1,
        draft_tensor_parallel_size=None,
        speculative_config=None,
        sampling_params={"max_tokens": 256},
        prompt_id="report_generation_v1",
        prompt_version="v1",
        dataset_path=str(tmp_path / "dev.jsonl"),
        dataset_hash="abc",
        condition="target_image_no_spec",
        batch_size=1,
        num_repeats=1,
        warmup_example_count=1,
        command="test",
    )
    write_run_artifacts(
        run_dir,
        rows=[warmup, timed],
        run_config=config,
        validation_report={"passed": True},
    )
    summary = json.loads((run_dir / "timing_summary.json").read_text(encoding="utf-8"))
    assert summary["num_rows"] == 2
    assert summary["num_timed_rows"] == 1
    assert summary["median_latency_total_ms"] == 100.0


def test_validate_run_directory_flags_missing_draft_model(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "generations.jsonl").write_text(
        '{"run_id":"r","row_id":"x","study_id":"s1","subject_id":"p1",'
        '"dicom_id":"d1","repeat_index":1,"subset_role":"dev","model_pair":null,'
        '"target_model":"Qwen/Qwen3-VL-8B-Instruct","draft_model":"Qwen/Qwen3-VL-2B-Instruct",'
        '"condition":"target_image_no_spec","speculation_method":null,'
        '"draft_visual_context":"none","target_visual_context":"correct_image",'
        '"num_speculative_tokens":0,"batch_size":1,"prompt_id":"report_generation_v1",'
        '"prompt_version":"v1","prompt":"prompt","target_image_path":"/tmp/a.jpg",'
        '"target_image_rel_path":"a.jpg","draft_image_path":null,'
        '"draft_image_rel_path":null,"wrong_image_study_id":null,'
        '"generated_report":"report","generated_findings":null,'
        '"generated_impression":null,"finish_reason":"stop","num_prompt_tokens":1,'
        '"num_generated_tokens":1,"num_image_tokens":null,"latency_total_ms":1.0,'
        '"ttft_ms":null,"prefill_ms":null,"decode_ms":null,'
        '"inter_token_latency_ms":null,"tokens_per_second":null,'
        '"accepted_tokens":null,"proposed_tokens":null,"acceptance_rate":null,'
        '"mean_accepted_tokens_per_step":null,"peak_gpu_memory_mb":null,'
        '"cuda_device_name":null,"is_warmup":false,"error":null}\n',
        encoding="utf-8",
    )
    (run_dir / "run_config.json").write_text("{}", encoding="utf-8")
    (run_dir / "timing_summary.json").write_text("{}", encoding="utf-8")

    report = validate_run_directory(run_dir)
    assert report["passed"] is False
    assert any("draft_model" in error for error in report["errors"])
