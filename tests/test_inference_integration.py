from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import pytest

from PIL import Image

from medspec.data.schema import SubsetRow
from medspec.inference.runner import run_inference_job
from medspec.inference.timing import SpeculativeMetrics, TimingSample
from medspec.inference.validation import validate_run_directory


def _example_row(image_path: str = "/tmp/a.jpg") -> SubsetRow:
    return SubsetRow(
        study_id="s00000001",
        subject_id="p00000001",
        dicom_id="dicom-a",
        split="test",
        image_rel_path="p00/p00000001/s00000001/a.jpg",
        image_path=image_path,
        view_position="PA",
        clinical_indication="Fever",
        reference_findings="Clear lungs.",
        reference_impression="No acute process.",
        reference_report="Findings: Clear lungs.",
        raw_report="raw",
        subset_role="dev",
    )


class _FakeCompletion:
    text = "**Findings:** Clear lungs.\n\n**Impression:** No acute process."
    finish_reason = "stop"
    token_ids = [1, 2, 3, 4]


class _FakeMetrics:
    num_prompt_tokens = 12
    num_generation_tokens = 4
    e2e_latency = 0.5
    prefill_time = 0.2
    decode_time = 0.3
    mean_time_per_output_token = 0.05


class _FakeRequestOutput:
    outputs = [_FakeCompletion()]
    metrics = _FakeMetrics()


class _FakeEngine:
    load_time_s = 1.0
    speculative_config = {"method": "draft_model", "model": "draft", "num_speculative_tokens": 4}
    engine_args = {"tensor_parallel_size": 1, "batch_size": 1, "condition": "draft_image_target_image"}


def test_run_inference_job_writes_valid_artifacts_with_mocked_vllm(tmp_path: Path) -> None:
    run_dir = tmp_path / "mock_run"
    dataset = tmp_path / "dev.jsonl"
    dataset.write_text("{}\n", encoding="utf-8")
    image_path = tmp_path / "a.jpg"
    Image.new("RGB", (8, 8), color=(0, 0, 0)).save(image_path)

    def fake_generate_with_metrics(_request):
        return (
            _FakeRequestOutput(),
            TimingSample(latency_total_ms=500.0, tokens_per_second=20.0),
            SpeculativeMetrics(3, 4, 0.75, 1.75),
        )

    fake_engine = _FakeEngine()
    with mock.patch("medspec.inference.runner.MedSpecVLLMClient") as client_cls:
        client = client_cls.return_value
        client.load.return_value = fake_engine
        client.generate_with_metrics.side_effect = fake_generate_with_metrics

        result = run_inference_job(
            subset_rows=[_example_row(str(image_path))],
            run_dir=run_dir,
            target_model="Qwen/Qwen3-VL-8B-Instruct",
            draft_model="Qwen/Qwen3-VL-2B-Instruct",
            condition="draft_image_target_image",
            subset_role="dev",
            max_new_tokens=64,
            repeats=1,
            warmup=True,
            dataset_path=dataset,
        )

    assert result.num_success == 1
    assert result.num_failed == 0
    assert (run_dir / "generations.jsonl").is_file()
    assert (run_dir / "run_config.json").is_file()
    assert (run_dir / "timing_summary.json").is_file()
    assert (run_dir / "validation_report.json").is_file()

    rows = [
        json.loads(line)
        for line in (run_dir / "generations.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 2
    assert rows[0]["is_warmup"] is True
    assert rows[1]["is_warmup"] is False
    assert rows[1]["acceptance_rate"] == 0.75

    timing = json.loads((run_dir / "timing_summary.json").read_text(encoding="utf-8"))
    assert timing["num_timed_rows"] == 1
    assert timing["median_latency_total_ms"] == 500.0

    validation = validate_run_directory(run_dir)
    assert validation["passed"] is True


def test_run_inference_job_preserves_failed_row(tmp_path: Path) -> None:
    run_dir = tmp_path / "failed_run"
    dataset = tmp_path / "dev.jsonl"
    dataset.write_text("{}\n", encoding="utf-8")
    image_path = tmp_path / "a.jpg"
    Image.new("RGB", (8, 8), color=(0, 0, 0)).save(image_path)

    fake_engine = _FakeEngine()
    fake_engine.speculative_config = None

    with mock.patch("medspec.inference.runner.MedSpecVLLMClient") as client_cls:
        client = client_cls.return_value
        client.load.return_value = fake_engine
        client.generate_with_metrics.side_effect = RuntimeError("boom")

        result = run_inference_job(
            subset_rows=[_example_row(str(image_path))],
            run_dir=run_dir,
            target_model="Qwen/Qwen3-VL-8B-Instruct",
            draft_model=None,
            condition="target_image_no_spec",
            subset_role="dev",
            repeats=1,
            warmup=False,
            dataset_path=dataset,
        )

    assert result.num_success == 0
    assert result.num_failed == 1
    row = json.loads((run_dir / "generations.jsonl").read_text(encoding="utf-8").strip())
    assert row["error"] == "boom"
    assert row["generated_report"] is None


def test_run_inference_job_preserves_failed_row_when_input_resolution_fails(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "failed_resolution_run"
    dataset = tmp_path / "dev.jsonl"
    dataset.write_text("{}\n", encoding="utf-8")
    image_path = tmp_path / "a.jpg"
    Image.new("RGB", (8, 8), color=(0, 0, 0)).save(image_path)

    fake_engine = _FakeEngine()
    fake_engine.engine_args = {
        "tensor_parallel_size": 1,
        "batch_size": 1,
        "condition": "draft_wrongimage_target_image",
    }

    with mock.patch("medspec.inference.runner.MedSpecVLLMClient") as client_cls:
        client = client_cls.return_value
        client.load.return_value = fake_engine

        result = run_inference_job(
            subset_rows=[_example_row(str(image_path))],
            run_dir=run_dir,
            target_model="Qwen/Qwen3-VL-8B-Instruct",
            draft_model="Qwen/Qwen3-VL-2B-Instruct",
            condition="draft_wrongimage_target_image",
            subset_role="dev",
            repeats=1,
            warmup=False,
            dataset_path=dataset,
        )

    assert result.num_success == 0
    assert result.num_failed == 1
    row = json.loads((run_dir / "generations.jsonl").read_text(encoding="utf-8").strip())
    assert "missing wrong_image_path" in row["error"]
    assert row["draft_visual_context"] == "wrong_image"
    assert row["generated_report"] is None
