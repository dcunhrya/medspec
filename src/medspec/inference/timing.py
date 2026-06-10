"""Timing and GPU metric helpers for MedSpec inference."""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass
from typing import Any, Iterable


@dataclass(frozen=True, slots=True)
class TimingSample:
    latency_total_ms: float
    ttft_ms: float | None = None
    prefill_ms: float | None = None
    decode_ms: float | None = None
    tokens_per_second: float | None = None
    inter_token_latency_ms: float | None = None


@dataclass(frozen=True, slots=True)
class SpeculativeMetrics:
    accepted_tokens: int | None
    proposed_tokens: int | None
    acceptance_rate: float | None
    mean_accepted_tokens_per_step: float | None


def cuda_sync() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        return


def peak_gpu_memory_mb() -> float | None:
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        return torch.cuda.max_memory_allocated() / (1024 * 1024)
    except ImportError:
        return None


def cuda_device_name() -> str | None:
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        return torch.cuda.get_device_name(0)
    except ImportError:
        return None


def reset_peak_gpu_memory() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        return


class LatencyTimer:
    def __init__(self) -> None:
        self._start: float | None = None
        self.elapsed_ms: float | None = None

    def __enter__(self) -> "LatencyTimer":
        cuda_sync()
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        cuda_sync()
        if self._start is not None:
            self.elapsed_ms = (time.perf_counter() - self._start) * 1000.0


def extract_request_metrics(request_output: Any) -> TimingSample:
    latency_total_ms = 0.0
    ttft_ms: float | None = None
    prefill_ms: float | None = None
    decode_ms: float | None = None
    tokens_per_second: float | None = None
    inter_token_latency_ms: float | None = None

    metrics = getattr(request_output, "metrics", None)
    if metrics is not None:
        e2e_latency = getattr(metrics, "e2e_latency", None)
        if e2e_latency is not None:
            latency_total_ms = float(e2e_latency) * 1000.0
        prefill_time = getattr(metrics, "prefill_time", None)
        if prefill_time is not None:
            prefill_ms = float(prefill_time) * 1000.0
        decode_time = getattr(metrics, "decode_time", None)
        if decode_time is not None:
            decode_ms = float(decode_time) * 1000.0
        mean_tpot = getattr(metrics, "mean_time_per_output_token", None)
        if mean_tpot is not None and mean_tpot > 0:
            inter_token_latency_ms = float(mean_tpot) * 1000.0
            tokens_per_second = 1.0 / float(mean_tpot)
        first_token_latency = getattr(metrics, "first_token_latency", None)
        if first_token_latency is not None:
            ttft_ms = float(first_token_latency) * 1000.0

    num_generated = None
    if metrics is not None:
        num_generated = getattr(metrics, "num_generation_tokens", None)
    if latency_total_ms <= 0 and num_generated:
        pass

    return TimingSample(
        latency_total_ms=latency_total_ms,
        ttft_ms=ttft_ms,
        prefill_ms=prefill_ms,
        decode_ms=decode_ms,
        tokens_per_second=tokens_per_second,
        inter_token_latency_ms=inter_token_latency_ms,
    )


def extract_speculative_metrics(llm: Any, num_speculative_tokens: int) -> SpeculativeMetrics:
    """Read cumulative speculative decoding counters from ``llm.get_metrics()``."""
    try:
        metrics = llm.get_metrics()
    except Exception:
        return SpeculativeMetrics(None, None, None, None)

    num_drafts = 0
    num_draft_tokens = 0
    num_accepted_tokens = 0
    acceptance_counts = [0] * max(num_speculative_tokens, 1)

    for metric in metrics:
        name = getattr(metric, "name", "")
        if name == "vllm:spec_decode_num_drafts":
            num_drafts += int(getattr(metric, "value", 0))
        elif name == "vllm:spec_decode_num_draft_tokens":
            num_draft_tokens += int(getattr(metric, "value", 0))
        elif name == "vllm:spec_decode_num_accepted_tokens":
            num_accepted_tokens += int(getattr(metric, "value", 0))
        elif name == "vllm:spec_decode_num_accepted_tokens_per_pos":
            values = getattr(metric, "values", None) or []
            for index, value in enumerate(values):
                if index < len(acceptance_counts):
                    acceptance_counts[index] += int(value)

    if num_draft_tokens <= 0 and num_accepted_tokens <= 0:
        return SpeculativeMetrics(None, None, None, None)

    acceptance_rate = (
        num_accepted_tokens / num_draft_tokens if num_draft_tokens > 0 else None
    )
    mean_accepted = (
        (1.0 + (num_accepted_tokens / num_drafts)) if num_drafts > 0 else None
    )
    return SpeculativeMetrics(
        accepted_tokens=num_accepted_tokens or None,
        proposed_tokens=num_draft_tokens or None,
        acceptance_rate=acceptance_rate,
        mean_accepted_tokens_per_step=mean_accepted,
    )


def summarize_timings(samples: Iterable[TimingSample]) -> dict[str, float | None]:
    sample_list = list(samples)
    if not sample_list:
        return {
            "median_latency_total_ms": None,
            "median_ttft_ms": None,
            "median_tokens_per_second": None,
            "failure_rate": None,
        }

    latencies = [sample.latency_total_ms for sample in sample_list if sample.latency_total_ms]
    ttfts = [sample.ttft_ms for sample in sample_list if sample.ttft_ms is not None]
    tps = [
        sample.tokens_per_second
        for sample in sample_list
        if sample.tokens_per_second is not None
    ]

    return {
        "median_latency_total_ms": statistics.median(latencies) if latencies else None,
        "median_ttft_ms": statistics.median(ttfts) if ttfts else None,
        "median_tokens_per_second": statistics.median(tps) if tps else None,
        "failure_rate": 0.0,
    }
