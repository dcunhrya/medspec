"""vLLM engine construction and generation helpers."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from medspec.config import MODEL_CACHE_DIR
from medspec.inference.conditions import get_condition
from medspec.inference.outputs import _json_safe
from medspec.inference.schema import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_NUM_SPECULATIVE_TOKENS,
)
from medspec.inference.tokenizer_utils import resolve_vllm_model_path
from medspec.inference.timing import (
    LatencyTimer,
    SpeculativeMetrics,
    TimingSample,
    cuda_sync,
    extract_request_metrics,
    extract_speculative_metrics,
    reset_peak_gpu_memory,
)


@dataclass(slots=True)
class VLLMEngineConfig:
    target_model: str
    draft_model: str | None = None
    condition: str = "target_image_no_spec"
    target_model_revision: str | None = None
    draft_model_revision: str | None = None
    num_speculative_tokens: int = DEFAULT_NUM_SPECULATIVE_TOKENS
    max_model_len: int = 4096
    max_num_batched_tokens: int | None = None
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    tensor_parallel_size: int = 1
    draft_tensor_parallel_size: int | None = None
    gpu_memory_utilization: float = 0.9
    batch_size: int = DEFAULT_BATCH_SIZE
    temperature: float = 0.0
    top_p: float = 1.0
    quantization: str | None = None
    trust_remote_code: bool = True
    enforce_eager: bool = False
    allowed_local_media_path: str | None = None
    download_dir: str | None = None

    def __post_init__(self) -> None:
        if self.batch_size != 1:
            raise ValueError("Phase 2 supports batch_size=1 only")


@dataclass(slots=True)
class LoadedEngine:
    llm: Any
    sampling_params: Any
    speculative_config: dict[str, Any] | None
    load_time_s: float
    engine_args: dict[str, Any] = field(default_factory=dict)


class MedSpecVLLMClient:
    def __init__(self, config: VLLMEngineConfig) -> None:
        self.config = config
        self._engine: LoadedEngine | None = None

    @property
    def engine(self) -> LoadedEngine:
        if self._engine is None:
            self._engine = self.load()
        return self._engine

    def load(self) -> LoadedEngine:
        from vllm import LLM, SamplingParams

        condition = get_condition(self.config.condition)
        target_model_path = resolve_vllm_model_path(self.config.target_model)
        draft_model_path = (
            resolve_vllm_model_path(self.config.draft_model)
            if self.config.draft_model
            else None
        )
        speculative_config = None
        if condition.uses_speculative_decoding:
            if not draft_model_path:
                raise ValueError(
                    f"Condition {self.config.condition} requires --draft-model"
                )
            speculative_config = {
                "method": "draft_model",
                "model": draft_model_path,
                "num_speculative_tokens": self.config.num_speculative_tokens,
                "max_model_len": self.config.max_model_len,
                "enforce_eager": self.config.enforce_eager,
            }
            if self.config.draft_model_revision is not None:
                speculative_config["revision"] = self.config.draft_model_revision
            if self.config.draft_tensor_parallel_size is not None:
                speculative_config["tensor_parallel_size"] = (
                    self.config.draft_tensor_parallel_size
                )

        allowed_path = self._resolve_allowed_local_media_path()
        limit_mm = {"image": 1} if _expects_target_image(condition.name) else {"image": 0}

        llm_kwargs: dict[str, Any] = {
            "model": target_model_path,
            "trust_remote_code": self.config.trust_remote_code,
            "tensor_parallel_size": self.config.tensor_parallel_size,
            "gpu_memory_utilization": self.config.gpu_memory_utilization,
            "max_model_len": self.config.max_model_len,
            "max_num_seqs": self.config.batch_size,
            "limit_mm_per_prompt": limit_mm,
            "disable_log_stats": False,
            "enforce_eager": self.config.enforce_eager,
            "download_dir": self.config.download_dir or str(MODEL_CACHE_DIR),
        }
        if self.config.target_model_revision is not None:
            llm_kwargs["revision"] = self.config.target_model_revision
        if self.config.max_num_batched_tokens is not None:
            llm_kwargs["max_num_batched_tokens"] = self.config.max_num_batched_tokens
        if self.config.quantization is not None:
            llm_kwargs["quantization"] = self.config.quantization
        if allowed_path is not None:
            llm_kwargs["allowed_local_media_path"] = allowed_path
        if speculative_config is not None:
            llm_kwargs["speculative_config"] = speculative_config

        if _uses_qwen3_vl_processor(self.config.target_model):
            llm_kwargs["mm_processor_kwargs"] = {
                "min_pixels": 28 * 28,
                "max_pixels": 1280 * 28 * 28,
                "fps": 1,
            }

        reset_peak_gpu_memory()
        cuda_sync()
        start = time.perf_counter()
        llm = LLM(**llm_kwargs)
        load_time_s = time.perf_counter() - start

        sampling_params = SamplingParams(
            temperature=self.config.temperature,
            top_p=self.config.top_p,
            max_tokens=self.config.max_new_tokens,
        )
        engine_args = _json_safe(
            {
                **llm_kwargs,
                "batch_size": self.config.batch_size,
                "condition": self.config.condition,
            }
        )
        self._engine = LoadedEngine(
            llm=llm,
            sampling_params=sampling_params,
            speculative_config=speculative_config,
            load_time_s=load_time_s,
            engine_args=engine_args,
        )
        return self._engine

    def generate(self, request: dict[str, Any]) -> tuple[Any, float | None, SpeculativeMetrics | None]:
        engine = self.engine
        with LatencyTimer() as timer:
            outputs = engine.llm.generate(
                [request],
                sampling_params=engine.sampling_params,
                use_tqdm=False,
            )
        request_output = outputs[0]
        speculative = None
        if engine.speculative_config is not None:
            speculative = extract_speculative_metrics(
                engine.llm,
                self.config.num_speculative_tokens,
            )
        return request_output, timer.elapsed_ms, speculative

    def generate_with_metrics(
        self,
        request: dict[str, Any],
    ) -> tuple[Any, Any, SpeculativeMetrics | None]:
        engine = self.engine
        with LatencyTimer() as timer:
            outputs = engine.llm.generate(
                [request],
                sampling_params=engine.sampling_params,
                use_tqdm=False,
            )
        request_output = outputs[0]
        timing = extract_request_metrics(request_output)
        if timing.latency_total_ms <= 0 and timer.elapsed_ms is not None:
            timing = TimingSample(
                latency_total_ms=timer.elapsed_ms,
                ttft_ms=timing.ttft_ms,
                prefill_ms=timing.prefill_ms,
                decode_ms=timing.decode_ms,
                tokens_per_second=timing.tokens_per_second,
                inter_token_latency_ms=timing.inter_token_latency_ms,
            )
        speculative = None
        if engine.speculative_config is not None:
            speculative = extract_speculative_metrics(
                engine.llm,
                self.config.num_speculative_tokens,
            )
        return request_output, timing, speculative

    def shutdown(self) -> None:
        if self._engine is None:
            return
        llm = self._engine.llm
        for method_name in ("shutdown", "close"):
            method = getattr(llm, method_name, None)
            if callable(method):
                method()
                break
        self._engine = None
        try:
            import gc

            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        except ImportError:
            pass

    def _resolve_allowed_local_media_path(self) -> str | None:
        if self.config.allowed_local_media_path:
            return self.config.allowed_local_media_path
        return "/"


def _expects_target_image(condition_name: str) -> bool:
    condition = get_condition(condition_name)
    return condition.target_input != "no_image"


def _uses_qwen3_vl_processor(model_id: str) -> bool:
    hints = ("Qwen3-VL", "Qwen/Qwen3-VL", "OctoMed")
    return any(hint in model_id for hint in hints)
