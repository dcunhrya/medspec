"""vLLM-ready prompt construction for MedSpec inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from medspec.data.prompt import build_report_prompt
from medspec.inference.conditions import ResolvedInputs
from medspec.inference.schema import PROMPT_ID, PROMPT_VERSION

QWEN3_VL_MODEL_HINTS = (
    "Qwen3-VL",
    "Qwen/Qwen3-VL",
    "OctoMed",
)


@dataclass(frozen=True, slots=True)
class PromptBundle:
    prompt_id: str
    prompt_version: str
    user_text: str
    formatted_prompt: str
    include_vision_tokens: bool


def build_prompt_bundle(
    *,
    clinical_indication: str,
    target_model: str,
    resolved: ResolvedInputs,
) -> PromptBundle:
    user_text = build_report_prompt(clinical_indication=clinical_indication)
    include_vision = resolved.target_image_path is not None and _uses_qwen3_vl_prompt(
        target_model
    )
    formatted_prompt = format_qwen3_vl_prompt(
        user_text,
        include_vision_tokens=include_vision,
    )
    return PromptBundle(
        prompt_id=PROMPT_ID,
        prompt_version=PROMPT_VERSION,
        user_text=user_text,
        formatted_prompt=formatted_prompt,
        include_vision_tokens=include_vision,
    )


def format_qwen3_vl_prompt(user_text: str, *, include_vision_tokens: bool) -> str:
    if include_vision_tokens:
        vision_block = "<|vision_start|><|image_pad|><|vision_end|>"
    else:
        vision_block = ""
    return (
        "<|im_start|>system\nYou are a helpful assistant.\n"
        f"<|im_start|>user\n{vision_block}{user_text}\n"
        "<|im_start|>assistant\n"
    )


def build_vllm_request(
    bundle: PromptBundle,
    resolved: ResolvedInputs,
) -> dict[str, Any]:
    request: dict[str, Any] = {"prompt": bundle.formatted_prompt}
    if resolved.target_image_path is not None:
        from PIL import Image

        with Image.open(resolved.target_image_path) as image:
            request["multi_modal_data"] = {"image": image.convert("RGB")}
    return request


def _uses_qwen3_vl_prompt(model_id: str) -> bool:
    return any(hint in model_id for hint in QWEN3_VL_MODEL_HINTS)
