"""Configured draft-target model pairs for MedSpec inference."""

from __future__ import annotations

from dataclasses import dataclass

from medspec.config import DEFAULT_MODEL_IDS


@dataclass(frozen=True, slots=True)
class ModelPairConfig:
    pair_id: str
    draft_model: str
    target_model: str
    priority: str
    cross_domain: bool = False


MODEL_PAIRS: dict[str, ModelPairConfig] = {
    "qwen3vl_2b_to_8b": ModelPairConfig(
        pair_id="qwen3vl_2b_to_8b",
        draft_model=DEFAULT_MODEL_IDS["general_draft"],
        target_model=DEFAULT_MODEL_IDS["general_target"],
        priority="required",
    ),
    "octomed_4b_to_8b": ModelPairConfig(
        pair_id="octomed_4b_to_8b",
        draft_model=DEFAULT_MODEL_IDS["medical_draft"],
        target_model=DEFAULT_MODEL_IDS["medical_target"],
        priority="required",
    ),
    "qwen3vl_2b_to_octomed_8b": ModelPairConfig(
        pair_id="qwen3vl_2b_to_octomed_8b",
        draft_model=DEFAULT_MODEL_IDS["general_draft"],
        target_model=DEFAULT_MODEL_IDS["medical_target"],
        priority="cross_domain",
        cross_domain=True,
    ),
}


def resolve_model_pair(
    *,
    target_model: str,
    draft_model: str | None,
) -> str | None:
    if draft_model is None:
        for pair in MODEL_PAIRS.values():
            if pair.target_model == target_model:
                return None
        return None
    for pair in MODEL_PAIRS.values():
        if pair.target_model == target_model and pair.draft_model == draft_model:
            return pair.pair_id
    return None


def get_model_pair(pair_id: str) -> ModelPairConfig:
    try:
        return MODEL_PAIRS[pair_id]
    except KeyError as exc:
        known = ", ".join(sorted(MODEL_PAIRS))
        raise ValueError(f"Unknown model pair {pair_id!r}. Known pairs: {known}") from exc
