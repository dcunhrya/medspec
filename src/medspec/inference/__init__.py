"""Inference and speculative decoding wrappers."""

from medspec.inference.conditions import get_condition, resolve_inputs
from medspec.inference.model_pairs import MODEL_PAIRS, get_model_pair
from medspec.inference.schema import (
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_NUM_SPECULATIVE_TOKENS,
    GenerationRow,
)

__all__ = [
    "DEFAULT_MAX_NEW_TOKENS",
    "DEFAULT_NUM_SPECULATIVE_TOKENS",
    "GenerationRow",
    "MODEL_PAIRS",
    "get_condition",
    "get_model_pair",
    "resolve_inputs",
]
