"""Visual condition names supported by the MIMIC subset schema."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ImageInput = Literal["correct_image", "wrong_image", "blank_image", "no_image"]


@dataclass(frozen=True, slots=True)
class VisualCondition:
    name: str
    target_input: ImageInput
    draft_input: ImageInput | None
    uses_speculative_decoding: bool


VISUAL_CONDITIONS: dict[str, VisualCondition] = {
    "target_image_no_spec": VisualCondition(
        name="target_image_no_spec",
        target_input="correct_image",
        draft_input=None,
        uses_speculative_decoding=False,
    ),
    "draft_image_target_image": VisualCondition(
        name="draft_image_target_image",
        target_input="correct_image",
        draft_input="correct_image",
        uses_speculative_decoding=True,
    ),
    "draft_noimage_target_image": VisualCondition(
        name="draft_noimage_target_image",
        target_input="correct_image",
        draft_input="no_image",
        uses_speculative_decoding=True,
    ),
    "target_noimage_no_spec": VisualCondition(
        name="target_noimage_no_spec",
        target_input="no_image",
        draft_input=None,
        uses_speculative_decoding=False,
    ),
    "draft_noimage_target_noimage": VisualCondition(
        name="draft_noimage_target_noimage",
        target_input="no_image",
        draft_input="no_image",
        uses_speculative_decoding=True,
    ),
    "draft_blankimage_target_image": VisualCondition(
        name="draft_blankimage_target_image",
        target_input="correct_image",
        draft_input="blank_image",
        uses_speculative_decoding=True,
    ),
    "draft_wrongimage_target_image": VisualCondition(
        name="draft_wrongimage_target_image",
        target_input="correct_image",
        draft_input="wrong_image",
        uses_speculative_decoding=True,
    ),
}
