"""Inference condition routing built on Phase 1 visual conditions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from medspec.config import OUTPUTS_DIR
from medspec.data.schema import SubsetRow
from medspec.data.visual_conditions import (
    VISUAL_CONDITIONS,
    ImageInput,
    VisualCondition,
)

BLANK_IMAGE_FALLBACK_SIZE = (512, 512)


@dataclass(frozen=True, slots=True)
class ResolvedInputs:
    condition: VisualCondition
    target_image_path: str | None
    target_image_rel_path: str | None
    draft_image_path: str | None
    draft_image_rel_path: str | None
    target_visual_context: ImageInput | str
    draft_visual_context: ImageInput | str
    wrong_image_study_id: str | None
    draft_image_routing: str


def get_condition(name: str) -> VisualCondition:
    try:
        return VISUAL_CONDITIONS[name]
    except KeyError as exc:
        known = ", ".join(sorted(VISUAL_CONDITIONS))
        raise ValueError(f"Unknown condition {name!r}. Known conditions: {known}") from exc


def resolve_inputs(
    row: SubsetRow,
    condition_name: str,
    *,
    assets_dir: Path | None = None,
) -> ResolvedInputs:
    condition = get_condition(condition_name)
    assets_root = assets_dir or (OUTPUTS_DIR / "_assets")

    target_path, target_rel = _resolve_image_path(row, condition.target_input, assets_root)
    draft_path, draft_rel = _resolve_image_path(
        row,
        condition.draft_input,
        assets_root,
    )

    draft_context: ImageInput | str = condition.draft_input or "none"
    routing = _draft_image_routing(condition, target_path, draft_path)

    wrong_study_id = row.wrong_image_study_id if condition.draft_input == "wrong_image" else None

    return ResolvedInputs(
        condition=condition,
        target_image_path=target_path,
        target_image_rel_path=target_rel,
        draft_image_path=draft_path,
        draft_image_rel_path=draft_rel,
        target_visual_context=condition.target_input,
        draft_visual_context=draft_context,
        wrong_image_study_id=wrong_study_id,
        draft_image_routing=routing,
    )


def _resolve_image_path(
    row: SubsetRow,
    image_input: ImageInput | None,
    assets_dir: Path,
) -> tuple[str | None, str | None]:
    if image_input is None or image_input == "no_image":
        return None, None
    if image_input == "correct_image":
        return row.image_path, row.image_rel_path
    if image_input == "wrong_image":
        if not row.wrong_image_path:
            raise ValueError(
                f"Study {row.study_id} missing wrong_image_path for wrong-image condition"
            )
        return row.wrong_image_path, row.wrong_image_rel_path
    if image_input == "blank_image":
        if row.blank_image_path:
            return row.blank_image_path, None
        reference = row.image_path if Path(row.image_path).is_file() else None
        blank_path = get_or_create_blank_image(reference, assets_dir=assets_dir)
        return str(blank_path), None
    raise ValueError(f"Unsupported image input: {image_input!r}")


def get_or_create_blank_image(
    reference_image_path: str | None,
    *,
    assets_dir: Path,
) -> Path:
    width, height = _image_dimensions(reference_image_path)
    assets_dir.mkdir(parents=True, exist_ok=True)
    blank_path = assets_dir / f"blank_{width}x{height}.jpg"
    if blank_path.is_file():
        return blank_path

    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "Pillow is required to generate blank images. Install with: pip install Pillow"
        ) from exc

    image = Image.new("RGB", (width, height), color=(0, 0, 0))
    image.save(blank_path, format="JPEG")
    return blank_path


def _image_dimensions(reference_image_path: str | None) -> tuple[int, int]:
    if reference_image_path and Path(reference_image_path).is_file():
        try:
            from PIL import Image

            with Image.open(reference_image_path) as image:
                return image.size
        except OSError:
            pass
    return BLANK_IMAGE_FALLBACK_SIZE


def _draft_image_routing(
    condition: VisualCondition,
    target_path: str | None,
    draft_path: str | None,
) -> str:
    if not condition.uses_speculative_decoding:
        return "not_applicable"
    if condition.draft_input == "no_image":
        return "text_only_draft"
    if condition.draft_input in {"correct_image", "blank_image", "wrong_image"}:
        if target_path == draft_path:
            return "shared_with_target"
        return "draft_image_metadata_only"
    return "unknown"
