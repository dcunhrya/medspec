"""Data loading and subset construction utilities."""

from medspec.data.mimic import BuildResult, build_mimic_subset, write_standard_outputs
from medspec.data.prompt import REPORT_PROMPT_TEMPLATE, build_report_prompt
from medspec.data.schema import SubsetRow, read_jsonl, write_jsonl
from medspec.data.source_data import (
    build_source_manifest,
    ensure_source_layout,
    metadata_sanity_check,
    select_image_filenames,
)
from medspec.data.validation import (
    DatasetValidationError,
    assert_valid_subset,
    build_manifest,
    validate_subset,
    validation_report,
)

__all__ = [
    "BuildResult",
    "DatasetValidationError",
    "REPORT_PROMPT_TEMPLATE",
    "SubsetRow",
    "assert_valid_subset",
    "build_manifest",
    "build_source_manifest",
    "build_mimic_subset",
    "build_report_prompt",
    "ensure_source_layout",
    "metadata_sanity_check",
    "read_jsonl",
    "select_image_filenames",
    "validate_subset",
    "validation_report",
    "write_standard_outputs",
    "write_jsonl",
]
