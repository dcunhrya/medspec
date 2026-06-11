"""Tokenizer config workarounds for Hugging Face model hubs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from medspec.config import MODEL_CACHE_DIR

EXTRA_SPECIAL_TOKENS_LIST_ERROR = "'list' object has no attribute 'keys'"


def hub_cache_slug(model_id: str) -> str:
    return "models--" + model_id.replace("/", "--")


def _patch_tokenizer_config_file(config_path: Path) -> bool:
    with config_path.open(encoding="utf-8") as handle:
        config: dict[str, Any] = json.load(handle)

    extra = config.get("extra_special_tokens")
    if not isinstance(extra, list):
        return False

    config["extra_special_tokens"] = {
        f"extra_{index}": token for index, token in enumerate(extra)
    }
    with config_path.open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return True


def patch_tokenizer_configs_for_model(model_id: str) -> bool:
    """Patch every cached ``tokenizer_config.json`` for a model ID."""
    patched = False
    snapshots_root = MODEL_CACHE_DIR / hub_cache_slug(model_id) / "snapshots"
    if snapshots_root.is_dir():
        for config_path in snapshots_root.glob("*/tokenizer_config.json"):
            if _patch_tokenizer_config_file(config_path):
                patched = True
    return patched


def ensure_tokenizer_config_compatible(model_id: str) -> bool:
    """Download and patch list-format ``extra_special_tokens`` configs."""
    from huggingface_hub import hf_hub_download

    config_path = Path(
        hf_hub_download(
            model_id,
            "tokenizer_config.json",
            cache_dir=str(MODEL_CACHE_DIR),
        )
    )
    patched = _patch_tokenizer_config_file(config_path)
    return patch_tokenizer_configs_for_model(model_id) or patched


def resolve_vllm_model_path(model_id: str) -> str:
    """Return a local snapshot path with tokenizer configs patched for vLLM."""
    from huggingface_hub import snapshot_download

    ensure_tokenizer_config_compatible(model_id)
    local_path = snapshot_download(
        model_id,
        cache_dir=str(MODEL_CACHE_DIR),
    )
    config_path = Path(local_path) / "tokenizer_config.json"
    if config_path.is_file():
        _patch_tokenizer_config_file(config_path)
    patch_tokenizer_configs_for_model(model_id)
    return local_path


def load_auto_tokenizer(model_id: str) -> Any:
    """Load a tokenizer, applying cache patches for known config incompatibilities."""
    from transformers import AutoTokenizer

    ensure_tokenizer_config_compatible(model_id)
    return AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=True,
        cache_dir=str(MODEL_CACHE_DIR),
    )


def is_extra_special_tokens_list_error(exc: BaseException) -> bool:
    return EXTRA_SPECIAL_TOKENS_LIST_ERROR in str(exc)
