"""Ensure Hugging Face and vLLM caches use writable Pasteur storage."""

from __future__ import annotations

import os
from pathlib import Path

from medspec.config import MODEL_CACHE_DIR, REPO_ROOT


def ensure_runtime_env() -> Path:
    """Point model and compiler caches at writable Pasteur storage."""
    runtime_home = REPO_ROOT / ".runtime_home"
    if "MEDSPEC_RUNTIME_HOME" not in os.environ:
        os.environ["MEDSPEC_RUNTIME_HOME"] = str(runtime_home)
    runtime_home.mkdir(parents=True, exist_ok=True)
    (runtime_home / ".cache").mkdir(parents=True, exist_ok=True)

    # FlashInfer, Triton, and Hugging Face default to $HOME/.cache on many systems.
    if os.environ.get("HOME", "").startswith("/afs"):
        os.environ["HOME"] = str(runtime_home)

    cache_dir = Path(os.environ.get("MEDSPEC_MODEL_CACHE_DIR", MODEL_CACHE_DIR))
    os.environ.setdefault("MEDSPEC_MODEL_CACHE_DIR", str(cache_dir))
    if "HF_HOME" not in os.environ:
        os.environ["HF_HOME"] = str(cache_dir)
    hub_cache = cache_dir / "hub"
    if "HF_HUB_CACHE" not in os.environ:
        os.environ["HF_HUB_CACHE"] = str(hub_cache)
    cache_dir.mkdir(parents=True, exist_ok=True)
    hub_cache.mkdir(parents=True, exist_ok=True)

    runtime_cache = REPO_ROOT / ".cache"
    triton_cache = runtime_cache / "triton"
    if "TRITON_CACHE_DIR" not in os.environ:
        os.environ["TRITON_CACHE_DIR"] = str(triton_cache)
    triton_cache.mkdir(parents=True, exist_ok=True)

    if "XDG_CACHE_HOME" not in os.environ:
        os.environ["XDG_CACHE_HOME"] = str(runtime_cache)

    config_home = runtime_cache / "config"
    if "XDG_CONFIG_HOME" not in os.environ:
        os.environ["XDG_CONFIG_HOME"] = str(config_home)
    config_home.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
    return cache_dir
