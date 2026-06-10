"""Structured run logging for MedSpec inference."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any


def configure_run_logging(run_dir: Path, *, level: int = logging.INFO) -> logging.Logger:
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"medspec.inference.{run_dir.name}")
    logger.setLevel(level)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    stdout_path = run_dir / "stdout.log"
    stderr_path = run_dir / "stderr.log"

    stdout_handler = logging.FileHandler(stdout_path, encoding="utf-8")
    stdout_handler.setLevel(level)
    stdout_handler.setFormatter(formatter)
    logger.addHandler(stdout_handler)

    stderr_handler = logging.FileHandler(stderr_path, encoding="utf-8")
    stderr_handler.setLevel(logging.WARNING)
    stderr_handler.setFormatter(formatter)
    logger.addHandler(stderr_handler)

    return logger


def append_warning(run_dir: Path, message: str) -> None:
    warnings_path = run_dir / "warnings.jsonl"
    warnings_path.parent.mkdir(parents=True, exist_ok=True)
    with warnings_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"warning": message}, sort_keys=True) + "\n")


def read_warnings(run_dir: Path) -> list[str]:
    warnings_path = run_dir / "warnings.jsonl"
    if not warnings_path.is_file():
        return []
    messages: list[str] = []
    with warnings_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            payload: dict[str, Any] = json.loads(stripped)
            message = payload.get("warning")
            if isinstance(message, str):
                messages.append(message)
    return messages
