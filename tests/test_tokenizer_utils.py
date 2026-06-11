from __future__ import annotations

import json
from pathlib import Path

from medspec.inference.tokenizer_utils import ensure_tokenizer_config_compatible


def test_ensure_tokenizer_config_compatible_patches_list_extra_special_tokens(
    tmp_path: Path,
    monkeypatch,
) -> None:
    config_path = tmp_path / "tokenizer_config.json"
    config_path.write_text(
        json.dumps(
            {
                "extra_special_tokens": [
                    "<|im_start|>",
                    "<|vision_start|>",
                ]
            }
        ),
        encoding="utf-8",
    )

    def fake_hf_hub_download(repo_id, filename, *, cache_dir):
        assert filename == "tokenizer_config.json"
        return str(config_path)

    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download",
        fake_hf_hub_download,
    )

    patched = ensure_tokenizer_config_compatible("OctoMed/OctoMed-8B")
    assert patched is True

    payload = json.loads(config_path.read_text(encoding="utf-8"))
    assert payload["extra_special_tokens"] == {
        "extra_0": "<|im_start|>",
        "extra_1": "<|vision_start|>",
    }

    assert ensure_tokenizer_config_compatible("OctoMed/OctoMed-8B") is False
