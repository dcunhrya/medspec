#!/usr/bin/env python
"""Run Tier 1 minimum matrix on the dev subset for qwen3vl_2b_to_8b."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

if os.environ.get("MEDSPEC_SAFE_VLLM") != "1":
    env = os.environ.copy()
    env["MEDSPEC_SAFE_VLLM"] = "1"
    env["PYTHONSAFEPATH"] = "1"
    os.execvpe(sys.executable, [sys.executable, *sys.argv], env)

TIER1_CONDITIONS = (
    ("target_image_no_spec", None),
    ("target_noimage_no_spec", None),
    ("draft_image_target_image", "Qwen/Qwen3-VL-2B-Instruct"),
    ("draft_noimage_target_image", "Qwen/Qwen3-VL-2B-Instruct"),
    ("draft_noimage_target_noimage", "Qwen/Qwen3-VL-2B-Instruct"),
)

TARGET_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
DEFAULT_MAX_EXAMPLES_PER_CONDITION = "10"


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    run_script = repo_root / "scripts" / "run_inference.py"
    subset = repo_root / "data" / "medspec_mimic_dev.jsonl"
    max_examples = os.environ.get(
        "MEDSPEC_MAX_EXAMPLES",
        DEFAULT_MAX_EXAMPLES_PER_CONDITION,
    )
    gpu_type = os.environ.get("MEDSPEC_GPU_TYPE", "a6000")
    batch_size = "1"
    num_speculative_tokens = "4"
    failures = 0

    for condition, draft_model in TIER1_CONDITIONS:
        spec_token_label = num_speculative_tokens if draft_model else "0"
        run_id = (
            f"qwen3vl_2b_to_8b_dev_{condition}_{gpu_type}"
            f"_bs{batch_size}_k{spec_token_label}"
        )
        out_dir = repo_root / "outputs" / run_id
        cmd = [
            sys.executable,
            str(run_script),
            "--subset",
            str(subset),
            "--subset-role",
            "dev",
            "--target-model",
            TARGET_MODEL,
            "--condition",
            condition,
            "--batch-size",
            batch_size,
            "--max-new-tokens",
            "256",
            "--repeats",
            "1",
            "--run-id",
            run_id,
            "--out",
            str(out_dir),
        ]
        if draft_model:
            cmd.extend(
                [
                    "--draft-model",
                    draft_model,
                    "--num-speculative-tokens",
                    num_speculative_tokens,
                ]
            )
        cmd.extend(["--enforce-eager", "--max-model-len", "2048"])
        if max_examples:
            cmd.extend(["--max-examples", max_examples])

        print("Running:", " ".join(cmd), flush=True)
        result = subprocess.run(cmd, cwd=repo_root, check=False)
        if result.returncode != 0:
            failures += 1
            print(f"FAILED: {condition}", file=sys.stderr)

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
