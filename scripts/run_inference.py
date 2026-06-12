#!/usr/bin/env python
"""Run MedSpec inference on a MIMIC subset through repo-local vLLM."""

from __future__ import annotations

import os
import sys
from pathlib import Path

if os.environ.get("MEDSPEC_SAFE_VLLM") != "1":
    env = os.environ.copy()
    env["MEDSPEC_SAFE_VLLM"] = "1"
    env["PYTHONSAFEPATH"] = "1"
    os.execvpe(sys.executable, [sys.executable, *sys.argv], env)

import argparse

from medspec.config import ensure_runtime_directories
from medspec.data.schema import read_jsonl
from medspec.data.validation import DatasetValidationError, validate_subset
from medspec.inference.conditions import get_condition
from medspec.inference.env import ensure_runtime_env
from medspec.inference.runner import run_inference_job
from medspec.inference.validation import validate_run_directory


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", type=Path, required=True)
    parser.add_argument("--subset-role", default=None)
    parser.add_argument("--target-model", required=True)
    parser.add_argument("--target-model-revision", default=None)
    parser.add_argument("--draft-model", default=None)
    parser.add_argument("--draft-model-revision", default=None)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--num-speculative-tokens", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--draft-tensor-parallel-size", type=int, default=None)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-batched-tokens", type=int, default=None)
    parser.add_argument("--quantization", default=None)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--allowed-local-media-path", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--skip-subset-validation", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue a partially completed run directory",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip benchmark rows that already completed successfully",
    )
    args = parser.parse_args()

    ensure_runtime_directories()
    ensure_runtime_env()
    get_condition(args.condition)

    rows = read_jsonl(args.subset)
    if args.subset_role:
        rows = [row for row in rows if row.subset_role == args.subset_role]
    if args.max_examples is not None:
        rows = rows[: args.max_examples]
    if not rows:
        print("No subset rows to run.", file=sys.stderr)
        return 1

    if not args.skip_subset_validation:
        errors = validate_subset(rows, require_existing_images=False)
        if errors:
            print("Subset validation failed:", file=sys.stderr)
            for error in errors[:20]:
                print(f"- {error}", file=sys.stderr)
            return 1

    run_dir = args.out
    run_id = args.run_id or run_dir.name

    if args.skip_existing and not args.resume:
        args.resume = True

    try:
        result = run_inference_job(
            subset_rows=rows,
            run_dir=run_dir,
            run_id=run_id,
            target_model=args.target_model,
            target_model_revision=args.target_model_revision,
            draft_model=args.draft_model,
            draft_model_revision=args.draft_model_revision,
            condition=args.condition,
            subset_role=args.subset_role or rows[0].subset_role,
            num_speculative_tokens=args.num_speculative_tokens,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            repeats=args.repeats,
            warmup=not args.no_warmup,
            tensor_parallel_size=args.tensor_parallel_size,
            draft_tensor_parallel_size=args.draft_tensor_parallel_size,
            gpu_memory_utilization=args.gpu_memory_utilization,
            allowed_local_media_path=args.allowed_local_media_path,
            enforce_eager=args.enforce_eager,
            max_model_len=args.max_model_len,
            max_num_batched_tokens=args.max_num_batched_tokens,
            quantization=args.quantization,
            dataset_path=args.subset,
            resume=args.resume,
            skip_existing=args.skip_existing,
        )
    except (ValueError, DatasetValidationError, RuntimeError) as exc:
        print(f"Inference setup failed: {exc}", file=sys.stderr)
        return 1

    print(
        f"Wrote {len(result.rows)} rows to {run_dir} "
        f"({result.num_success} success, {result.num_failed} failed)"
    )
    if not result.validation_report.get("passed", False):
        print("Validation reported issues; see validation_report.json", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
