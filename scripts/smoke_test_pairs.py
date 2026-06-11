#!/usr/bin/env python
"""Smoke-test configured draft-target model pairs via repo-local vLLM."""

from __future__ import annotations

import os
import sys

if os.environ.get("MEDSPEC_SAFE_VLLM") != "1":
    env = os.environ.copy()
    env["MEDSPEC_SAFE_VLLM"] = "1"
    env["PYTHONSAFEPATH"] = "1"
    os.execvpe(sys.executable, [sys.executable, *sys.argv], env)

import argparse
import sys
from pathlib import Path

from medspec.config import ensure_runtime_directories
from medspec.data.schema import read_jsonl
from medspec.inference.env import ensure_runtime_env
from medspec.inference.compatibility import smoke_all_pairs, write_compatibility_csv
from medspec.inference.model_pairs import MODEL_PAIRS


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", type=Path, required=True)
    parser.add_argument("--max-examples", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument(
        "--pairs",
        default=",".join(MODEL_PAIRS),
        help="Comma-separated model pair IDs",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/compatibility/model_pair_compatibility.csv"),
    )
    args = parser.parse_args()

    ensure_runtime_directories()
    ensure_runtime_env()
    rows = read_jsonl(args.subset)[: args.max_examples]
    if not rows:
        print("No subset rows available for smoke test.", file=sys.stderr)
        return 1

    pair_ids = [part.strip() for part in args.pairs.split(",") if part.strip()]
    unknown = sorted(set(pair_ids) - set(MODEL_PAIRS))
    if unknown:
        print(f"Unknown model pairs: {unknown}", file=sys.stderr)
        return 1

    results = smoke_all_pairs(
        rows,
        pair_ids=pair_ids,
        max_new_tokens=args.max_new_tokens,
        enforce_eager=args.enforce_eager,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    write_compatibility_csv(results, args.out)

    failed = [result for result in results if not result.smoke_generation_ok]
    print(f"Wrote compatibility CSV to {args.out} ({len(results)} rows)")
    if failed:
        print(f"{len(failed)} smoke checks failed.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
