#!/usr/bin/env python3
"""Frozen quick benchmark for Qwen4-35B-A3B on a single DGX Spark.

Measures short-context single-stream decode tok/s and TTFT with thinking enabled:
- prose greedy (T=0) and sampled (T=1.0, top_p=0.95, top_k=20)
- code greedy (T=0) and sampled (T=1.0, top_p=0.95, top_k=20)
- image + prose greedy (T=0) and sampled (T=1.0, top_p=0.95, top_k=20)
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from common import (
    DEFAULT_MODEL,
    DEFAULT_URL,
    detect_repetition,
    get_mem_available_gib,
    image_data_url,
    stream_chat,
    verify_freeze_manifest,
)

PROSE_PROMPT = (
    "Write a vivid 700-word short story about a coastal lighthouse keeper "
    "who discovers a weathered brass cylinder washed ashore after an autumn storm."
)
CODE_PROMPT = (
    "Write a thread-safe Python LRU cache class supporting get, put, delete, "
    "and TTL expiration in O(1) average time, with full type hints, docstrings, "
    "and five pytest unit tests."
)
IMAGE_PROMPT = (
    "Describe the colors and layout of this image, then write a concise 150-word "
    "essay about contrast in visual design."
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", help="Output JSON path")
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--reps", type=int, default=3, help="Repetitions per cell (default 3)")
    ap.add_argument("--no-verify-hash", action="store_true")
    args = ap.parse_args()

    hashes = {} if args.no_verify_hash else verify_freeze_manifest()

    img_messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_data_url()}},
                {"type": "text", "text": IMAGE_PROMPT},
            ],
        }
    ]

    cells = [
        ("prose_t0", [{"role": "user", "content": PROSE_PROMPT}], True, 512),
        ("code_t0", [{"role": "user", "content": CODE_PROMPT}], True, 512),
        ("image_t0", img_messages, True, 512),
        ("prose_t1", [{"role": "user", "content": PROSE_PROMPT}], False, 1024),
        ("code_t1", [{"role": "user", "content": CODE_PROMPT}], False, 1024),
        ("image_t1", img_messages, False, 1024),
    ]

    # Warmup call (discarded)
    stream_chat(
        args.url,
        args.model,
        [{"role": "user", "content": "Reply with ok."}],
        max_tokens=16,
        temperature=0,
        enable_thinking=False,
    )

    mem_start = get_mem_available_gib()
    results: dict[str, dict] = {}
    for name, messages, greedy, max_toks in cells:
        runs = []
        for idx in range(args.reps):
            kwargs = (
                {"temperature": 0.0, "seed": 100 + idx}
                if greedy
                else {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": 200 + idx}
            )
            r = stream_chat(
                args.url,
                args.model,
                messages,
                max_tokens=max_toks,
                reasoning_effort="high",
                **kwargs,
            )
            deg_r, where_r = detect_repetition(r["reasoning"])
            deg_c, where_c = detect_repetition(r["content"])
            runs.append(
                {
                    "decode_tok_s": r["decode_tok_s"],
                    "e2e_tok_s": r["e2e_tok_s"],
                    "ttft_s": r["ttft_s"],
                    "prompt_tokens": r["prompt_tokens"],
                    "completion_tokens": r["completion_tokens"],
                    "finish_reason": r["finish_reason"],
                    "degenerated": deg_r or deg_c,
                    "degenerated_at": where_r or where_c,
                }
            )
        speeds = [x["decode_tok_s"] for x in runs]
        ttfts = [x["ttft_s"] for x in runs]
        results[name] = {
            "median_tok_s": round(statistics.median(speeds), 2),
            "mean_tok_s": round(statistics.mean(speeds), 2),
            "stdev_tok_s": round(statistics.stdev(speeds), 2) if len(speeds) > 1 else 0.0,
            "median_ttft_s": round(statistics.median(ttfts), 4),
            "degenerated_runs": sum(1 for x in runs if x["degenerated"]),
            "runs": runs,
        }
        print(
            f"[quick] {name:10s}: median={results[name]['median_tok_s']:6.2f} tok/s "
            f"(sd={results[name]['stdev_tok_s']:4.2f}) ttft={results[name]['median_ttft_s']:.3f}s "
            f"runs={[x['decode_tok_s'] for x in runs]}",
            flush=True,
        )

    mem_end = get_mem_available_gib()
    payload = {
        "benchmark": "qwen4_quick_v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "url": args.url,
        "model": args.model,
        "reps": args.reps,
        "mem_available_gib": {"start": mem_start, "end": mem_end},
        "freeze_hashes": hashes,
        "cells": results,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
