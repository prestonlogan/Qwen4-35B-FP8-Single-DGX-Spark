#!/usr/bin/env python3
"""Frozen context-length (4k/32k/100k) and concurrency (c4/c8) matrix benchmark."""
from __future__ import annotations

import argparse
import json
import random
import statistics
import threading
import time
from pathlib import Path

from common import (
    DEFAULT_MODEL,
    DEFAULT_URL,
    get_mem_available_gib,
    stream_chat,
    verify_freeze_manifest,
)


def make_log_haystack(target_tokens: int, salt: int) -> tuple[str, str]:
    """Build a unique uncached synthetic log haystack (~target_tokens) with a hidden key."""
    rng = random.Random(target_tokens * 1000 + salt)
    key = f"KEY-{rng.randrange(10000000, 99999999)}"
    # Each line is roughly 28 tokens in Qwen4 tokenizer.
    n_lines = max(20, target_tokens // 28)
    lines = [
        f"2026-12-03T{rng.randrange(24):02}:{rng.randrange(60):02}:{rng.randrange(60):02}Z "
        f"svc-{rng.randrange(96):02} req={salt}-{i:06d} "
        f"{rng.choice(('GET', 'POST', 'PUT', 'PATCH'))} "
        f"/v2/{rng.choice(('jobs', 'blocks', 'tenants', 'metrics'))}/{rng.randrange(10**7)} "
        f"status={rng.choice((200, 200, 201, 204, 429, 503))} lat={rng.randrange(1, 950)}ms"
        for i in range(n_lines)
    ]
    pos = int(len(lines) * 0.55)
    lines.insert(pos, f"AUDIT_RECORD maintenance_token={key} region=spark-gb10")
    prompt = (
        f"Session nonce: {salt}-{target_tokens}\n"
        + "\n".join(lines)
        + "\n\nFind the AUDIT_RECORD maintenance_token above, print it on the first line, "
        "and then write a 250-word technical summary of the traffic patterns seen in the logs."
    )
    return prompt, key


def run_context_sweep(
    base_url: str,
    model: str,
    lengths: list[int],
    salt: int,
) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for target in lengths:
        prompt, key = make_log_haystack(target, salt)
        r = stream_chat(
            base_url,
            model,
            [{"role": "user", "content": prompt}],
            max_tokens=512,
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            seed=300 + target,
            reasoning_effort="high",
            timeout=1200,
        )
        found = key in (r["content"] + "\n" + r["reasoning"])
        label = f"ctx_{target // 1000}k"
        out[label] = {
            "target_tokens": target,
            "prompt_tokens": r["prompt_tokens"],
            "cached_tokens": r["cached_tokens"],
            "completion_tokens": r["completion_tokens"],
            "ttft_s": r["ttft_s"],
            "prefill_tok_s": r["prefill_tok_s"],
            "decode_tok_s": r["decode_tok_s"],
            "needle_found": found,
            "finish_reason": r["finish_reason"],
        }
        print(
            f"[matrix] {label:8s}: prompt={r['prompt_tokens']:6d} cached={r['cached_tokens']:5d} "
            f"prefill={r['prefill_tok_s']:7.1f} tok/s ttft={r['ttft_s']:6.2f}s "
            f"decode={r['decode_tok_s']:6.2f} tok/s needle={found}",
            flush=True,
        )
    return out


def run_concurrency(
    base_url: str,
    model: str,
    concurrencies: list[int],
    reps: int,
    salt: int,
) -> dict[str, dict]:
    out: dict[str, dict] = {}
    base_prompts = [
        "Explain lock-free ring buffers and write a clean C++20 SPSC queue implementation.",
        "Explain Raft leader election and log replication with concrete failure scenarios.",
        "Write a detailed guide to Linux io_uring submission and completion rings with examples.",
        "Explain NVFP4 block-scaled floating point quantization and dequantization math.",
        "Design a distributed rate limiter using token buckets and Redis Lua scripts.",
        "Write a Python async task supervisor with structured cancellation and backoff.",
        "Explain how paged attention and prefix caching interact in modern LLM serving.",
        "Explain B+ tree concurrency control using latch crabbing and optimistic lock coupling.",
    ]
    for c in concurrencies:
        agg_runs = []
        per_req_runs = []
        for rep in range(reps):
            results: list[dict | None] = [None] * c
            errors: list[str] = []

            def worker(idx: int) -> None:
                try:
                    p = f"[run {salt}-{c}-{rep}-{idx}] " + base_prompts[idx % len(base_prompts)]
                    results[idx] = stream_chat(
                        base_url,
                        model,
                        [{"role": "user", "content": p}],
                        max_tokens=512,
                        temperature=1.0,
                        top_p=0.95,
                        top_k=20,
                        seed=500 + rep * 100 + idx,
                        reasoning_effort="high",
                        timeout=1200,
                    )
                except Exception as exc:
                    errors.append(f"w{idx}: {exc}")

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(c)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            if errors or any(r is None for r in results):
                raise RuntimeError(f"c={c} rep={rep} failed: {errors}")

            first_t = min(r["t_first"] for r in results if r and r["t_first"] is not None)
            last_t = max(r["t_last"] for r in results if r and r["t_last"] is not None)
            total_out = sum(max(r["completion_tokens"] - 1, 0) for r in results if r)
            agg = total_out / (last_t - first_t) if last_t > first_t else 0.0
            agg_runs.append(round(agg, 2))
            per_req_runs.append(round(statistics.median(r["decode_tok_s"] for r in results if r), 2))

        label = f"conc_{c}"
        out[label] = {
            "concurrency": c,
            "median_agg_tok_s": round(statistics.median(agg_runs), 2),
            "median_per_req_tok_s": round(statistics.median(per_req_runs), 2),
            "agg_runs": agg_runs,
            "per_req_runs": per_req_runs,
        }
        print(
            f"[matrix] {label:8s}: agg={out[label]['median_agg_tok_s']:7.2f} tok/s "
            f"per_req={out[label]['median_per_req_tok_s']:6.2f} tok/s runs={agg_runs}",
            flush=True,
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", help="Output JSON path")
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--contexts", type=int, nargs="*", default=[4000, 32000, 100000])
    ap.add_argument("--concurrencies", type=int, nargs="*", default=[4, 8])
    ap.add_argument("--conc-reps", type=int, default=2)
    ap.add_argument("--salt", type=int, default=int(time.time()) % 100000)
    ap.add_argument("--no-verify-hash", action="store_true")
    args = ap.parse_args()

    hashes = {} if args.no_verify_hash else verify_freeze_manifest()

    # Warmup
    stream_chat(
        args.url,
        args.model,
        [{"role": "user", "content": "Say ok."}],
        max_tokens=16,
        temperature=0,
        enable_thinking=False,
    )

    mem_start = get_mem_available_gib()
    ctx = run_context_sweep(args.url, args.model, args.contexts, args.salt)
    conc = run_concurrency(args.url, args.model, args.concurrencies, args.conc_reps, args.salt)
    mem_end = get_mem_available_gib()

    payload = {
        "benchmark": "qwen4_matrix_v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "url": args.url,
        "model": args.model,
        "salt": args.salt,
        "mem_available_gib": {"start": mem_start, "end": mem_end},
        "freeze_hashes": hashes,
        "context": ctx,
        "concurrency": conc,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
