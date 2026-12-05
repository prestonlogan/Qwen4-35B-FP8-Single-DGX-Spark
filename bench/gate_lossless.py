#!/usr/bin/env python3
"""Frozen lossless quality gate for Qwen4-35B-A3B.

Checks byte-identical greedy (temperature=0, seed=0) output on a fixed 8-prompt set
covering prose (thinking off and on), code (thinking off and on), tool calling,
tool round-trip, a non-multiple-of-4 QSA boundary prompt (>2048 tokens), and an image prompt.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

from common import (
    DEFAULT_MODEL,
    DEFAULT_URL,
    image_data_url,
    stream_chat,
    verify_freeze_manifest,
)

TOOL_DEF = [
    {
        "type": "function",
        "function": {
            "name": "schedule_meeting",
            "description": "Schedule a calendar meeting.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "date": {"type": "string", "description": "YYYY-MM-DD"},
                    "attendees": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["title", "date"],
            },
        },
    }
]


def build_qsa_edge_prompt() -> str:
    """Build a deterministic ~2,100-token prompt that crosses the 2,048 QSA threshold."""
    rng = random.Random(2051)
    lines = [
        f"row {i:04d}: node-{rng.randrange(32):02d} metric={rng.randrange(1000, 9999)} "
        f"status={rng.choice(('ok', 'warn', 'retry'))}"
        for i in range(155)
    ]
    lines.insert(91, "SPECIAL_MARKER target_code=ALPHA-7741-OMEGA")
    return "\n".join(lines) + "\n\nExtract the exact target_code from SPECIAL_MARKER. Reply with the code only."


def build_prompts() -> list[dict[str, Any]]:
    tool_call_msg = {
        "id": "call_0",
        "type": "function",
        "function": {
            "name": "schedule_meeting",
            "arguments": json.dumps(
                {"title": "Q4 Architecture Review", "date": "2027-05-14", "attendees": ["Alice", "Bob"]}
            ),
        },
    }
    return [
        {
            "name": "prose_off",
            "messages": [{"role": "user", "content": "Explain tidal locking in two concise paragraphs."}],
            "enable_thinking": False,
            "max_tokens": 256,
        },
        {
            "name": "prose_on",
            "messages": [{"role": "user", "content": "Explain why prime gaps can be arbitrarily large in one short proof."}],
            "reasoning_effort": "high",
            "max_tokens": 512,
        },
        {
            "name": "code_off",
            "messages": [{"role": "user", "content": "Write a Python function to compute the longest increasing subsequence in O(n log n) time."}],
            "enable_thinking": False,
            "max_tokens": 384,
        },
        {
            "name": "code_on",
            "messages": [{"role": "user", "content": "Write a Python function that merges overlapping half-open intervals [start, end)."}],
            "reasoning_effort": "high",
            "max_tokens": 512,
        },
        {
            "name": "tool_call",
            "messages": [{"role": "user", "content": "Schedule a meeting titled Q4 Architecture Review on 2027-05-14 with Alice and Bob."}],
            "tools": TOOL_DEF,
            "tool_choice": "auto",
            "enable_thinking": False,
            "max_tokens": 256,
        },
        {
            "name": "tool_roundtrip",
            "messages": [
                {"role": "user", "content": "Schedule a meeting titled Q4 Architecture Review on 2027-05-14 with Alice and Bob."},
                {"role": "assistant", "content": "", "tool_calls": [tool_call_msg]},
                {"role": "tool", "tool_call_id": "call_0", "content": json.dumps({"ok": True, "meeting_id": "MTG-9082"})},
            ],
            "tools": TOOL_DEF,
            "tool_choice": "auto",
            "enable_thinking": False,
            "max_tokens": 256,
        },
        {
            "name": "qsa_edge",
            "messages": [{"role": "user", "content": build_qsa_edge_prompt()}],
            "enable_thinking": False,
            "max_tokens": 64,
        },
        {
            "name": "image_color",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image_data_url()}},
                        {
                            "type": "text",
                            "text": "Name the left half color then the right half color as: left: <color>, right: <color>.",
                        },
                    ],
                }
            ],
            "enable_thinking": False,
            "max_tokens": 64,
        },
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", help="Output JSON path")
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--compare", help="Reference JSON to verify byte-for-byte identity against")
    ap.add_argument("--no-verify-hash", action="store_true")
    args = ap.parse_args()

    hashes = {} if args.no_verify_hash else verify_freeze_manifest()

    results: dict[str, dict[str, Any]] = {}
    for p in build_prompts():
        r = stream_chat(
            args.url,
            args.model,
            p["messages"],
            max_tokens=p["max_tokens"],
            temperature=0.0,
            seed=0,
            tools=p.get("tools"),
            tool_choice=p.get("tool_choice"),
            enable_thinking=p.get("enable_thinking"),
            reasoning_effort=p.get("reasoning_effort"),
        )
        results[p["name"]] = {
            "finish_reason": r["finish_reason"],
            "content": r["content"],
            "reasoning": r["reasoning"],
            "tool_calls": r["tool_calls"],
            "completion_tokens": r["completion_tokens"],
            "prompt_tokens": r["prompt_tokens"],
        }
        print(
            f"[lossless] {p['name']:15s}: prompt={r['prompt_tokens']:4d} "
            f"out={r['completion_tokens']:4d} finish={r['finish_reason']}",
            flush=True,
        )

    payload = {
        "gate": "qwen4_lossless_v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "url": args.url,
        "model": args.model,
        "freeze_hashes": hashes,
        "prompts": results,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

    if args.compare:
        ref = json.loads(Path(args.compare).read_text())["prompts"]
        mismatches = []
        for name, got in results.items():
            exp = ref.get(name)
            if exp is None:
                mismatches.append(f"{name}: missing in reference")
                continue
            for field in ("finish_reason", "content", "reasoning", "tool_calls"):
                if got[field] != exp[field]:
                    mismatches.append(f"{name}.{field} differs")
        if mismatches:
            print(f"[lossless] FAIL ({len(mismatches)} diffs): {mismatches}", flush=True)
            sys.exit(1)
        print(f"[lossless] PASS: {len(results)}/{len(results)} byte-identical", flush=True)


if __name__ == "__main__":
    main()
