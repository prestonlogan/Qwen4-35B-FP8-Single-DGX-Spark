#!/usr/bin/env python3
"""Frozen realistic single-stream promotion benchmark for Qwen4-35B-A3B.

Simulates realistic multi-turn agentic coding and operations turns:
- Sampled decoding: temperature=1.0, top_p=0.95, top_k=20 (Qwen4 thinking defaults)
- Thinking enabled (reasoning_effort="high")
- Tool schema provided on every turn (6 workspace tools)
- Multi-turn trajectories combining tool-call emission, tool-result digestion,
  multi-file code review/editing, and diagnostic reasoning.
- Fixed per-pass seeds for reproducible variance estimation across A/B trials.
- Promotion metric: median_tok_s across all trajectory samples (and stdev_tok_s for 2-sigma rule).
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

from common import (
    DEFAULT_MODEL,
    DEFAULT_URL,
    detect_repetition,
    get_mem_available_gib,
    stream_chat,
    verify_freeze_manifest,
)

AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 source file from the repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative repository path"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Search repository files with a regular expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "glob": {"type": "string"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact snippet in a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command in the workspace root.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout_s": {"type": "integer"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files under a directory.",
            "parameters": {
                "type": "object",
                "properties": {"directory": {"type": "string"}},
                "required": ["directory"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_diff",
            "description": "Show uncommitted git changes.",
            "parameters": {
                "type": "object",
                "properties": {"staged": {"type": "boolean"}},
            },
        },
    },
]

SYSTEM_PROMPT = (
    "You are a senior systems engineer working inside a coding agent harness. "
    "You have six tools available. Think carefully before acting. When inspecting "
    "a repository, call the right tool with valid JSON arguments. When you already "
    "have the tool output, synthesize a concrete fix, patch, or root-cause analysis "
    "without repeating unnecessary tool calls."
)

# Each scenario has a realistic multi-turn prefix (with tool calls and tool outputs)
# followed by 2 live turns where the model must (turn 1) call a tool or analyze,
# then (turn 2) receive a fixed tool result / follow-up prompt and produce a full
# technical solution.
SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "agent_retry_bug",
        "turns": [
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            "Our HTTP worker pool in src/http_pool.py hangs under 429 rate limits "
                            "and leaks connections on retries. Inspect src/http_pool.py and search "
                            "for Retry-After handling before proposing any edit."
                        ),
                    },
                ],
                "expect_tool": True,
                "max_tokens": 768,
            },
            {
                "tool_result": json.dumps(
                    {
                        "path": "src/http_pool.py",
                        "content": (
                            "import time, urllib.request, urllib.error\n"
                            "class Pool:\n"
                            "    def __init__(self, max_retries=5, base_backoff=0.5):\n"
                            "        self.max_retries = max_retries\n"
                            "        self.base_backoff = base_backoff\n"
                            "        self.open_conns = []\n"
                            "    def fetch(self, url):\n"
                            "        attempt = 0\n"
                            "        while attempt <= self.max_retries:\n"
                            "            try:\n"
                            "                resp = urllib.request.urlopen(url)\n"
                            "                self.open_conns.append(resp)\n"
                            "                return resp.read()\n"
                            "            except urllib.error.HTTPError as e:\n"
                            "                if e.code == 429:\n"
                            "                    ra = e.headers.get('Retry-After', '0')\n"
                            "                    time.sleep(int(ra))\n"
                            "                    continue\n"
                            "                attempt += 1\n"
                            "                time.sleep(self.base_backoff * (2 ** attempt))\n"
                        ),
                    }
                ),
                "followup": (
                    "You now have the full contents of src/http_pool.py. Identify every bug "
                    "(infinite loop on 429, Retry-After HTTP-date parsing, missing timeout, "
                    "connection leaks, swallowed final error) and write the complete fixed "
                    "Pool class in Python with clean context management and unit test cases."
                ),
                "expect_tool": False,
                "max_tokens": 1536,
            },
        ],
    },
    {
        "id": "agent_kv_allocator",
        "turns": [
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            "Check tests/test_block_manager.py by reading it, because our paged KV "
                            "block allocator failed with refcount underflow after prefix eviction."
                        ),
                    },
                ],
                "expect_tool": True,
                "max_tokens": 768,
            },
            {
                "tool_result": json.dumps(
                    {
                        "path": "tests/test_block_manager.py",
                        "content": (
                            "def test_evict_shared_prefix():\n"
                            "    mgr = BlockManager(num_blocks=4, block_size=16)\n"
                            "    s1 = mgr.allocate_prefix([1,2,3,4], hash_key='p0')\n"
                            "    s2 = mgr.allocate_prefix([1,2,3,4], hash_key='p0')\n"
                            "    mgr.free_sequence(s1)\n"
                            "    mgr.evict_lru(1)  # bug: evicts p0 even though s2 holds ref\n"
                            "    assert mgr.refcount('p0') == 1\n"
                            "    mgr.free_sequence(s2)\n"
                            "    assert mgr.free_count() == 4\n"
                        ),
                    }
                ),
                "followup": (
                    "Explain the root cause of the refcount underflow and write a self-contained "
                    "Python BlockManager implementation with LRU eviction of zero-refcount cached "
                    "prefix blocks, O(1) touch/evict using OrderedDict, and invariants that pass "
                    "this test plus two edge-case tests."
                ),
                "expect_tool": False,
                "max_tokens": 1536,
            },
        ],
    },
    {
        "id": "agent_sql_migration",
        "turns": [
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            "List files under migrations/ so we can plan a zero-downtime Postgres "
                            "migration that backfills tenant_id on a 90M-row events table."
                        ),
                    },
                ],
                "expect_tool": True,
                "max_tokens": 768,
            },
            {
                "tool_result": json.dumps(
                    {
                        "directory": "migrations",
                        "files": [
                            "001_init.sql",
                            "002_events_partitioned.sql",
                            "003_add_org_index.sql",
                        ],
                    }
                ),
                "followup": (
                    "Provide a concrete four-phase zero-downtime PostgreSQL migration plan "
                    "with exact SQL statements (nullable column, batched backfill script in "
                    "Python, NOT VALID check constraint + VALIDATE CONSTRAINT, CONCURRENTLY "
                    "index creation, and rollback steps) avoiding long ACCESS EXCLUSIVE locks."
                ),
                "expect_tool": False,
                "max_tokens": 1536,
            },
        ],
    },
    {
        "id": "agent_cuda_align",
        "turns": [
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            "Search the codebase for 'indexer_compress_ratio' to find where sparse "
                            "attention prefill chunks are split and why non-multiple-of-4 chunks assert."
                        ),
                    },
                ],
                "expect_tool": True,
                "max_tokens": 768,
            },
            {
                "tool_result": json.dumps(
                    {
                        "matches": [
                            "engine/scheduler.py:142: chunk_len = min(rem, max_batched_tokens)",
                            "attention/qsa.py:88: assert (prefix_len % indexer_compress_ratio) == 0",
                            "attention/qsa.py:91: n_blocks = (prefix_len + q_len) // 4",
                        ]
                    }
                ),
                "followup": (
                    "Design the fix for both the scheduler and QSA indexer metadata builder so "
                    "that partial prefix hits, chunked prefill splits, and speculative rollbacks "
                    "never violate the 4-token block alignment invariant. Include exact Python "
                    "pseudocode for the chunk-alignment helper and 4 unit test cases covering "
                    "prompt lengths 2047, 2048, 2051, and 2052."
                ),
                "expect_tool": False,
                "max_tokens": 1536,
            },
        ],
    },
]


def run_scenario(
    base_url: str,
    model: str,
    scenario: dict[str, Any],
    seed_base: int,
) -> dict[str, Any]:
    turn0 = scenario["turns"][0]
    turn1 = scenario["turns"][1]

    # Turn 1: agent decides tool call with thinking on
    r0 = stream_chat(
        base_url,
        model,
        turn0["messages"],
        max_tokens=turn0["max_tokens"],
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        seed=seed_base,
        tools=AGENT_TOOLS,
        tool_choice="auto",
        reasoning_effort="high",
    )
    called_tool = bool(r0["tool_calls"])
    if called_tool:
        tc0 = r0["tool_calls"][0]
        call_id = tc0["id"]
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": r0["content"] or "",
            "tool_calls": [tc0],
        }
        messages_t1 = list(turn0["messages"]) + [
            assistant_msg,
            {"role": "tool", "tool_call_id": call_id, "content": turn1["tool_result"]},
            {"role": "user", "content": turn1["followup"]},
        ]
    else:
        # Fallback if model did not emit a tool call: still complete turn 2 cleanly
        messages_t1 = list(turn0["messages"]) + [
            {"role": "assistant", "content": r0["content"] or ""},
            {
                "role": "user",
                "content": f"Tool output:\n{turn1['tool_result']}\n\n{turn1['followup']}",
            },
        ]

    # Turn 2: synthesis & code generation with thinking on
    r1 = stream_chat(
        base_url,
        model,
        messages_t1,
        max_tokens=turn1["max_tokens"],
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        seed=seed_base + 1,
        tools=AGENT_TOOLS,
        tool_choice="auto",
        reasoning_effort="high",
    )

    deg0 = detect_repetition(r0["reasoning"])[0] or detect_repetition(r0["content"])[0]
    deg1 = detect_repetition(r1["reasoning"])[0] or detect_repetition(r1["content"])[0]
    total_tok = r0["completion_tokens"] + r1["completion_tokens"]
    total_dec_s = r0["decode_s"] + r1["decode_s"]
    weighted_tok_s = (
        (max(r0["completion_tokens"] - 1, 0) + max(r1["completion_tokens"] - 1, 0)) / total_dec_s
        if total_dec_s > 0
        else 0.0
    )
    return {
        "scenario": scenario["id"],
        "called_tool_turn1": called_tool,
        "degenerated": deg0 or deg1,
        "total_completion_tokens": total_tok,
        "weighted_decode_tok_s": round(weighted_tok_s, 2),
        "turn1": {
            "decode_tok_s": r0["decode_tok_s"],
            "ttft_s": r0["ttft_s"],
            "prompt_tokens": r0["prompt_tokens"],
            "cached_tokens": r0["cached_tokens"],
            "completion_tokens": r0["completion_tokens"],
            "finish_reason": r0["finish_reason"],
            "tool_calls": [tc["function"]["name"] for tc in r0["tool_calls"]],
        },
        "turn2": {
            "decode_tok_s": r1["decode_tok_s"],
            "ttft_s": r1["ttft_s"],
            "prompt_tokens": r1["prompt_tokens"],
            "cached_tokens": r1["cached_tokens"],
            "completion_tokens": r1["completion_tokens"],
            "finish_reason": r1["finish_reason"],
            "tool_calls": [tc["function"]["name"] for tc in r1["tool_calls"]],
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", help="Output JSON path")
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--reps", type=int, default=2, help="Full passes over 4 scenarios (default 2 = 8 trajectories)")
    ap.add_argument("--no-verify-hash", action="store_true")
    args = ap.parse_args()

    hashes = {} if args.no_verify_hash else verify_freeze_manifest()

    # Warmup (discarded)
    stream_chat(
        args.url,
        args.model,
        [{"role": "user", "content": "Say ok."}],
        max_tokens=16,
        temperature=0,
        enable_thinking=False,
    )

    mem_start = get_mem_available_gib()
    trajectories = []
    for rep in range(args.reps):
        for s_idx, sc in enumerate(SCENARIOS):
            seed_base = 1000 + rep * 100 + s_idx * 10
            tr = run_scenario(args.url, args.model, sc, seed_base)
            tr["rep"] = rep
            trajectories.append(tr)
            print(
                f"[realistic] rep={rep} {sc['id']:20s}: decode={tr['weighted_decode_tok_s']:6.2f} tok/s "
                f"(t1={tr['turn1']['decode_tok_s']:5.1f} tool={tr['called_tool_turn1']} "
                f"t2={tr['turn2']['decode_tok_s']:5.1f} tok={tr['total_completion_tokens']} deg={tr['degenerated']})",
                flush=True,
            )

    speeds = [t["weighted_decode_tok_s"] for t in trajectories]
    turn2_speeds = [t["turn2"]["decode_tok_s"] for t in trajectories]
    ttfts = [t["turn2"]["ttft_s"] for t in trajectories]
    tool_ok = sum(1 for t in trajectories if t["called_tool_turn1"])
    deg_cnt = sum(1 for t in trajectories if t["degenerated"])

    summary = {
        "median_tok_s": round(statistics.median(speeds), 2),
        "mean_tok_s": round(statistics.mean(speeds), 2),
        "stdev_tok_s": round(statistics.stdev(speeds), 2) if len(speeds) > 1 else 0.0,
        "turn2_median_tok_s": round(statistics.median(turn2_speeds), 2),
        "median_turn2_ttft_s": round(statistics.median(ttfts), 4),
        "tool_call_rate": f"{tool_ok}/{len(trajectories)}",
        "degenerated_trajectories": deg_cnt,
        "total_output_tokens": sum(t["total_completion_tokens"] for t in trajectories),
    }
    print(
        f"[realistic] SUMMARY: median={summary['median_tok_s']:.2f} tok/s "
        f"mean={summary['mean_tok_s']:.2f} sd={summary['stdev_tok_s']:.2f} "
        f"tools={summary['tool_call_rate']} deg={deg_cnt}",
        flush=True,
    )

    mem_end = get_mem_available_gib()
    payload = {
        "benchmark": "qwen4_realistic_v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "url": args.url,
        "model": args.model,
        "reps": args.reps,
        "mem_available_gib": {"start": mem_start, "end": mem_end},
        "freeze_hashes": hashes,
        "summary": summary,
        "trajectories": trajectories,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
