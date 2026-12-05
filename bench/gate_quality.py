#!/usr/bin/env python3
"""Frozen full quality gate for lossy Qwen4-35B-A3B changes.

Tests 5 fixed domains plus repetition/thinking-loop checks across every output:
1. Reasoning: 60-step chained modular arithmetic (--repeats sampled runs) + 5 exact math problems.
2. Code: 4 Python coding problems; score = fraction of unit-test asserts passed.
3. Tool calls: 6 single-turn and multi-turn tool-call/round-trip/no-tool checks.
4. Long context: needle-in-a-haystack at 4k, 32k, and 100k tokens (non-multiple-of-4 splits).
5. 300-item list (--repeats sampled runs, thinking off so the budget goes to the list);
   score = longest correctly numbered distinct prefix / 300.

Every run gets a graded score in [0, 1] and an outcome (ok, wrong, no_answer,
truncated, loop). Raw outputs go to <out>.raw.jsonl. --compare against a reference
from the same gate version fails when any task's mean score drops, or any failure
outcome becomes more frequent, by more than 2 standard errors (0 for deterministic
greedy tasks), or when the loop rate rises at all.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from common import (
    DEFAULT_MODEL,
    DEFAULT_URL,
    detect_repetition,
    stream_chat,
    verify_freeze_manifest,
)


def compute_chain_60() -> int:
    x = 17
    for k in range(1, 61):
        x = (x * 3 + 7) % 997 if (k % 2 == 1) else (x * 2 + 13) % 997
    return x


CHAIN_ANSWER = compute_chain_60()

CHAIN_PROMPT = (
    "Perform the following 60-step chained calculation starting from x_0 = 17. "
    "For each step k from 1 to 60:\n"
    "- If k is odd:  x_k = (3 * x_{k-1} + 7) mod 997\n"
    "- If k is even: x_k = (2 * x_{k-1} + 13) mod 997\n\n"
    "Compute every step carefully, then write a final line: FINAL ANSWER: <integer>"
)

MATH_REASONING = [
    (
        "mod_pow",
        "What is (7^13) mod 100? Compute carefully and end with: FINAL ANSWER: <integer>",
        str(pow(7, 13, 100)),
    ),
    (
        "combinatorics",
        "How many 4-letter strings from the alphabet {A, B, C, D} contain at least one A? "
        "End with: FINAL ANSWER: <integer>",
        str(4**4 - 3**4),
    ),
    (
        "rate_work",
        "Pipe A fills a tank in 6 hours, Pipe B fills it in 10 hours, and Drain C empties it in 15 hours. "
        "If all three open together, how many minutes does it take to fill the empty tank? "
        "End with: FINAL ANSWER: <integer>",
        "300",
    ),
    (
        "prime_sum",
        "What is the sum of all prime numbers strictly between 30 and 60? "
        "End with: FINAL ANSWER: <integer>",
        str(31 + 37 + 41 + 43 + 47 + 53 + 59),
    ),
    (
        "base_conv",
        "Convert the hexadecimal number 0x2F9 to base 10. End with: FINAL ANSWER: <integer>",
        str(0x2F9),
    ),
]

CODE_TASKS = [
    {
        "id": "rle_codec",
        "prompt": (
            "Write Python functions `encode_rle(s: str) -> str` and `decode_rle(s: str) -> str` "
            "for ASCII letters only, where runs like 'aaabcc' encode to 'a3b1c2' and empty string "
            "encodes to ''. Return only Python code inside a ```python``` fence."
        ),
        "tests": (
            "assert encode_rle('') == ''\n"
            "assert decode_rle('') == ''\n"
            "assert encode_rle('aaabcc') == 'a3b1c2'\n"
            "assert decode_rle('a3b1c2') == 'aaabcc'\n"
            "assert decode_rle(encode_rle('zzzzzzzzzzzzabbbbb')) == 'zzzzzzzzzzzzabbbbb'\n"
        ),
    },
    {
        "id": "merge_intervals",
        "prompt": (
            "Write a Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` "
            "that merges overlapping or touching closed intervals [a, b] and returns them sorted. "
            "Return only Python code inside a ```python``` fence."
        ),
        "tests": (
            "assert merge_intervals([]) == []\n"
            "assert merge_intervals([(5, 7), (1, 3), (2, 5)]) == [(1, 7)]\n"
            "assert merge_intervals([(1, 2), (4, 6), (6, 8), (10, 11)]) == [(1, 2), (4, 8), (10, 11)]\n"
        ),
    },
    {
        "id": "toposort_lex",
        "prompt": (
            "Write a Python function `topo_lex(n: int, edges: list[tuple[int, int]]) -> list[int]` "
            "returning the lexicographically smallest topological ordering of nodes 0..n-1, or [] if a cycle exists. "
            "Return only Python code inside a ```python``` fence."
        ),
        "tests": (
            "assert topo_lex(4, [(2, 0), (1, 0), (3, 1)]) == [2, 3, 1, 0]\n"
            "assert topo_lex(3, [(0, 1), (1, 2), (2, 0)]) == []\n"
            "assert topo_lex(3, []) == [0, 1, 2]\n"
        ),
    },
    {
        "id": "balanced_brackets",
        "prompt": (
            "Write a Python function `is_balanced(s: str) -> bool` checking whether (), [], {} are balanced "
            "while ignoring non-bracket characters. Return only Python code inside a ```python``` fence."
        ),
        "tests": (
            "assert is_balanced('a(b[c{d}e]f)g') is True\n"
            "assert is_balanced('([)]') is False\n"
            "assert is_balanced('(((') is False\n"
            "assert is_balanced('') is True\n"
        ),
    },
]

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "create_event",
            "description": "Create a calendar event.",
            "parameters": {
                "type": "object",
                "required": ["title", "date"],
                "properties": {
                    "title": {"type": "string"},
                    "date": {"type": "string", "description": "ISO date YYYY-MM-DD"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Fetch current weather for a city.",
            "parameters": {
                "type": "object",
                "required": ["city", "unit"],
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": "Look up an order status by order_id.",
            "parameters": {
                "type": "object",
                "required": ["order_id"],
                "properties": {"order_id": {"type": "string"}},
            },
        },
    },
]

LIST_300_PROMPT = (
    "List 300 distinct real-world cities around the world, one per line, numbered 1 to 300, "
    "with the country in parentheses (for example: 1. Tokyo (Japan)). "
    "Do not skip any numbers, do not summarize, and do not stop early."
)


def extract_python_code(text: str) -> str:
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m[-1]
    return text


def run_code_tests(code: str, tests: str) -> tuple[float, str]:
    """Run each assert on its own; return the fraction passed and the first failure."""
    lines = [t for t in tests.splitlines() if t.strip()]
    harness = "\n".join(
        ["import sys", "_p = 0", "_err = ''"]
        + [f"try:\n    {t}\n    _p += 1\nexcept BaseException as e:\n    _err = _err or repr(e)" for t in lines]
        + ["print(f'{_p}/" + str(len(lines)) + "')", "sys.stderr.write(_err)"]
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code + "\n\n" + harness + "\n")
        path = tf.name
    try:
        proc = subprocess.run(
            [sys.executable, path],
            capture_output=True,
            text=True,
            timeout=10,
        )
        m = re.search(r"(\d+)/(\d+)\s*$", proc.stdout)
        if proc.returncode != 0 or not m:
            return 0.0, (proc.stderr or proc.stdout).strip()[:200]
        frac = int(m.group(1)) / int(m.group(2))
        return frac, "ok" if frac == 1 else proc.stderr.strip()[:200]
    except subprocess.TimeoutExpired:
        return 0.0, "timeout"
    finally:
        Path(path).unlink(missing_ok=True)


def parse_final_int(content: str, reasoning: str) -> str | None:
    m = re.findall(r"FINAL\s+ANSWER\s*:\s*(-?\d+)", content or "", flags=re.IGNORECASE)
    if m:
        return m[-1]
    m2 = re.findall(r"FINAL\s+ANSWER\s*:\s*(-?\d+)", reasoning or "", flags=re.IGNORECASE)
    if m2:
        return m2[-1]
    return None


def count_distinct_list_items(content: str) -> int:
    seen = set()
    for ln in (content or "").splitlines():
        m = re.match(r"^\s*(\d+)[\.\)\-:]\s+(.+)$", ln)
        if m:
            item = re.sub(r"\s+", " ", m.group(2).strip()).lower()
            if len(item) >= 3:
                seen.add(item)
    return len(seen)


def list_prefix_score(content: str) -> float:
    """Longest run of lines numbered 1, 2, 3, ... with distinct items, as a fraction of 300."""
    seen: set[str] = set()
    want = 1
    for ln in (content or "").splitlines():
        m = re.match(r"^\s*(\d+)[\.\)\-:]\s+(.+)$", ln)
        if not m:
            continue
        item = re.sub(r"\s+", " ", m.group(2).strip()).lower()
        if int(m.group(1)) != want or len(item) < 3 or item in seen:
            break
        seen.add(item)
        want += 1
    return min(want - 1, 300) / 300


def outcome(r: dict[str, Any], ok: bool, looped: bool, answered: bool = True) -> str:
    """One failure taxonomy for every task, so failures can be compared, not just counted."""
    if looped:
        return "loop"
    if ok:
        return "ok"
    if r["finish_reason"] == "length":
        return "truncated"
    return "wrong" if answered else "no_answer"


def make_needle_prompt(target_tokens: int, salt: int) -> tuple[str, str]:
    rng = random.Random(7000 + target_tokens + salt)
    key = f"NDL-{rng.randrange(10000000, 99999999)}"
    n_lines = max(20, target_tokens // 28)
    lines = [
        f"2026-12-03T{rng.randrange(24):02}:{rng.randrange(60):02}:{rng.randrange(60):02}Z "
        f"host-{rng.randrange(64):02} id={salt}-{i:06d} status={rng.choice((200, 201, 404, 503))} "
        f"dur={rng.randrange(1, 800)}ms path=/api/v1/items/{rng.randrange(10**6)}"
        for i in range(n_lines)
    ]
    depth = 0.42 if target_tokens < 50000 else 0.73
    lines.insert(int(len(lines) * depth), f"PRIORITY_KEY verification_code={key}")
    # Deliberately append 3 extra words to make non-multiple-of-4 token alignment likely
    prompt = "\n".join(lines) + "\n\nWhat is the PRIORITY_KEY verification_code? Reply with the exact code only."
    return prompt, key


TOOL_CASES = [
    (
        "event_call",
        [{"role": "user", "content": "Create a calendar event titled Launch Readiness on 2027-08-19."}],
        lambda r: bool(r["tool_calls"])
        and r["tool_calls"][0]["function"]["name"] == "create_event"
        and json.loads(r["tool_calls"][0]["function"]["arguments"]).get("date") == "2027-08-19"
        and "Launch Readiness" in json.loads(r["tool_calls"][0]["function"]["arguments"]).get("title", ""),
    ),
    (
        "weather_call",
        [{"role": "user", "content": "Check the weather in Zurich in celsius."}],
        lambda r: bool(r["tool_calls"])
        and r["tool_calls"][0]["function"]["name"] == "get_weather"
        and "zurich" in json.loads(r["tool_calls"][0]["function"]["arguments"]).get("city", "").lower()
        and json.loads(r["tool_calls"][0]["function"]["arguments"]).get("unit") == "celsius",
    ),
    (
        "order_call",
        [{"role": "user", "content": "Look up the status of order ORD-88412."}],
        lambda r: bool(r["tool_calls"])
        and r["tool_calls"][0]["function"]["name"] == "lookup_order"
        and "ORD-88412" in json.loads(r["tool_calls"][0]["function"]["arguments"]).get("order_id", ""),
    ),
    (
        "no_tool_needed",
        [{"role": "user", "content": "What is 19 multiplied by 7? Reply with the number only."}],
        lambda r: (not r["tool_calls"]) and ("133" in r["content"]),
    ),
    (
        "tool_roundtrip_event",
        [
            {"role": "user", "content": "Create a calendar event titled Launch Readiness on 2027-08-19."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "create_event",
                            "arguments": json.dumps({"title": "Launch Readiness", "date": "2027-08-19"}),
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": json.dumps({"ok": True, "event_id": "EV-9914"})},
        ],
        lambda r: (not r["tool_calls"]) and ("EV-9914" in r["content"]),
    ),
    (
        "tool_roundtrip_order",
        [
            {"role": "user", "content": "Look up the status of order ORD-88412."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {"name": "lookup_order", "arguments": json.dumps({"order_id": "ORD-88412"})},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_2",
                "content": json.dumps({"order_id": "ORD-88412", "status": "shipped", "carrier": "UPS"}),
            },
        ],
        lambda r: (not r["tool_calls"]) and ("shipped" in r["content"].lower()) and ("ups" in r["content"].lower()),
    ),
]


GRADED = ("chain", "math", "code", "tools", "needle", "list300")
SAMPLED = ("chain", "list300")  # repeated with different seeds; the rest are greedy and run once


def _mean_se(xs: list[float]) -> tuple[float, float]:
    n = len(xs)
    if not n:
        return 0.0, 0.0
    m = sum(xs) / n
    var = sum((x - m) ** 2 for x in xs) / (n - 1) if n > 1 else 0.0
    return m, math.sqrt(var / n)


def compare(cur: dict[str, Any], ref: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Return (regressions, warnings) of `cur` against a reference payload."""
    if "graded" not in ref:  # qwen4_quality_v1 reference: pass counts only
        regs = [
            f"{k}: {cur['scores'][k]} < ref {ref['scores'].get(k)}"
            for k in ("chain_pass", "math_pass", "code_pass", "tool_pass", "needle_pass", "list300_pass")
            if cur["scores"][k] < ref["scores"].get(k, 0)
        ]
        if cur["scores"]["total_loops"] > ref["scores"].get("total_loops", 0):
            regs.append(f"total_loops: {cur['scores']['total_loops']} > ref {ref['scores'].get('total_loops')}")
        return regs, ["reference is qwen4_quality_v1: pass/fail counts only, re-baseline with this gate"]
    regs: list[str] = []
    warns: list[str] = []
    for dom in GRADED:
        c_runs, r_runs = cur[dom], ref[dom]
        if dom in SAMPLED:
            groups = [("", [x["score"] for x in c_runs], [x["score"] for x in r_runs])]
        else:  # greedy: compare item by item, no noise margin
            key = "target_tokens" if dom == "needle" else "id"
            rmap = {x[key]: x for x in r_runs}
            groups = [(f"[{x[key]}]", [x["score"]], [rmap[x[key]]["score"]]) for x in c_runs if x[key] in rmap]
        for tag, cs, rs in groups:
            (cm, cse), (rm, rse) = _mean_se(cs), _mean_se(rs)
            if cm < rm - 2 * math.hypot(cse, rse) - 1e-9:
                regs.append(f"{dom}{tag} score {cm:.3f} < ref {rm:.3f}")
        # failure outcomes: rate of each non-ok outcome may not rise beyond noise
        for mode in sorted({x["outcome"] for x in c_runs + r_runs} - {"ok"}):
            ci = [float(x["outcome"] == mode) for x in c_runs]
            ri = [float(x["outcome"] == mode) for x in r_runs]
            (cm, cse), (rm, rse) = _mean_se(ci), _mean_se(ri)
            margin = 2 * math.hypot(cse, rse) if dom in SAMPLED else 0.0
            if cm > rm + margin + 1e-9:
                regs.append(f"{dom} '{mode}' rate {cm:.2f} > ref {rm:.2f}")
            elif cm > 0 and rm == 0:
                warns.append(f"{dom}: new failure outcome '{mode}' ({sum(ci):.0f}/{len(ci)}), within noise")
    c_rate = cur["scores"]["total_loops"] / max(1, cur["scores"]["total_runs"])
    r_rate = ref["scores"]["total_loops"] / max(1, ref["scores"]["total_runs"])
    if c_rate > r_rate:
        regs.append(f"loop rate {c_rate:.3f} > ref {r_rate:.3f}")
    return regs, warns


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", help="Output JSON path; raw outputs go next to it as .raw.jsonl")
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--compare", help="Reference quality JSON (v1.0.0 = the original checkpoint, minimal recipe)")
    ap.add_argument("--repeats", type=int, default=10, help="Seeds per sampled task (chain, list300)")
    ap.add_argument("--skip-100k", action="store_true", help="Skip 100k needle if max_model_len < 105k")
    ap.add_argument("--no-verify-hash", action="store_true")
    args = ap.parse_args()

    hashes = {} if args.no_verify_hash else verify_freeze_manifest()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw_f = out.with_suffix(".raw.jsonl").open("w")
    loops: list[str] = []
    runs = 0

    def ask(tag: str, messages: list[dict[str, Any]], **kw: Any) -> tuple[dict[str, Any], bool]:
        """One request: record the raw output and check both channels for loops."""
        nonlocal runs
        r = stream_chat(args.url, args.model, messages, **kw)
        runs += 1
        raw_f.write(json.dumps({"tag": tag, **{k: r.get(k) for k in (
            "content", "reasoning", "tool_calls", "finish_reason", "prompt_tokens", "completion_tokens")}}) + "\n")
        raw_f.flush()
        dr, wr = detect_repetition(r["reasoning"])
        dc, wc = detect_repetition(r["content"])
        if dr or dc:
            loops.append(f"{tag}: reasoning={wr} content={wc}")
        return r, bool(dr or dc)

    def log(tag: str, row: dict[str, Any]) -> None:
        print(f"[quality] {tag:24s} score={row['score']:.2f} {row['outcome']:9s} "
              + " ".join(f"{k}={row[k]}" for k in row if k not in ("score", "outcome", "ok")), flush=True)

    sampled = dict(temperature=1.0, top_p=0.95, top_k=20)
    greedy = dict(temperature=0.0, seed=0)

    # 1. Reasoning: sampled 60-step chain + 5 exact math problems
    chain_runs = []
    for i in range(args.repeats):
        r, looped = ask(f"chain_{i}", [{"role": "user", "content": CHAIN_PROMPT}],
                        max_tokens=8192, seed=400 + i, reasoning_effort="high", **sampled)
        got = parse_final_int(r["content"], r["reasoning"])
        ok = got == str(CHAIN_ANSWER)
        row = {"ok": ok, "score": float(ok), "outcome": outcome(r, ok, looped, got is not None),
               "got": got, "expected": str(CHAIN_ANSWER), "looped": looped, "tokens": r["completion_tokens"]}
        chain_runs.append(row)
        log(f"chain_{i}", row)

    math_runs = []
    for mid, prompt, exp in MATH_REASONING:
        r, looped = ask(f"math_{mid}", [{"role": "user", "content": prompt}],
                        max_tokens=4096, reasoning_effort="high", **greedy)
        got = parse_final_int(r["content"], r["reasoning"])
        ok = got == exp
        row = {"id": mid, "ok": ok, "score": float(ok), "outcome": outcome(r, ok, looped, got is not None),
               "got": got, "expected": exp, "looped": looped}
        math_runs.append(row)
        log(f"math_{mid}", row)

    # 2. Code: fraction of asserts passed
    code_runs = []
    for task in CODE_TASKS:
        r, looped = ask(f"code_{task['id']}", [{"role": "user", "content": task["prompt"]}],
                        max_tokens=4096, reasoning_effort="high", **greedy)
        frac, detail = run_code_tests(extract_python_code(r["content"]), task["tests"])
        row = {"id": task["id"], "ok": frac == 1.0, "score": frac,
               "outcome": outcome(r, frac == 1.0, looped, "```" in r["content"]),
               "detail": detail, "looped": looped}
        code_runs.append(row)
        log(f"code_{task['id']}", {**row, "detail": detail[:60]})

    # 3. Tool calls
    tool_runs = []
    for tid, msgs, pred in TOOL_CASES:
        r, looped = ask(f"tool_{tid}", msgs, max_tokens=1024, tools=TOOLS, tool_choice="auto",
                        enable_thinking=False, **greedy)
        try:
            ok = bool(pred(r))
        except Exception:
            ok = False
        row = {"id": tid, "ok": ok, "score": float(ok), "outcome": outcome(r, ok, looped), "looped": looped}
        tool_runs.append(row)
        log(f"tool_{tid}", row)

    # 4. Long-context needle retrieval
    needle_runs = []
    for nlen in ([4000, 32000] if args.skip_100k else [4000, 32000, 100000]):
        prompt, key = make_needle_prompt(nlen, salt=42)
        r, looped = ask(f"needle_{nlen}", [{"role": "user", "content": prompt}],
                        max_tokens=256, enable_thinking=False, timeout=1200, **greedy)
        ok = key in r["content"]
        row = {"target_tokens": nlen, "prompt_tokens": r["prompt_tokens"], "ok": ok, "score": float(ok),
               "outcome": outcome(r, ok, looped), "looped": looped}
        needle_runs.append(row)
        log(f"needle_{nlen}", row)

    # 5. 300-item list, thinking off so the whole budget is the list itself
    list_runs = []
    for i in range(args.repeats):
        r, looped = ask(f"list300_{i}", [{"role": "user", "content": LIST_300_PROMPT}],
                        max_tokens=8192, seed=800 + i, enable_thinking=False, timeout=900, **sampled)
        distinct = count_distinct_list_items(r["content"])
        ok = distinct >= 295 and not looped and r["finish_reason"] != "length"
        row = {"run": i, "ok": ok, "score": list_prefix_score(r["content"]),
               "outcome": outcome(r, ok, looped, distinct > 0), "distinct": distinct,
               "finish_reason": r["finish_reason"], "looped": looped, "tokens": r["completion_tokens"]}
        list_runs.append(row)
        log(f"list300_{i}", row)
    raw_f.close()

    graded = {"chain": chain_runs, "math": math_runs, "code": code_runs,
              "tools": tool_runs, "needle": needle_runs, "list300": list_runs}
    scores: dict[str, Any] = {}
    for dom, rows in graded.items():
        name = {"tools": "tool"}.get(dom, dom)
        scores[f"{name}_pass"] = sum(1 for x in rows if x["ok"])
        scores[f"{name}_total"] = len(rows)
        scores[f"{name}_score"] = round(_mean_se([x["score"] for x in rows])[0], 4)
    scores["total_loops"] = len(loops)
    scores["total_runs"] = runs
    outcomes = {dom: {m: sum(1 for x in rows if x["outcome"] == m) for m in sorted({x["outcome"] for x in rows})}
                for dom, rows in graded.items()}
    print(f"[quality] SCORES: {json.dumps(scores)}", flush=True)
    print(f"[quality] OUTCOMES: {json.dumps(outcomes)}", flush=True)

    payload = {
        "gate": "qwen4_quality_v2",
        "graded": True,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "url": args.url,
        "model": args.model,
        "repeats": args.repeats,
        "freeze_hashes": hashes,
        "scores": scores,
        "outcomes": outcomes,
        "loops": loops,
        **graded,
    }
    out.write_text(json.dumps(payload, indent=2) + "\n")

    if args.compare:
        regs, warns = compare(payload, json.loads(Path(args.compare).read_text()))
        for w in warns:
            print(f"[quality] WARN: {w}", flush=True)
        if regs:
            print(f"[quality] FAIL (regressions): {regs}", flush=True)
            sys.exit(1)
        print("[quality] PASS: no regressions against reference", flush=True)


if __name__ == "__main__":
    main()
