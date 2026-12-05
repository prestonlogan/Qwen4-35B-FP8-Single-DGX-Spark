#!/usr/bin/env python3
"""Shared stdlib-only helpers for frozen Qwen4-35B-A3B benchmarks and quality gates."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from typing import Any


DEFAULT_URL = os.environ.get("QWEN4_URL", "http://127.0.0.1:8000")
DEFAULT_MODEL = os.environ.get("QWEN4_MODEL", "Qwen4-35B-A3B")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_freeze_manifest(bench_dir: Path | None = None) -> dict[str, str]:
    """Verify SHA-256 hashes of all frozen bench scripts against FREEZE.sha256."""
    root = bench_dir or Path(__file__).resolve().parent
    manifest = root / "FREEZE.sha256"
    if not manifest.exists():
        raise SystemExit(f"Missing freeze manifest: {manifest}")
    checked: dict[str, str] = {}
    for raw in manifest.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        expected, rel = line.split(None, 1)
        target = root / rel.strip()
        if not target.exists():
            raise SystemExit(f"Frozen file missing: {target}")
        actual = sha256_file(target)
        if actual != expected:
            raise SystemExit(
                f"Frozen hash mismatch for {rel}: expected {expected}, got {actual}"
            )
        checked[rel] = actual
    return checked


def make_two_color_png(
    width: int = 512,
    height: int = 512,
    left: tuple[int, int, int] = (220, 30, 30),
    right: tuple[int, int, int] = (30, 60, 220),
) -> bytes:
    """Create a deterministic RGB PNG with left and right color halves."""
    row = b"\x00" + bytes(left) * (width // 2) + bytes(right) * (width - width // 2)

    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(row * height))
        + chunk(b"IEND", b"")
    )


def image_data_url(
    width: int = 512,
    height: int = 512,
    left: tuple[int, int, int] = (220, 30, 30),
    right: tuple[int, int, int] = (30, 60, 220),
) -> str:
    b64 = base64.b64encode(make_two_color_png(width, height, left, right)).decode("ascii")
    return f"data:image/png;base64,{b64}"


def stream_chat(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 1024,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    seed: int | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | None = None,
    reasoning_effort: str | None = None,
    enable_thinking: bool | None = None,
    extra_body: dict[str, Any] | None = None,
    timeout: int = 900,
) -> dict[str, Any]:
    """Stream one /v1/chat/completions request and collect exact timing and outputs."""
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if temperature is not None:
        body["temperature"] = temperature
    if top_p is not None:
        body["top_p"] = top_p
    if top_k is not None:
        body["top_k"] = top_k
    if seed is not None:
        body["seed"] = seed
    if tools is not None:
        body["tools"] = tools
    if tool_choice is not None:
        body["tool_choice"] = tool_choice
    ctk: dict[str, Any] = {}
    if enable_thinking is not None:
        ctk["enable_thinking"] = enable_thinking
    if reasoning_effort is not None:
        body["reasoning_effort"] = reasoning_effort
        ctk["reasoning_effort"] = reasoning_effort
    if ctk:
        body["chat_template_kwargs"] = ctk
    if extra_body:
        body.update(extra_body)

    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first: float | None = None
    t_last: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_by_idx: dict[int, dict[str, Any]] = {}
    finish_reason: str | None = None
    usage: dict[str, Any] = {}
    chunks = 0

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            d = json.loads(payload)
            if d.get("usage"):
                usage = d["usage"]
            for choice in d.get("choices") or []:
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
                delta = choice.get("delta") or {}
                rc = delta.get("reasoning_content") or delta.get("reasoning")
                cc = delta.get("content")
                tcs = delta.get("tool_calls")
                emitted = False
                if rc:
                    reasoning_parts.append(rc)
                    emitted = True
                if cc:
                    content_parts.append(cc)
                    emitted = True
                if tcs:
                    emitted = True
                    for tc in tcs:
                        idx = tc.get("index", 0)
                        slot = tool_calls_by_idx.setdefault(
                            idx,
                            {
                                "id": tc.get("id") or f"call_{idx}",
                                "type": tc.get("type") or "function",
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        if tc.get("id"):
                            slot["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            slot["function"]["arguments"] += fn["arguments"]
                if emitted:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    chunks += 1

    t_end = time.perf_counter()
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    cached_tokens = int(
        (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    )
    ttft = (t_first - t0) if t_first is not None else (t_end - t0)
    decode_s = (t_last - t_first) if (t_first is not None and t_last is not None) else 0.0
    decode_tok_s = (
        (completion_tokens - 1) / decode_s
        if (completion_tokens > 1 and decode_s > 0)
        else 0.0
    )
    e2e_tok_s = completion_tokens / (t_end - t0) if (t_end > t0 and completion_tokens > 0) else 0.0
    prefill_tok_s = prompt_tokens / ttft if (ttft > 0 and prompt_tokens > 0) else 0.0

    tool_calls = [tool_calls_by_idx[i] for i in sorted(tool_calls_by_idx)]
    return {
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "tool_calls": tool_calls,
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "chunks": chunks,
        "ttft_s": round(ttft, 4),
        "decode_s": round(decode_s, 4),
        "wall_s": round(t_end - t0, 4),
        "decode_tok_s": round(decode_tok_s, 2),
        "e2e_tok_s": round(e2e_tok_s, 2),
        "prefill_tok_s": round(prefill_tok_s, 1),
        "t_start": t0,
        "t_first": t_first,
        "t_last": t_last,
    }


def detect_repetition(text: str) -> tuple[bool, str | None]:
    """Detect looping or degenerate repetition in reasoning or final content."""
    if not text:
        return False, None
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    streak = 1
    for i in range(1, len(lines)):
        a = re.sub(r"^\d+[\.\)\-:]\s*", "", lines[i - 1]).lower()
        b = re.sub(r"^\d+[\.\)\-:]\s*", "", lines[i]).lower()
        if len(a) >= 6 and a == b:
            streak += 1
            if streak >= 4:
                return True, f"repeated_line@{i - 2}"
        else:
            streak = 1
    words = text.split()
    if len(words) >= 64:
        counts: dict[str, int] = {}
        for i in range(len(words) - 12):
            gram = " ".join(words[i : i + 12])
            counts[gram] = counts.get(gram, 0) + 1
            if counts[gram] >= 4:
                return True, f"ngram12@{i}"
    return False, None


def get_mem_available_gib() -> float | None:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024 * 1024), 2)
    except OSError:
        return None
    return None


def get_models(base_url: str) -> list[str]:
    url = base_url.rstrip("/") + "/v1/models"
    with urllib.request.urlopen(url, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [item.get("id", "") for item in data.get("data", [])]
