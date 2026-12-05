#!/usr/bin/env python3
"""Functional checks for the Qwen4-35B-A3B vLLM server on a DGX Spark.

Stdlib only. Usage: ./tools/check.py [--url http://127.0.0.1:8000] [--model Qwen4-35B-A3B]
Exits non-zero if any check fails.
"""
from __future__ import annotations

import argparse
import base64
import json
import struct
import sys
import time
import urllib.request
import zlib


def post(url, payload, timeout=300):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def png_b64(w=512, h=512):
    """Left half red, right half blue PNG as a data URL."""
    raw = b""
    for _ in range(h):
        raw += b"\x00" + b"\xff\x00\x00" * (w // 2) + b"\x00\x00\xff" * (w // 2)

    def chunk(t, d):
        c = t + d
        return struct.pack(">I", len(d)) + c + struct.pack(">I", zlib.crc32(c))

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
           + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="Qwen4-35B-A3B")
    args = ap.parse_args()
    base, model = args.url.rstrip("/"), args.model

    def chat(messages, **kw):
        p = {"model": model, "messages": messages, "max_tokens": kw.pop("max_tokens", 256)}
        p.update(kw)
        return post(base + "/v1/chat/completions", p)

    checks = []

    def run(name, fn):
        try:
            ok, detail = fn()
        except Exception as e:
            ok, detail = False, repr(e)
        checks.append((name, ok))
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {detail}")

    def c_models():
        with urllib.request.urlopen(base + "/v1/models", timeout=10) as r:
            m = json.loads(r.read())
        ids = [d["id"] for d in m["data"]]
        return model in ids, f"served={ids}"

    def c_think_on():
        r = chat([{"role": "user", "content": "What is 17*23? Think briefly."}],
                 max_tokens=300)
        msg = r["choices"][0]["message"]
        rc = msg.get("reasoning_content") or msg.get("reasoning") or ""
        content = msg.get("content") or ""
        ok = bool(rc) and bool(content.strip()) and "<think>" not in content
        return ok, f"reasoning_len={len(rc)} content={content[:80]!r}"

    def c_think_off_kwargs():
        r = chat([{"role": "user", "content": "Say hello in one word."}],
                 max_tokens=60, chat_template_kwargs={"enable_thinking": False})
        msg = r["choices"][0]["message"]
        rc = msg.get("reasoning_content") or msg.get("reasoning") or ""
        content = msg.get("content") or ""
        return not rc and bool(content.strip()), f"content={content[:60]!r}"

    def c_think_off_effort():
        r = chat([{"role": "user", "content": "Say hello in one word."}],
                 max_tokens=60, reasoning_effort="none")
        msg = r["choices"][0]["message"]
        rc = msg.get("reasoning_content") or msg.get("reasoning") or ""
        content = msg.get("content") or ""
        return not rc and bool(content.strip()), f"content={content[:60]!r}"

    tools = [{"type": "function", "function": {
        "name": "create_event",
        "description": "Create a calendar event",
        "parameters": {"type": "object",
                       "properties": {"title": {"type": "string"},
                                      "date": {"type": "string"},
                                      "time": {"type": "string"}},
                       "required": ["title", "date"]}}}]
    user_msg = "Schedule a dentist appointment on 2026-12-10 at 3pm."

    def c_tool_call():
        r = chat([{"role": "user", "content": user_msg}], max_tokens=300,
                 tools=tools, tool_choice="auto",
                 chat_template_kwargs={"enable_thinking": False})
        msg = r["choices"][0]["message"]
        tcs = msg.get("tool_calls") or []
        ok = bool(tcs) and tcs[0]["function"]["name"] == "create_event"
        return ok, f"tool_calls={json.dumps(tcs)[:160]}"

    def c_tool_roundtrip():
        r = chat([{"role": "user", "content": user_msg}], max_tokens=300,
                 tools=tools, tool_choice="auto",
                 chat_template_kwargs={"enable_thinking": False})
        msg = r["choices"][0]["message"]
        tcs = msg.get("tool_calls") or []
        if not tcs:
            return False, "no tool_calls in first response"
        tc = tcs[0]
        msgs = [{"role": "user", "content": user_msg},
                {"role": "assistant", "content": msg.get("content") or "",
                 "tool_calls": tcs},
                {"role": "tool", "tool_call_id": tc["id"], "name": "create_event",
                 "content": json.dumps({"ok": True, "event_id": "evt_42"})}]
        r2 = chat(msgs, max_tokens=150, tools=tools,
                  chat_template_kwargs={"enable_thinking": False})
        c2 = r2["choices"][0]["message"].get("content") or ""
        return bool(c2.strip()), f"content={c2[:120]!r}"

    def c_streaming():
        payload = {"model": model, "stream": True, "max_tokens": 120,
                   "messages": [{"role": "user", "content": "Count from 1 to 5."}]}
        req = urllib.request.Request(
            base + "/v1/chat/completions", data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
        rc_d = content_d = ""
        n = 0
        with urllib.request.urlopen(req, timeout=120) as r:
            for line in r:
                line = line.decode().strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                n += 1
                d = json.loads(line[5:])
                delta = d["choices"][0].get("delta", {})
                rc_d += delta.get("reasoning_content") or ""
                content_d += delta.get("content") or ""
        return n > 0 and bool(content_d.strip()), \
            f"chunks={n} reasoning_len={len(rc_d)} content={content_d[:80]!r}"

    def c_image():
        r = chat([{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": png_b64()}},
            {"type": "text",
             "text": "What color is on the left and what color is on the right? "
                     "Answer briefly."}]}], max_tokens=200)
        content = (r["choices"][0]["message"].get("content") or "").lower()
        return "red" in content and "blue" in content, f"content={content[:120]!r}"

    def c_speed():
        t0 = time.time()
        r = chat([{"role": "user",
                   "content": "Write a one-paragraph note about tea."}],
                 max_tokens=128, temperature=0,
                 chat_template_kwargs={"enable_thinking": False})
        dt = time.time() - t0
        u = r.get("usage", {})
        ct = u.get("completion_tokens", 0)
        return ct > 0, f"{ct} tok in {dt:.1f}s = {ct/dt:.1f} tok/s"

    run("models", c_models)
    run("thinking on", c_think_on)
    run("thinking off (chat_template_kwargs)", c_think_off_kwargs)
    run("thinking off (reasoning_effort=none)", c_think_off_effort)
    run("tool call", c_tool_call)
    run("tool round trip", c_tool_roundtrip)
    run("streaming", c_streaming)
    run("image input", c_image)
    run("speed", c_speed)

    failed = [n for n, ok in checks if not ok]
    print()
    if failed:
        print(f"{len(failed)} check(s) FAILED: {', '.join(failed)}")
        sys.exit(1)
    print(f"all {len(checks)} checks passed")


if __name__ == "__main__":
    main()
