#!/usr/bin/env bash
# Stop fast mode (Hibana) started by start.sh with MODE=fast.
set -euo pipefail
PIDFILE="$HOME/.cache/qwen4-fp8-hibana/hibana.pid"
[ -f "$PIDFILE" ] || { echo "stop-fast: not running"; exit 0; }
pid="$(cat "$PIDFILE")"
if kill -0 "$pid" 2>/dev/null; then
  kill -TERM "$pid"
  for _ in $(seq 1 60); do kill -0 "$pid" 2>/dev/null || break; sleep 2; done
  kill -0 "$pid" 2>/dev/null && { echo "stop-fast: pid $pid still running after 120 s" >&2; exit 1; }
fi
rm -f "$PIDFILE"
echo "stop-fast: stopped"
