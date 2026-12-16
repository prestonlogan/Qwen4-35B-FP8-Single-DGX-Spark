#!/usr/bin/env bash
# Fast mode: serve the official Qwen4-35B-A3B-FP8 checkpoint with the Hibana engine.
# Every weight stays 8-bit or higher; model and drafter revisions are pinned in the fork.
# Called by start.sh when MODE=fast (start.sh has already loaded .env).
set -euo pipefail
cd "$(dirname "$0")/.."
RECIPE_DIR="$PWD"

HIBANA_REPO="${HIBANA_REPO:-https://github.com/prestonlogan/hibana.git}"
HIBANA_REV="${HIBANA_REV:-62089c8344ae748eadee51a372f58330b3495b54}"
HIBANA_DIR="${HIBANA_DIR:-~/.cache/qwen4-fp8-hibana/hibana}"
HIBANA_DIR="${HIBANA_DIR/#\~/$HOME}"
STATE_DIR="$HOME/.cache/qwen4-fp8-hibana"
PIDFILE="$STATE_DIR/hibana.pid"
LOG="$STATE_DIR/hibana.log"
PORT="${PORT:-8000}"
HOST="${HOST:-0.0.0.0}"

die() { echo "fast-mode: $*" >&2; exit 1; }

command -v uv >/dev/null || die "uv is required (https://docs.astral.sh/uv/)"
command -v git >/dev/null || die "git is required"
[ -x /usr/local/cuda/bin/nvcc ] || die "CUDA 13 toolkit not found at /usr/local/cuda (Hibana compiles its kernels)"

if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  die "Hibana is already running (pid $(cat "$PIDFILE")); ./tools/stop-fast.sh first"
fi
if docker ps -q --filter name='^qwen4-35b-fp8-vllm$' 2>/dev/null | grep -q .; then
  die "the vLLM container qwen4-35b-fp8-vllm is running; docker compose down first (both modes need the GPU memory)"
fi
if curl -s -o /dev/null --max-time 3 "http://127.0.0.1:${PORT}/"; then
  die "port $PORT is already in use; stop that server or set PORT in .env"
fi
mkdir -p "$STATE_DIR"

# 1. Hibana, pinned.
if [ ! -d "$HIBANA_DIR/.git" ]; then
  git clone --quiet "$HIBANA_REPO" "$HIBANA_DIR"
fi
if [ "$(git -C "$HIBANA_DIR" rev-parse HEAD)" != "$HIBANA_REV" ]; then
  git -C "$HIBANA_DIR" fetch --quiet origin
  git -C "$HIBANA_DIR" checkout --quiet --detach "$HIBANA_REV"
fi
(cd "$HIBANA_DIR" && uv sync --quiet)

# 2. Same freeze protection as the vLLM path: drop the page cache before loading.
sync
if docker image inspect busybox:1 >/dev/null 2>&1; then
  docker run --rm --privileged busybox:1 \
    sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches' \
    && echo "fast-mode: dropped page cache" \
    || echo "fast-mode: drop_caches failed (continuing anyway)" >&2
else
  echo "fast-mode: busybox:1 image not present; skipping cache drop" >&2
fi

# 3. Serve. HF_HOME follows HF_CACHE, so the FP8 checkpoint is shared with vLLM mode.
# Hibana downloads whatever is missing there (the drafter is a different repo).
HF_CACHE="${HF_CACHE:-~/.cache/huggingface}"
export HF_HOME="${HF_CACHE/#\~/$HOME}"
HIBANA_CONFIG_FILE="${HIBANA_CONFIG_FILE:-tools/hibana-fast.env}"
case "$HIBANA_CONFIG_FILE" in /*) ;; *) HIBANA_CONFIG_FILE="$RECIPE_DIR/$HIBANA_CONFIG_FILE" ;; esac
[ -f "$HIBANA_CONFIG_FILE" ] || die "config file $HIBANA_CONFIG_FILE not found"
export HIBANA_CONFIG_FILE
export HIBANA_MODEL_ALIAS="${SERVED_MODEL_NAME:-Qwen4-35B-A3B}"
# Startup measurements and the SSD prefix cache (up to HIBANA_SSD_GIB) live here.
export HIBANA_RESULTS="${HIBANA_RESULTS:-$STATE_DIR/results}"
# Own compile cache: a ~/.triton left root-owned by an earlier container run
# would otherwise stop the first kernel build.
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$STATE_DIR/triton}"
mkdir -p "$TRITON_CACHE_DIR" "$HIBANA_RESULTS"
[ -f "$LOG" ] && mv -f "$LOG" "$LOG.1"
cd "$HIBANA_DIR"
nohup uv run hibana serve qwen4_fp8 --host "$HOST" --port "$PORT" >"$LOG" 2>&1 &
echo $! >"$PIDFILE"
echo "fast-mode: Hibana starting (pid $(cat "$PIDFILE"), log $LOG)"
echo "fast-mode: the first start compiles kernels (a few minutes)"

# 4. Wait for health.
for _ in $(seq 1 180); do
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; then
    echo
    echo "Qwen4-35B-A3B FP8 (fast mode, Hibana) serving at http://127.0.0.1:${PORT}/v1"
    echo "Run ./tools/check.py to verify all capabilities; ./tools/stop-fast.sh stops it."
    exit 0
  fi
  kill -0 "$(cat "$PIDFILE")" 2>/dev/null || { tail -n 40 "$LOG" >&2; rm -f "$PIDFILE"; die "Hibana exited during startup"; }
  sleep 5
done
die "not healthy after 15 minutes; see $LOG"
