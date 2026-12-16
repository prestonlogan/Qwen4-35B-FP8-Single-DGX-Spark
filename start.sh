#!/usr/bin/env bash
# Start the Qwen4-35B-A3B FP8 vLLM stack on a single DGX Spark.
# Includes GB10 unified-memory freeze protection.
set -euo pipefail
cd "$(dirname "$0")"

if [ -f .env ]; then
  # Load .env without clobbering variables already set in the caller's
  # environment, so one-off overrides like `SPECULATIVE_CONFIG=off ./start.sh`
  # survive. Handles comments, blank lines, and optional quotes.
  while IFS= read -r line || [ -n "$line" ]; do
    case "$line" in
      ''|'#'*) continue ;;
    esac
    key="${line%%=*}"
    case "$key" in
      ''|*[!A-Za-z0-9_]*) continue ;;
    esac
    if [ -z "${!key+x}" ]; then
      val="${line#*=}"
      case "$val" in
        \"*\") val="${val#\"}"; val="${val%\"}" ;;
        \'*\') val="${val#\'}"; val="${val%\'}" ;;
      esac
      export "$key=$val"
    fi
  done < .env
fi

# MODE=fast serves with the Hibana engine, still 8-bit or higher (README "Fast mode").
if [ "${MODE:-standard}" = "fast" ]; then
  exec ./tools/fast-mode.sh
fi
HIBANA_PID="$HOME/.cache/qwen4-fp8-hibana/hibana.pid"
if [ -f "$HIBANA_PID" ] && kill -0 "$(cat "$HIBANA_PID")" 2>/dev/null; then
  echo "start.sh: fast mode (Hibana) is running; ./tools/stop-fast.sh first" >&2
  exit 1
fi

UTIL="${GPU_MEMORY_UTILIZATION:-0.60}"
if [ "${ALLOW_HIGH_UTIL:-0}" != "1" ] && \
   awk -v u="$UTIL" 'BEGIN { exit !(u > 0.68) }'; then
  echo "start.sh: refusing GPU_MEMORY_UTILIZATION=$UTIL (> 0.68)." >&2
  echo "  On the 128 GB unified-memory GB10 this risks a host hard freeze." >&2
  echo "  Set ALLOW_HIGH_UTIL=1 to override." >&2
  exit 1
fi

KERNEL_CACHE="${KERNEL_CACHE:-~/.cache/qwen4-vllm}"
KERNEL_CACHE="${KERNEL_CACHE/#\~/$HOME}"
mkdir -p "$KERNEL_CACHE"/{vllm,flashinfer,triton}

# Drop page cache before boot: weight loading plus page cache has driven
# MemFree low enough to hard-freeze another GB10 even with MemAvailable OK.
sync
if docker image inspect busybox:1 >/dev/null 2>&1; then
  docker run --rm --privileged busybox:1 \
    sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches' \
    && echo "start.sh: dropped page cache" \
    || echo "start.sh: drop_caches failed (continuing anyway)" >&2
else
  echo "start.sh: busybox:1 image not present; skipping cache drop" >&2
  echo "          (docker pull busybox:1 enables the freeze-protection drop)" >&2
fi

docker compose up -d --wait

PORT="${PORT:-8000}"
echo
echo "Qwen4-35B-A3B serving at http://127.0.0.1:${PORT}/v1"
echo "Run ./tools/check.py to verify all capabilities."
