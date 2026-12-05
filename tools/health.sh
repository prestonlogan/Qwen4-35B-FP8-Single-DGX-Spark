#!/usr/bin/env bash
# Healthcheck: exit 0 on HTTP 200 from /health, else 1.
PORT="${PORT:-8000}"
URL="http://127.0.0.1:${PORT}/health"
if command -v curl >/dev/null 2>&1; then
  [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 4 "$URL" || echo 000)" = "200" ] && exit 0
  exit 1
fi
python3 - "$URL" << 'PY'
import sys, urllib.request
try:
    with urllib.request.urlopen(sys.argv[1], timeout=4) as r:
        sys.exit(0 if r.status == 200 else 1)
except Exception:
    sys.exit(1)
PY
