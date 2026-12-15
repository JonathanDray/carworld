#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 2 ]; then
  echo "usage: game/collect/collect.sh SERIES FRAMES [URL_OPTIONS]" >&2
  echo "example: game/collect/collect.sh signs_160 200000 'signs=1&distance=160'" >&2
  exit 1
fi

GAME="$(cd "$(dirname "$0")/.." && pwd)"
SERIES=$1
FRAMES=$2
OPTIONS=${3:-}
PORT=${PORT:-8771}
PYTHON=${PYTHON:-python3}
DATA=${DATA:-$(dirname "$GAME")/data}
CHROME=${CHROME:-$(command -v google-chrome || command -v chromium || command -v chromium-browser || true)}

if [ -z "$CHROME" ]; then
  echo "set CHROME to a Chrome or Chromium binary" >&2
  exit 1
fi
if [ -e /dev/dxg ]; then
  export GALLIUM_DRIVER=d3d12
fi

WORK=$(mktemp -d)
SERVER_PID=
CHROME_PID=
stop() {
  if [ -n "$1" ]; then
    kill "$1" 2>/dev/null || true
    wait "$1" 2>/dev/null || true
  fi
}
cleanup() {
  stop "$CHROME_PID"
  stop "$SERVER_PID"
  sleep 1
  rm -rf "$WORK" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

"$PYTHON" "$GAME/server/server.py" --port "$PORT" --host 127.0.0.1 --data "$DATA" > "$WORK/server.log" 2>&1 &
SERVER_PID=$!
for _ in $(seq 50); do
  curl -sf "http://127.0.0.1:$PORT/status" > /dev/null && break
  sleep 0.1
done

"$CHROME" --headless=new --no-sandbox --use-angle=gl --ignore-gpu-blocklist \
  --user-data-dir="$WORK/profile" \
  "http://127.0.0.1:$PORT/?mode=collect&camera=model&series=$SERIES&$OPTIONS" > "$WORK/chrome.log" 2>&1 &
CHROME_PID=$!

start=$(date +%s)
saved=0
while [ "$saved" -lt "$FRAMES" ]; do
  if ! kill -0 "$CHROME_PID" 2>/dev/null; then
    echo "the browser stopped before the end" >&2
    exit 1
  fi
  sleep 5
  saved=$(awk -v prefix="$SERIES/" 'index($1, prefix) == 1 { total += $2 } END { print total + 0 }' "$WORK/server.log")
  echo "$SERIES: $saved / $FRAMES frames ($(( $(date +%s) - start )) s)"
done
echo "done: $saved frames saved to $DATA/$SERIES"
