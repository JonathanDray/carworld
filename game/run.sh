#!/usr/bin/env bash
set -euo pipefail

absolute() {
  echo "$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
}
if [[ -n "${DATA:-}" ]]; then DATA=$(absolute "$DATA"); fi
if [[ -n "${VAE:-}" ]]; then VAE=$(absolute "$VAE"); fi
cd "$(dirname "$0")"

PORT="${PORT:-8770}"
PYTHON="${PYTHON:-python3}"
LOG="server.log"

if [[ "${1:-}" == "--stop" ]]; then
  pkill -f "server/server.py --port $PORT" && echo "Server stopped." || echo "Server was not running."
  exit 0
fi

if ! curl -s "http://localhost:$PORT/status" > /dev/null; then
  nohup "$PYTHON" server/server.py --port "$PORT" ${DATA:+--data "$DATA"} ${VAE:+--vae "$VAE"} >> "$LOG" 2>&1 &
  for _ in $(seq 50); do
    curl -s "http://localhost:$PORT/status" > /dev/null && break
    sleep 0.2
  done
fi

URL="http://localhost:$PORT/${1:+?$1}"
if command -v powershell.exe > /dev/null; then
  (cd /mnt/c && powershell.exe -NoProfile -Command "Start-Process chrome '$URL'")
elif command -v xdg-open > /dev/null; then
  xdg-open "$URL" > /dev/null 2>&1 &
elif command -v open > /dev/null; then
  open "$URL"
fi
echo "CarWorld: $URL"
