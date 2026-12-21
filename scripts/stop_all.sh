#!/usr/bin/env bash
set -euo pipefail

RUNTIME_DIR="${XIAOSHU_RUNTIME_DIR:-/4TNVMe3/xiaoshu-companion-runtime}"
PID_DIR="$RUNTIME_DIR/pids"

for name in companion qwen4-server llama-server; do
  pf="$PID_DIR/${name}.pid"
  if [ -f "$pf" ]; then
    pid="$(cat "$pf")"
    if kill -0 "$pid" 2>/dev/null; then
      echo "[stop_all] Stopping $name (pid $pid)..."
      kill "$pid" 2>/dev/null || true
      for _ in $(seq 1 10); do
        kill -0 "$pid" 2>/dev/null || break
        sleep 0.3
      done
      kill -9 "$pid" 2>/dev/null || true
    fi
    rm -f "$pf"
  fi
done
echo "[stop_all] Done."
