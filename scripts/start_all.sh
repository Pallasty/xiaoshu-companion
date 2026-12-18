#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME_DIR="${XIAOSHU_RUNTIME_DIR:-/4TNVMe3/xiaoshu-companion-runtime}"
LOG_DIR="$RUNTIME_DIR/logs"
PID_DIR="$RUNTIME_DIR/pids"
mkdir -p "$LOG_DIR" "$PID_DIR"

LLAMA_BIN="$RUNTIME_DIR/bin/llama-server"
LLAMA_LIB="/home/pallasting/llamacpp-p0/llama.cpp/build/bin"
MODEL_PATH="${XIAOSHU_FAST_MODEL_PATH:-$RUNTIME_DIR/probes/edgein-omni-2b/gguf/edgeinstant-thinker-q8_0.gguf}"
MMPROJ_PATH="${XIAOSHU_FAST_MMPROJ_PATH:-$RUNTIME_DIR/probes/edgein-omni-2b/gguf/mmproj-edgeinstant-vision-f16.gguf}"
TEMPLATE_PATH="${XIAOSHU_FAST_TEMPLATE_PATH:-$RUNTIME_DIR/probes/edgein-omni-2b/gguf/chat_template.jinja}"
VENV_PY="$RUNTIME_DIR/venv/bin/python"
CERT_FILE="$RUNTIME_DIR/certs/lan.crt"
KEY_FILE="$RUNTIME_DIR/certs/lan.key"
PORT="${XIAOSHU_PORT:-8443}"

# Detect MI50 Vulkan device index cleanly.
VK_IDX="$(LD_LIBRARY_PATH="$LLAMA_LIB" "$LLAMA_LIB/llama-cli" --list-devices 2>&1 \
  | grep -iE 'MI50|MI60|VEGA20|Instinct' | grep -oE 'Vulkan[0-9]+' | head -n1 | grep -oE '[0-9]+' || true)"
VK_IDX="${VK_IDX:-1}"

# 1. Start MI50 Vulkan llama-server if not already healthy.
if ! curl -sS -m 1 http://127.0.0.1:18081/health 2>/dev/null | grep -q '"ok"'; then
  echo "[start_all] Starting MI50 Vulkan llama-server on Vulkan${VK_IDX} (127.0.0.1:18081)..."
  EXTRA_ARGS=()
  if [ -n "$MMPROJ_PATH" ] && [ -f "$MMPROJ_PATH" ]; then
    EXTRA_ARGS+=(--mmproj "$MMPROJ_PATH")
  fi
  if [ -n "$TEMPLATE_PATH" ] && [ -f "$TEMPLATE_PATH" ]; then
    EXTRA_ARGS+=(--chat-template-file "$TEMPLATE_PATH" --jinja --reasoning-format none --reasoning-budget 0 --alias edgeinstant)
  fi
  nohup env GGML_VK_VISIBLE_DEVICES="$VK_IDX" LD_LIBRARY_PATH="$LLAMA_LIB" \
    "$LLAMA_BIN" \
    -m "$MODEL_PATH" \
    "${EXTRA_ARGS[@]}" \
    -ngl 99 -c 4096 --host 127.0.0.1 --port 18081 \
    > "$LOG_DIR/llama-server.log" 2>&1 &
  echo $! > "$PID_DIR/llama-server.pid"

  for i in $(seq 1 30); do
    if curl -sS -m 1 http://127.0.0.1:18081/health 2>/dev/null | grep -q '"ok"'; then
      echo "[start_all] MI50 llama-server ready in ${i}s"
      break
    fi
    sleep 1
  done
  curl -sS -m 2 http://127.0.0.1:18081/health | grep -q '"ok"' || {
    echo "[start_all] ERROR: llama-server failed to start. See $LOG_DIR/llama-server.log"
    exit 1
  }
else
  echo "[start_all] MI50 llama-server already running on 127.0.0.1:18081"
fi

# 2. Start HTTPS FastAPI + WebSocket companion server.
if ! curl -skS -m 1 "https://127.0.0.1:${PORT}/healthz" 2>/dev/null | grep -q '"ok":true'; then
  echo "[start_all] Starting Xiaoshu Companion HTTPS server on 0.0.0.0:${PORT}..."
  cd "$REPO_DIR"
  nohup "$VENV_PY" -m uvicorn server.app:app \
    --host 0.0.0.0 \
    --port "$PORT" \
    --ssl-certfile "$CERT_FILE" \
    --ssl-keyfile "$KEY_FILE" \
    > "$LOG_DIR/companion.log" 2>&1 &
  echo $! > "$PID_DIR/companion.pid"

  for i in $(seq 1 30); do
    if curl -skS -m 1 "https://127.0.0.1:${PORT}/healthz" 2>/dev/null | grep -q '"ok":true'; then
      echo "[start_all] Companion HTTPS server ready in ${i}s"
      break
    fi
    sleep 1
  done
  curl -skS -m 2 "https://127.0.0.1:${PORT}/healthz" | grep -q '"ok":true' || {
    echo "[start_all] ERROR: Companion server failed to start. See $LOG_DIR/companion.log"
    exit 1
  }
else
  echo "[start_all] Companion HTTPS server already running on port ${PORT}"
fi

LAN_IP="$(ip -4 -o addr show scope global 2>/dev/null | awk '$2 !~ /^(docker|br-|tun|utun)/ {split($4,a,"/"); print a[1]; exit}')"
echo ""
echo "=== Xiaoshu Companion Stage 1 LIVE ==="
echo "  Mobile / Tablet PWA : https://${LAN_IP:-192.168.1.9}:${PORT}/"
echo "  Parent Status JSON  : https://${LAN_IP:-192.168.1.9}:${PORT}/api/parent/status"
echo "  Logs                : $LOG_DIR"
