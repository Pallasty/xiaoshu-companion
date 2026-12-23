#!/usr/bin/env bash
# MI50 (16 GiB VRAM) Single-Slot Deep/Specialist Switcher for aio2
#
# Note: 2B fast model (:18081) has been retired; all 16 GiB MI50 VRAM is dedicated
# to the active deep/specialist model slot so we never double-book GPU memory.
#
# Usage:
#   bash scripts/slot_switch.sh status
#   bash scripts/slot_switch.sh qwen4          # Restore default MI50 Vulkan Qwen4-35B IQ3_XXS + mmproj
#   bash scripts/slot_switch.sh zdtaichu51     # Free MI50 VRAM for ZDTaichu5.1-4B A/B evaluation

set -euo pipefail

RUNTIME_DIR="${XIAOSHU_RUNTIME_DIR:-/4TNVMe3/xiaoshu-companion-runtime}"
LOG_DIR="$RUNTIME_DIR/logs"
PID_DIR="$RUNTIME_DIR/pids"
QWEN4_PID_FILE="$PID_DIR/qwen4-server.pid"
QWEN4_BIN="$RUNTIME_DIR/src/llama.cpp/build-vulkan/bin/llama-server"
QWEN4_MODEL="$RUNTIME_DIR/models/qwen4-gsq-rco/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
QWEN4_MMPROJ="$RUNTIME_DIR/models/qwen4-gsq-rco/mmproj-Qwen4-35B-A3B-BF16.gguf"
ZDT_MODEL_DIR="${ZDT_MODEL_DIR:-$RUNTIME_DIR/models/ZDTaichu5.1-4B}"

cmd="${1:-status}"

show_status() {
  echo "=== MI50 16 GiB Dedicated Slot Status (2B retired) ==="
  if curl -sf http://127.0.0.1:18082/health >/dev/null 2>&1; then
    echo "  Default (:18082 Qwen4-35B IQ3_XXS) : ONLINE"
  else
    echo "  Default (:18082 Qwen4-35B IQ3_XXS) : OFFLINE"
  fi
  if curl -sf http://127.0.0.1:18093/health >/dev/null 2>&1; then
    echo "  Specialist (:18093 ZDTaichu5.1-4B) : ONLINE"
  else
    echo "  Specialist (:18093 ZDTaichu5.1-4B) : OFFLINE (weights: $ZDT_MODEL_DIR)"
  fi
  if [ -r /sys/class/drm/card0/device/mem_info_vram_used ]; then
    used=$(cat /sys/class/drm/card0/device/mem_info_vram_used)
    total=$(cat /sys/class/drm/card0/device/mem_info_vram_total)
    awk -v u="$used" -v t="$total" 'BEGIN { printf "  MI50 VRAM                          : %.2f / %.2f GiB\n", u/1073741824, t/1073741824 }'
  fi
}

stop_qwen4() {
  if systemctl --user is-active --quiet xiaoshu-qwen4.service 2>/dev/null; then
    systemctl --user stop xiaoshu-qwen4.service
  else
    pkill -f "llama-server.*--port 18082" 2>/dev/null || true
  fi
  rm -f "$QWEN4_PID_FILE"
  sleep 2
}

stop_zdtaichu() {
  pkill -f "serve_zdtaichu51.py" 2>/dev/null || true
  docker rm -f xiaoshu-zdtaichu51 >/dev/null 2>&1 || true
  sleep 1
}

start_qwen4() {
  mkdir -p "$LOG_DIR" "$PID_DIR"
  if curl -sf http://127.0.0.1:18082/health >/dev/null 2>&1; then
    echo "[slot_switch] Qwen4-35B (:18082) already online."
    return 0
  fi
  if systemctl --user list-unit-files xiaoshu-qwen4.service 2>/dev/null | grep -q xiaoshu-qwen4.service; then
    echo "[slot_switch] Starting xiaoshu-qwen4.service via systemd..."
    systemctl --user start xiaoshu-qwen4.service
  else
    echo "[slot_switch] Starting MI50 Vulkan Qwen4-35B IQ3_XXS + mmproj on :18082..."
    nohup "$QWEN4_BIN" \
      -m "$QWEN4_MODEL" \
      --mmproj "$QWEN4_MMPROJ" \
      --device Vulkan1 -ngl 99 --n-cpu-moe 3 -ot per_layer_token_embd=CPU \
      --load-mode none -t 16 --poll 0 -c 8192 -np 1 -ctk q8_0 -ctv q8_0 \
      --image-max-tokens 1024 -fa on --jinja --reasoning-format none \
      --host 127.0.0.1 --port 18082 --alias qwen4 \
      > "$LOG_DIR/qwen4-server.log" 2>&1 &
    echo $! > "$QWEN4_PID_FILE"
  fi
  for i in $(seq 1 45); do
    if curl -sf http://127.0.0.1:18082/health >/dev/null 2>&1; then
      echo "[slot_switch] Qwen4-35B (:18082) ready in ${i}s"
      return 0
    fi
    sleep 1
  done
  echo "[slot_switch] ERROR: Qwen4-35B failed to become healthy within 45s" >&2
  exit 1
}

case "$cmd" in
  status)
    show_status
    ;;
  qwen4)
    stop_zdtaichu
    start_qwen4
    show_status
    ;;
  zdtaichu51)
    if [ ! -d "$ZDT_MODEL_DIR" ]; then
      echo "[slot_switch] Weights not found at: $ZDT_MODEL_DIR" >&2
      exit 1
    fi
    stop_qwen4
    stop_zdtaichu
    show_status
    ;;
  *)
    echo "Usage: $0 {status|qwen4|zdtaichu51}" >&2
    exit 2
    ;;
esac
