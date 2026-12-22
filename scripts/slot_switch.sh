#!/usr/bin/env bash
# S1 Intermittent Cognition Slot Switcher for aio2 MI50 (16 GiB VRAM)
#
# Keeps S0 (EdgeIn-Omni-2B on :18081) always resident, and manages the swappable
# S1 specialist slot (:18082) cleanly so 16 GiB VRAM is never double-booked.
#
# Usage:
#   bash scripts/slot_switch.sh status
#   bash scripts/slot_switch.sh qwen4          # Restore default MI50 Vulkan Qwen4-35B+mmproj
#   bash scripts/slot_switch.sh zdtaichu51     # Print/run bounded ROCm container swap plan

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_DIR="${XIAOSHU_RUNTIME_DIR:-/4TNVMe3/xiaoshu-companion-runtime}"
PID_DIR="$RUNTIME_DIR/pids"
QWEN4_PID_FILE="$PID_DIR/qwen4-server.pid"
ZDT_MODEL_DIR="${ZDT_MODEL_DIR:-$RUNTIME_DIR/models/ZDTaichu5.1-4B}"
ROCM_IMAGE="${ZDT_ROCM_IMAGE:-xiaoshu-rocm71-gfx906:ubuntu26.04}"

cmd="${1:-status}"

show_status() {
  echo "=== MI50 Intermittent Cognition Slot Status ==="
  if curl -sf http://127.0.0.1:18081/health >/dev/null 2>&1; then
    echo "  S0 (:18081 EdgeIn-Omni-2B) : ONLINE"
  else
    echo "  S0 (:18081 EdgeIn-Omni-2B) : OFFLINE"
  fi
  if curl -sf http://127.0.0.1:18082/health >/dev/null 2>&1; then
    echo "  S1 (:18082 Qwen4-35B)      : ONLINE"
  else
    echo "  S1 (:18082 Qwen4-35B)      : OFFLINE"
  fi
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -qx 'xiaoshu-zdtaichu51'; then
    echo "  S1 (:18083 ZDTaichu5.1-4B) : ONLINE (container)"
  else
    echo "  S1 (:18083 ZDTaichu5.1-4B) : STOPPED (weights dir: $ZDT_MODEL_DIR)"
  fi
  if [ -r /sys/class/drm/card0/device/mem_info_vram_used ]; then
    used=$(cat /sys/class/drm/card0/device/mem_info_vram_used)
    total=$(cat /sys/class/drm/card0/device/mem_info_vram_total)
    awk -v u="$used" -v t="$total" 'BEGIN { printf "  MI50 VRAM                  : %.2f / %.2f GiB\n", u/1073741824, t/1073741824 }'
  fi
}

stop_qwen4() {
  if [ -f "$QWEN4_PID_FILE" ]; then
    pid="$(cat "$QWEN4_PID_FILE" 2>/dev/null || true)"
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      echo "[slot_switch] Stopping S1 Qwen4 (PID $pid) to free MI50 VRAM..."
      kill "$pid" || true
      sleep 2
    fi
    rm -f "$QWEN4_PID_FILE"
  fi
}

stop_zdtaichu() {
  if docker ps -a --format '{{.Names}}' 2>/dev/null | grep -qx 'xiaoshu-zdtaichu51'; then
    echo "[slot_switch] Stopping S1 ZDTaichu5.1-4B container..."
    docker rm -f xiaoshu-zdtaichu51 >/dev/null 2>&1 || true
    sleep 1
  fi
}

case "$cmd" in
  status)
    show_status
    ;;
  qwen4)
    stop_zdtaichu
    bash "$SCRIPT_DIR/start_all.sh"
    show_status
    ;;
  zdtaichu51)
    if [ ! -d "$ZDT_MODEL_DIR" ]; then
      echo "[slot_switch] Weights not found at: $ZDT_MODEL_DIR"
      echo "Download first via:"
      echo "  hf download TaichuAI/ZDTaichu5.1-4B --local-dir $ZDT_MODEL_DIR"
      exit 1
    fi
    stop_qwen4
    stop_zdtaichu
    echo "[slot_switch] S1 VRAM freed. Ready to launch ZDTaichu5.1-4B in $ROCM_IMAGE on MI50 (/dev/dri/renderD129)."
    echo "After benchmark, restore default companion stack with: bash scripts/slot_switch.sh qwen4"
    show_status
    ;;
  *)
    echo "Usage: $0 {status|qwen4|zdtaichu51}" >&2
    exit 2
    ;;
esac
