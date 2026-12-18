#!/usr/bin/env bash
# Foreground runner for the MI50 Vulkan fast-route llama-server.
# Intended to be supervised by systemd (xiaoshu-fast-llm.service); do not daemonize here.
set -euo pipefail

RUNTIME_DIR="${XIAOSHU_RUNTIME_DIR:-/4TNVMe3/xiaoshu-companion-runtime}"
LLAMA_BIN="$RUNTIME_DIR/bin/llama-server"
LLAMA_LIB="/home/pallasting/llamacpp-p0/llama.cpp/build/bin"
MODEL_PATH="${XIAOSHU_FAST_MODEL_PATH:-$RUNTIME_DIR/probes/edgein-omni-2b/gguf/edgeinstant-thinker-q8_0.gguf}"
MMPROJ_PATH="${XIAOSHU_FAST_MMPROJ_PATH:-$RUNTIME_DIR/probes/edgein-omni-2b/gguf/mmproj-edgeinstant-vision-f16.gguf}"
TEMPLATE_PATH="${XIAOSHU_FAST_TEMPLATE_PATH:-$RUNTIME_DIR/probes/edgein-omni-2b/gguf/chat_template.jinja}"

VK_IDX="$(LD_LIBRARY_PATH="$LLAMA_LIB" "$LLAMA_LIB/llama-cli" --list-devices 2>&1 \
  | grep -iE 'MI50|MI60|VEGA20|Instinct' | grep -oE 'Vulkan[0-9]+' | head -n1 | grep -oE '[0-9]+' || true)"
VK_IDX="${VK_IDX:-1}"

EXTRA_ARGS=()
if [ -n "$MMPROJ_PATH" ] && [ -f "$MMPROJ_PATH" ]; then
  EXTRA_ARGS+=(--mmproj "$MMPROJ_PATH")
fi
if [ -n "$TEMPLATE_PATH" ] && [ -f "$TEMPLATE_PATH" ]; then
  EXTRA_ARGS+=(--chat-template-file "$TEMPLATE_PATH" --jinja --reasoning-format none --reasoning-budget 0 --alias edgeinstant)
fi

export GGML_VK_VISIBLE_DEVICES="$VK_IDX"
export LD_LIBRARY_PATH="$LLAMA_LIB"
exec "$LLAMA_BIN" \
  -m "$MODEL_PATH" \
  "${EXTRA_ARGS[@]}" \
  -ngl 99 -c 4096 --host 127.0.0.1 --port 18081
