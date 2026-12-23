#!/usr/bin/env bash
set -euo pipefail

# Dedicated Qwen3-ASR-0.6B Q4_K server on desktop WX3200 (Vulkan0 / Polaris12).
# Pinning GGML_VK_VISIBLE_DEVICES=0 isolates this service completely from MI50 (Vulkan1).
export GGML_VK_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="/4TNVMe3/xiaoshu-companion-runtime/crispasr/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

exec /4TNVMe3/xiaoshu-companion-runtime/crispasr/bin/crispasr \
  --backend qwen3 \
  -m /4TNVMe3/xiaoshu-companion-runtime/models/qwen3-asr/qwen3-asr-0.6b-q4_k.gguf \
  --gpu-backend vulkan \
  -dev 0 \
  -t 8 \
  --no-punctuation \
  --server \
  --host 127.0.0.1 \
  --port 18084
