#!/usr/bin/env bash
set -euo pipefail

exec /4TNVMe3/xiaoshu-companion-runtime/src/llama.cpp/build-vulkan/bin/llama-server \
  -m /4TNVMe3/xiaoshu-companion-runtime/models/qwen4-gsq-rco/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --mmproj /4TNVMe3/xiaoshu-companion-runtime/models/qwen4-gsq-rco/mmproj-Qwen4-35B-A3B-BF16.gguf \
  --device Vulkan1 \
  -ngl 99 \
  --n-cpu-moe 3 \
  -ot per_layer_token_embd=CPU \
  --load-mode none \
  -t 16 \
  --poll 0 \
  -c 8192 \
  -np 1 \
  -ctk q8_0 \
  -ctv q8_0 \
  --image-max-tokens 1024 \
  -fa on \
  --jinja \
  --reasoning-format none \
  --host 127.0.0.1 \
  --port 18082 \
  --alias qwen4
