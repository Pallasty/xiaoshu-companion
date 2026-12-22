#!/usr/bin/env bash
set -euo pipefail

exec /4TNVMe3/xiaoshu-companion-runtime/bench/omnivoice.cpp/build/tts-server \
  --model /4TNVMe3/xiaoshu-companion-runtime/bench/models/omnivoice-base-Q8_0.gguf \
  --codec /4TNVMe3/xiaoshu-companion-runtime/bench/models/omnivoice-tokenizer-Q8_0.gguf \
  --device Vulkan1 \
  --host 127.0.0.1 \
  --port 18083 \
  --lang Chinese \
  --no-fa
