#!/usr/bin/env bash
# Isolate the live services, network, home and databases from the regression suite.
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${XIAOSHU_TEST_PYTHON:-/4TNVMe3/xiaoshu-companion-runtime/venv/bin/python}"
cli=$(readlink -f "$HOME/.local/bin/agent-cli")
uv=$(readlink -f "$HOME/.local/share/uv")
exec bwrap --die-with-parent --unshare-all --ro-bind / / --dev /dev --proc /proc \
  --tmpfs /tmp --tmpfs /run --tmpfs /home \
  --ro-bind "$cli" /home/pallasting/.local/bin/agent-cli \
  --ro-bind "$uv" /home/pallasting/.local/share/uv \
  --clearenv --setenv HOME /tmp --setenv PATH /usr/bin:/bin \
  --setenv OPENBLAS_NUM_THREADS 1 --setenv XIAOSHU_SKIP_WARMUP 1 \
  --setenv XIAOSHU_FAST_2B_ENABLED "${XIAOSHU_FAST_2B_ENABLED:-0}" \
  --chdir "$PWD" "$python_bin" -B -m pytest -p no:cacheprovider -q --disable-warnings --tb=short "${@:-tests}"
