#!/usr/bin/env bash
# Only the B14 inputs, TLS candidate, test harness and interpreter are visible.
set -euo pipefail
cd "$(dirname "$0")/.."
inputs=(scripts/{iphone_dot.py,iphone_lan.py,iphone_identity.py,build_iphone_trial.py,iphone_trial} web/{index.html,home-operations.js,home-operations.css} tests/iphone_window.py tests/test_iphone_{lan,dot,window}.py)
mounts=()
for input in "${inputs[@]}"; do
    mounts+=(--ro-bind "$PWD/$input" "/app/$input")
done
exec bwrap --unshare-all --die-with-parent --new-session --clearenv \
    --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
    --dev /dev --proc /proc --tmpfs /tmp --setenv HOME /tmp --setenv PATH /usr/bin:/bin \
    "${mounts[@]}" --chdir /app /usr/bin/python3 -B -m unittest discover -s tests -p 'test_iphone_*.py' -v
