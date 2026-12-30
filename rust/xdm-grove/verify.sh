#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
export CARGO_TARGET_DIR="$scratch/target"
cargo fmt --check
cargo clippy --locked --offline --all-targets -- -D warnings
cargo test --locked --offline --release
for spec in '12 xdm-grove PROTOCOL results' '12 bud BUD bud' \
            '13 memory PROTOCOL results' '13 graft GRAFT graft' \
            '14 horizon PROTOCOL horizon' '14 archive PROTOCOL archive' \
            '15 branches PROTOCOL branches' '15 taps PROTOCOL taps'; do
  read -r phase bin protocol output <<< "$spec"
  reports=../../benchmarks/xdm_r4d3d3c$phase
  cargo run --release --locked --offline --bin "$bin" > "$scratch/$output.tsv"
  printf '%s  %s\n' "$(head -1 "$scratch/$output.tsv" | cut -f2)" "$reports/$protocol.md" | sha256sum --check
  cmp "$scratch/$output.tsv" "$reports/$output.tsv"
  echo "C$phase $output: byte-identical"
done
