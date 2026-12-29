#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
reports=../../benchmarks/xdm_r4d3d3c12
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
export CARGO_TARGET_DIR="$scratch/target"
cargo fmt --check
cargo clippy --locked --offline --all-targets -- -D warnings
cargo test --locked --offline --release
for spec in 'xdm-grove PROTOCOL results' 'bud BUD bud'; do
  read -r bin protocol output <<< "$spec"
  cargo run --release --locked --offline --bin "$bin" > "$scratch/$output.tsv"
  printf '%s  %s\n' "$(head -1 "$scratch/$output.tsv" | cut -f2)" "$reports/$protocol.md" | sha256sum --check
  cmp "$scratch/$output.tsv" "$reports/$output.tsv"
  echo "$output: byte-identical"
done
