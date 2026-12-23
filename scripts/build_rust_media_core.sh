#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CRATE_DIR="$REPO_ROOT/rust/xiaoshu-media-core"
TARGET_DIR="${CARGO_TARGET_DIR:-/4TNVMe3/xiaoshu-companion-runtime/cargo-target}"
INSTALL_DIR="${XIAOSHU_NATIVE_LIB_DIR:-/4TNVMe3/xiaoshu-companion-runtime/lib}"

mkdir -p "$TARGET_DIR" "$INSTALL_DIR"

echo "[xiaoshu-media-core] Running Rust unit tests (target=$TARGET_DIR)..."
CARGO_TARGET_DIR="$TARGET_DIR" cargo test --manifest-path "$CRATE_DIR/Cargo.toml"

echo "[xiaoshu-media-core] Building release cdylib..."
CARGO_TARGET_DIR="$TARGET_DIR" cargo build --release --manifest-path "$CRATE_DIR/Cargo.toml"

SO_SRC="$TARGET_DIR/release/libxiaoshu_media_core.so"
SO_DST="$INSTALL_DIR/libxiaoshu_media_core.so"
cp -f "$SO_SRC" "$SO_DST"
ls -lh "$SO_DST"
echo "[xiaoshu-media-core] Installed -> $SO_DST"
