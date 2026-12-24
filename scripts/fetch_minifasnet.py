#!/usr/bin/env python3
"""Download the pinned MiniFASNet-V2 ONNX into the runtime model directory.

Weights stay outside git. The SHA-256 is the Hugging Face garciafido export of
minivision-ai/Silent-Face-Anti-Spoofing MiniFASNet-V2 (Apache-2.0).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

MODEL_SHA256 = "d7b3cd9ba8a7ceb13baa8c4720902e27ca3112eff52f926c08804af6b6eecc7b"
MODEL_BYTES = 1_744_116
DEFAULT_URL = (
    "https://huggingface.co/garciafido/minifasnet-v2-anti-spoofing-onnx/"
    "resolve/main/minifasnet_v2.onnx"
)
DEFAULT_DEST = Path("/4TNVMe3/xiaoshu-companion-runtime/models/liveness-v1/minifasnet_v2.onnx")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(url: str, dest: Path, expected_sha256: str) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and sha256_file(dest) == expected_sha256:
        return dest
    fd, tmp_name = tempfile.mkstemp(prefix="minifasnet_", suffix=".onnx", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            with urllib.request.urlopen(url, timeout=60) as response:
                while True:
                    chunk = response.read(1 << 16)
                    if not chunk:
                        break
                    handle.write(chunk)
            handle.flush()
            os.fsync(handle.fileno())
        actual = sha256_file(tmp_path)
        size = tmp_path.stat().st_size
        if actual != expected_sha256:
            raise SystemExit(f"sha256 mismatch: got {actual}, expected {expected_sha256}")
        if size != MODEL_BYTES:
            raise SystemExit(f"size mismatch: got {size}, expected {MODEL_BYTES}")
        os.replace(tmp_path, dest)
        dest.chmod(0o644)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    parser.add_argument("--sha256", default=MODEL_SHA256)
    args = parser.parse_args(argv)
    path = fetch(args.url, args.dest, args.sha256)
    print(f"{path} sha256={sha256_file(path)} bytes={path.stat().st_size}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
