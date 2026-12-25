#!/usr/bin/env python3
"""Download the pinned MIT-licensed LR-ASD three-part ONNX weights into runtime models.

Weights stay outside git. Only the three MIT-licensed LR-ASD ONNX files
(`audio_frontend.onnx`, `visual_frontend.onnx`, `av_backend.onnx`, total ~3.2 MB)
are fetched — non-commercial bundles such as InspireFace (`Pikachu`) are NEVER
downloaded.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

MODEL_BASE_URL = (
    "https://huggingface.co/huyyxy/DeepTalk-ASD/resolve/"
    "d503621d075b63d9fa8cc5d4a3ba59ce51bd7905/v0.3.0"
)
DEFAULT_DEST_DIR = Path("/4TNVMe3/xiaoshu-companion-runtime/models/lrasd-v1")
MODEL_DIR_ENV = "XIAOSHU_LRASD_MODEL_DIR"


@dataclass(frozen=True)
class LrAsdModelSpec:
    filename: str
    url: str
    sha256: str
    description: str


LRASD_MODELS: tuple[LrAsdModelSpec, ...] = (
    LrAsdModelSpec(
        filename="audio_frontend.onnx",
        url=f"{MODEL_BASE_URL}/audio_frontend.onnx",
        sha256="a1b55df7105fb730196b527f3e5c8d39f4ab38013a21d01c15404e870a8a5cb3",
        description="LR-ASD audio frontend (MIT)",
    ),
    LrAsdModelSpec(
        filename="visual_frontend.onnx",
        url=f"{MODEL_BASE_URL}/visual_frontend.onnx",
        sha256="af8e213b148d573008c14068ebb6255779b2cce1fef56416e276bd5f49ca6e29",
        description="LR-ASD visual frontend (MIT)",
    ),
    LrAsdModelSpec(
        filename="av_backend.onnx",
        url=f"{MODEL_BASE_URL}/av_backend.onnx",
        sha256="13ec6c03885e104b7bca0f30b0574f0e3ffc896ca6a7b9d71e75ca413c75eb55",
        description="LR-ASD audio-visual backend (MIT)",
    ),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_one(spec: LrAsdModelSpec, dest_dir: Path, *, timeout_s: float = 60.0) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / spec.filename
    if dest.is_file() and sha256_file(dest) == spec.sha256:
        return dest

    fd, tmp_name = tempfile.mkstemp(prefix="lrasd_", suffix=".onnx", dir=str(dest_dir))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            with urllib.request.urlopen(spec.url, timeout=timeout_s) as response:
                while True:
                    chunk = response.read(1 << 16)
                    if not chunk:
                        break
                    handle.write(chunk)
            handle.flush()
            os.fsync(handle.fileno())
        actual = sha256_file(tmp_path)
        if actual != spec.sha256:
            raise SystemExit(
                f"sha256 mismatch for {spec.filename}: got {actual}, expected {spec.sha256}"
            )
        os.replace(tmp_path, dest)
        dest.chmod(0o644)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return dest


def verify_dir(dest_dir: Path) -> tuple[bool, list[str]]:
    issues: list[str] = []
    for spec in LRASD_MODELS:
        path = dest_dir / spec.filename
        if not path.is_file():
            issues.append(f"missing:{spec.filename}")
            continue
        actual = sha256_file(path)
        if actual != spec.sha256:
            issues.append(f"sha256_mismatch:{spec.filename}")
    return (not issues), issues


def main(argv: list[str] | None = None) -> int:
    default_dir = Path(os.environ.get(MODEL_DIR_ENV, "").strip() or str(DEFAULT_DEST_DIR))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest-dir", type=Path, default=default_dir)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args(argv)

    if args.verify_only:
        ok, issues = verify_dir(args.dest_dir)
        if ok:
            print(f"OK: all {len(LRASD_MODELS)} MIT LR-ASD ONNX models verified in {args.dest_dir}")
            return 0
        print(f"MISSING/INVALID in {args.dest_dir}: {', '.join(issues)}")
        return 1

    for spec in LRASD_MODELS:
        path = fetch_one(spec, args.dest_dir, timeout_s=args.timeout)
        print(f"{path} sha256={sha256_file(path)} bytes={path.stat().st_size}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
