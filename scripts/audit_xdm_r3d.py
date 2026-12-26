"""D0: observe one full, CPU-only Qwen4 prefill. No graph cancellation or resumption."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import resource
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import audit_xdm_r3 as native

OBSERVED = ["l_last-15", "layer_inp-16", "l_last-16", "l_last-39", "result_embd_pooled", "result_output"]
SOURCES = ("src/models/qwen4exp.cpp", "src/llama-context.cpp", "include/llama.h", "ggml/src/ggml-backend.cpp")


def validate(trace: dict[str, Any]) -> None:
    """Require the actual post-compute observations, not graph construction callbacks."""
    if (trace["completed"] != OBSERVED or trace["tap_index"] != 16 or trace["layers"] != 40
            or trace["width"] != 2048 or trace["last_width"] != 2048
            or trace["streams"] != 4 or not 4 <= trace["tokens"] <= 64):
        raise ValueError("unexpected trace order or shape")
    if (not math.isfinite(trace["max_stream_delta"]) or trace["max_stream_delta"] <= 0
            or not 0 <= trace["mean_max_abs"] <= native.REPLAY_TOLERANCE):
        raise ValueError("invalid stream mean evidence")


def audit(runtime: Path) -> dict[str, Any]:
    source = runtime.resolve() / "src/llama.cpp"
    libs = source / "build-vulkan/bin"
    hashes = {rel: hashlib.sha256((source / rel).read_bytes()).hexdigest() for rel in SOURCES}
    profile = native.PROFILES["qwen4"]
    with tempfile.TemporaryDirectory(prefix="xdm-d0-") as tmp:
        binary = Path(tmp) / "probe"
        native.build(source, libs, binary)
        cmd = native.sandbox(binary, libs, runtime / "models", profile, True, observe=True)
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True,
                              check=True, timeout=600)
    raw = json.loads(proc.stdout)
    native.validate(raw, profile, False)
    ref = json.loads(native.SOURCE.with_name("cpu_audit.json").read_text())["models"]["qwen4"]
    if raw["shards"] != ref["shards"] or raw["llama_version"] != ref["llama_version"]:
        raise ValueError("runtime or GGUF metadata changed since R3A")
    validate(raw["observe"])
    return {"audit": "xdm-r3d0", "model": "qwen4", "llama_version": raw["llama_version"],
            "source_sha256": hashes, "trace": raw["observe"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=native.DEFAULT_RUNTIME)
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        print(json.dumps(audit(args.runtime), indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        sys.exit(f"D0 failed: {exc}")
