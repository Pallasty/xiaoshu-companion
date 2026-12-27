"""Offline XDM-R3A: inspect local GGUFs or opt into a fixed CPU-only prefill replay."""

from __future__ import annotations

import argparse
import json
import math
import resource
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SOURCE = Path(__file__).resolve().parents[1] / "benchmarks/xdm_r3/prefill.cpp"
DEFAULT_RUNTIME = Path("/4TNVMe3/xiaoshu-companion-runtime")
REPLAY_TOLERANCE = 1e-5


@dataclass(frozen=True)
class Profile:
    arch: str
    directory: str
    files: tuple[str, ...]


PROFILES = {
    "qwen4": Profile("qwen4exp", "qwen4-gsq-rco", (
        "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf",
    )),
    "muse": Profile("muse-glimmer", "muse-glimmer-1.5-iq3xxs", ("Muse-Glimmer-1.5-30B-IQ3_XXS.gguf",)),
}


def build(source: Path, libs: Path, binary: Path, *, probe: Path = SOURCE,
          libraries: tuple[str, ...] = ()) -> None:
    """Compile against the headers matching the local runtime, without rebuilding it."""
    subprocess.run([
        "c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", f"-I{source}/include",
        f"-I{source}/ggml/include", f"-I{source}/vendor", str(probe), f"-L{libs}", f"-Wl,-rpath-link,{libs}",
        "-lllama", "-lggml-base", *libraries, "-o", str(binary),
    ], check=True, timeout=120)


def sandbox(binary: Path, libs: Path, models: Path, profile: Profile, prefill: bool,
            *, extract: bool = False, scan: bool = False, observe: bool = False) -> list[str]:
    """Expose only the selected shards under their split filenames; no network, home or GPU."""
    cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--ro-bind", "/usr", "/usr",
           "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64", "--proc", "/proc",
           "--dev", "/dev", "--ro-bind", str(binary), "/probe", "--ro-bind", str(libs), "/runtime",
           "--clearenv", "--setenv", "LD_LIBRARY_PATH", "/runtime", "--setenv", "VK_DRIVER_FILES", "/none"]
    directory = (models / profile.directory).resolve(strict=True)
    for name in profile.files:
        shard = (directory / name).resolve(strict=True)
        if not shard.is_relative_to(directory) or not shard.is_file():
            raise ValueError("expected a regular GGUF inside the model directory")
        cmd.extend(["--ro-bind", str(shard), f"/models/{name}"])
    if scan and not extract:
        raise ValueError("scan requires extraction")
    if extract and not prefill:
        raise ValueError("extraction requires prefill")
    mode = "scan" if scan else "extract" if extract else ("prefill" if prefill else "inspect")
    if observe:
        if not prefill or extract or profile.arch != "qwen4exp":
            raise ValueError("observation requires Qwen4 prefill only")
        mode = "observe"
    cmd.extend(["--chdir", "/", "/probe", mode, profile.arch])
    return cmd + [f"/models/{name}" for name in profile.files]


def validate(report: dict[str, Any], profile: Profile, prefill: bool) -> None:
    """Require the intended architecture and actual IQ3 tensors, not a filename claim."""
    shards = report["shards"]
    if len(shards) != len(profile.files) or shards[0]["architecture"] != profile.arch:
        raise ValueError("wrong architecture or shard count")
    if not all(shard["tensors"] for shard in shards) or shards[0]["tensor_bytes"].get("iq3_xxs", 0) <= 0:
        raise ValueError("missing tensors or no IQ3_XXS weights")
    # Qwen GSQ-RCO deliberately mixes several IQ formats. Muse is predominantly IQ3_XXS.
    storage = shards[0]["tensor_bytes"]
    if profile.arch == "muse-glimmer" and 2 * storage["iq3_xxs"] <= sum(storage.values()):
        raise ValueError("Muse is not predominantly IQ3_XXS by tensor bytes")
    if not prefill:
        return
    p = report["prefill"]
    if (p["architecture"] != profile.arch or not 0 < p["tap_index"] < p["layers"]
            or not 0 < p["prefix_tokens"] < p["prompt_tokens"]
            or min(p[k] for k in ("last_width", "tap_width", "logits_width", "snapshot_bytes")) <= 0):
        raise ValueError("incomplete prefill evidence")
    for key in ("last_max_abs", "tap_max_abs", "logits_max_abs"):
        if not math.isfinite(p[key]) or not 0 <= p[key] <= REPLAY_TOLERANCE:
            raise ValueError(f"replay mismatch: {key}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=DEFAULT_RUNTIME, help="Trusted local runtime root")
    parser.add_argument("--model", choices=[*PROFILES, "all"], default="all")
    parser.add_argument("--prefill", action="store_true", help="Load weights and verify prefix restore on CPU")
    args = parser.parse_args()
    source = args.runtime.resolve() / "src/llama.cpp"
    libs = source / "build-vulkan/bin"
    names = list(PROFILES) if args.model == "all" else [args.model]
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    reports = {}
    with tempfile.TemporaryDirectory(prefix="xdm-r3-") as tmp:
        binary = Path(tmp) / "probe"
        build(source, libs, binary)
        for name in names:
            profile = PROFILES[name]
            cmd = sandbox(binary, libs, args.runtime / "models", profile, args.prefill)
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            if result.returncode:
                print(result.stderr[-800:], file=sys.stderr)
                raise ValueError(f"{name}: isolated probe failed ({result.returncode})")
            report = json.loads(result.stdout)
            validate(report, profile, args.prefill)
            reports[name] = report
    print(json.dumps({"audit": "xdm-r3a", "mode": "prefill" if args.prefill else "inspect",
                      "models": reports}, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        sys.exit(f"audit failed: {exc}")
