"""D2C: separate weight binding from mmap prefetch on a frozen CPU decision graph."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import resource
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import benchmark_xdm_r3d2 as d2
from scripts.benchmark_xdm_r3d2 import d1, inventory, native

ROOT = d2.ROOT.with_name("xdm_r3d2c")
MODES = {"default": (), "select_demand": ("SKIP", "DEMAND"), "demand": ("DEMAND",), "select": ("SKIP",)}
WIDTHS = {"model.input_embed": 2048, "ple_embd": 2048, "l_last-15": 8192, "result_embd_pooled": 2048}
DIGEST = re.compile("[0-9a-f]{64}")
Record = dict[str, Any]


def validate_boundary(audit: Record) -> None:
    """Require the four complete intermediate tensors, including the independent replay."""
    if set(audit) != set(WIDTHS):
        raise ValueError("incomplete audit")
    for name, width in WIDTHS.items():
        entries = audit[name]
        if ([t["elements"] for t in entries] != [width * n for n in (2, 16, 36, 2)]
                or entries[0] != entries[-1] or any(not DIGEST.fullmatch(t["digest"]) for t in entries)):
            raise ValueError(f"boundary shape or replay mismatch: {name}")


def evidence(data: Record, truth: dict[str, list[str]]) -> Record:
    """Check D2A accuracy on labeled subsets; retain all observations only in memory."""
    validate_boundary(data["audit"])
    rows, decisions = data["rows"], data["decisions"]
    if len(rows) != 122 or len(decisions) != 122 or rows[0]["tokens"] != 16:
        raise ValueError("expected warmup, 120 held samples and replay")
    features = [(row["tokens"], row["feature"]) for row in rows]
    if (features[1] != features[-1] or decisions[1] != decisions[-1]
            or any(not 1 <= n <= 64 or not DIGEST.fullmatch(fp) for n, fp in features)):
        raise ValueError("bad features or replay")
    for row in decisions:
        if (set(row) != {*d2.HEADS, "scores", "execution_authorized"} or row["execution_authorized"] is not False
                or set(row["scores"]) != set(d2.HEADS)):
            raise ValueError("invalid or authorized decision")
        for key, width in zip(d2.HEADS, (6, 3, 7), strict=True):
            scores = row["scores"][key]
            if len(scores) != width or not all(math.isfinite(x) for x in scores):
                raise ValueError("invalid scores")
    prior = json.loads((d2.ROOT / "qwen4.json").read_bytes())["decisions"]
    for key in d2.HEADS:
        labeled = decisions[73:-1] if key == "flat_tool" else decisions[1:73]
        if sum(r[key] == target for r, target in zip(labeled, truth[key], strict=True)) != prior[key]["correct"]:
            raise ValueError("D2A accuracy mismatch")
    return {"features": features, "decisions": decisions, "audit": data["audit"]}


def metrics(mode: str, data: Record, directory: dict[str, int]) -> Record:
    """Reconcile actual bindings; report faults and residency separately from tensor bytes."""
    groups = inventory.KEEP if "SKIP" in MODES[mode] else inventory.KEEP | {"suffix", "output"}
    expected = {name: size for name, size in directory.items() if inventory.group(name) in groups}
    if data["weights"] != expected:
        raise ValueError(f"binding mismatch: {mode}")
    before, loaded, after = (data[k] for k in ("before", "loaded", "after"))
    for key in ("peak_kib", "minor", "major"):
        if not 0 <= before[key] <= loaded[key] <= after[key]:
            raise ValueError("invalid resource counter")
    for snapshot in (loaded, after):
        if not (0 <= snapshot["main_kib"] <= snapshot["peak_kib"] and 0 <= snapshot["ple_kib"] <= snapshot["peak_kib"]):
            raise ValueError("invalid smaps accounting")
    times = [r["ms"] for r in data["rows"]]
    if not all(0 < t < math.inf for t in [*times, data["load_ms"]]):
        raise ValueError("invalid timing")
    return {"bindings": len(expected), "bound_bytes": sum(expected.values()),
            "load_ms": round(data["load_ms"], 3), "first_prefill_ms": round(times[0], 3),
            **d1.timing(times[1:-1]), "peak_kib": after["peak_kib"],
            **{key + "_faults": [loaded[key] - before[key], after[key] - loaded[key]] for key in ("minor", "major")},
            **{key: [loaded[key], after[key]] for key in ("main_kib", "ple_kib")}}


def report(runs: dict[str, Record], raw: Record) -> Record:
    """Fail closed on an incomplete ablation, changed dependencies or unequal paired results."""
    prior = json.loads((d2.ROOT / "qwen4.json").read_bytes())
    if list(runs) != list(MODES) or inventory.summarize(raw) != prior["inventory"]:
        raise ValueError("incomplete experiment or inventory drift")
    directory = {t["name"]: t["bytes"] for t in raw["tensors"]}
    truth = d2.corpus()[3]
    baseline = evidence(runs["default"], truth)
    results = {}
    for mode, data in runs.items():
        if evidence(data, truth) != baseline:
            raise ValueError(f"unequal paired results: {mode}")
        results[mode] = metrics(mode, data, directory)
    return {"benchmark": "xdm-r3d2c", "shards_sha256": d2.SHARDS, "heads_sha256": prior["heads_sha256"],
            "corpus_sha256": prior["corpus_sha256"], "held": 120, "predictions_per_arm": 360,
            "scores_per_arm": 1920, "audit_tokens": [2, 16, 36, 2], "audit_widths": WIDTHS,
            "paired_sha256": hashlib.sha256(json.dumps(baseline, sort_keys=True, allow_nan=False).encode()).hexdigest(),
            "correct": {k: v["correct"] for k, v in prior["decisions"].items()}, "arms": results}


def verify(cmd: list[str], bundle: Path, pin: str) -> None:
    """Check both trusted read-only files once, outside timed workers. Never drop page caches."""
    if hashlib.sha256(bundle.read_bytes()).hexdigest() != pin:
        raise ValueError("unexpected D2A head bundle")
    hashes = subprocess.check_output(cmd[:-5] + ["/usr/bin/openssl", "dgst", "-sha256", *cmd[-2:]],
                                     text=True, timeout=1200)
    if [line.split()[-1] for line in hashes.splitlines()] != d2.SHARDS:
        raise ValueError("model digest mismatch")


def run_arm(cmd: list[str], mode: str) -> Record:
    """Launch a fresh, isolated decision context for one ablation."""
    options = ["--setenv", "XDM_PREFIX_16", "1"]
    for flag in MODES[mode]:
        options.extend(["--setenv", "XDM_D2C_" + flag, "1"])
    command = cmd.copy()
    index = command.index("--chdir")
    command[index:index] = options
    texts = d2.corpus()[1]
    request = {"texts": [d1.PROMPTS[1]] + texts + texts[:1], "audit": d1.PROMPTS + d1.PROMPTS[:1],
               "shards": d2.SHARDS}
    print(f"D2C: {mode}", file=sys.stderr, flush=True)
    return json.loads(subprocess.check_output(command, input=json.dumps(request), text=True, timeout=1200))


def cross_check(cpu: Path, models: Path, bundle: Path, runs: dict[str, Record]) -> Record:
    """Re-probe the D2B graph, test the shared D2A loader and check all paired evidence."""
    libs = cpu / "build/bin"
    native.build(cpu / "src", libs, cpu / "inventory", probe=d2.ROOT / "inventory.cpp")
    cmd = native.sandbox(cpu / "inventory", libs, models, d1.PROFILE, True)
    raw = json.loads(subprocess.check_output(cmd, timeout=600))
    results = report(runs, raw)
    native.build(cpu / "src", libs, cpu / "classifier", probe=d2.ROOT / "native.cpp", libraries=("-lcrypto",))
    results["rejected_d2a"] = d2.reject_faults(cpu, models, bundle)
    return results


def benchmark(cpu: Path, models: Path, bundle: Path) -> Record:
    """Run all four configurations using the same pinned binary, heads and local files."""
    pin = json.loads((d2.ROOT / "qwen4.json").read_bytes())["heads_sha256"]
    native.build(cpu / "src", cpu / "build/bin", cpu / "classifier", probe=ROOT / "measure.cpp",
                 libraries=("-lcrypto",))
    cmd = d2.command(cpu, models, bundle, pin)
    verify(cmd, bundle, pin)
    runs = {mode: run_arm(cmd, mode) for mode in MODES}
    return cross_check(cpu, models, bundle, runs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=native.DEFAULT_RUNTIME)
    parser.add_argument("--heads", type=Path, default=d2.ROOT / "heads.local.json")
    args = parser.parse_args()
    root = args.runtime.resolve()
    bundle = args.heads.resolve(strict=True)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory(prefix="xdm-d2c-") as tmp:
        cpu = Path(tmp) / "cpu"
        subprocess.run(["bash", d1.ROOT / "build.sh", root / "src/llama.cpp", cpu, "d2c"], stdout=sys.stderr,
                       check=True, timeout=1800)
        result = benchmark(cpu, root / "models", bundle)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
