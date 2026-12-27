"""D1: validate an isolated Qwen4 prefix-only graph against the full CPU graph."""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import audit_xdm_r3 as native
from scripts import benchmark_xdm_r3c2_plus as tools
from scripts.benchmark_xdm_r3c2_plus import Matrix, probes

ROOT = native.SOURCE.parents[1] / "xdm_r3d1"
PROFILE = native.PROFILES["qwen4"]
PROMPTS = ["你好！", "小舒，三排椅子，每排四把，一共几把？",
           "小舒，请先把下面的文字整理成三条简短的提醒，再按时间排序：周五傍晚还书，周一上午到图书馆借书，周三晚上整理读书笔记。"]
LAYERS = [f"l_last-{i}" for i in range(40)]
FULL = LAYERS[:16] + ["layer_inp-16"] + LAYERS[16:] + ["h_nextn", "result_embd_pooled", "result_output"]
PREFIX = LAYERS[:16] + ["result_embd_pooled"]
ERRORS = ("full_mean_error", "prefix_mean_error", "residual_max_abs", "mean_max_abs")


def check_error(value: float) -> float:
    if not 0 <= value <= native.REPLAY_TOLERANCE:
        raise ValueError(f"D1 numerical mismatch: {value}")
    return value


def trace_summary(data: dict[str, Any]) -> dict[str, Any]:
    """Require every sample, including replay, to exhibit both ordered paths."""
    rows = data["rows"]
    if [row["tokens"] for row in rows] != [2, 16, 36, 2]:
        raise ValueError("unexpected tokenization or replay")
    for row in rows:
        if row["full"] != FULL or row["prefix"] != PREFIX:
            raise ValueError("unexpected completed graph nodes")
        for key in ERRORS:
            check_error(row[key])
    return {"full": rows[0]["full"], "prefix": rows[0]["prefix"],
            "replay_max_abs": check_error(data["replay_max_abs"]),
            "samples": [{k: row[k] for k in ("tokens", *ERRORS)} for row in rows]}


def invoke(cmd: list[str], mode: str, texts: list[str]) -> dict[str, Any]:
    print(f"D1 {mode}: {len(texts)} rows", file=sys.stderr, flush=True)
    result = subprocess.run(cmd, input=json.dumps({"mode": mode, "texts": texts}), stdout=subprocess.PIPE,
                            text=True, check=True, timeout=1800)
    raw = json.loads(result.stdout)
    native.validate(raw, PROFILE, False)
    ref = json.loads(native.SOURCE.with_name("cpu_audit.json").read_text())["models"]["qwen4"]
    if raw["shards"] != ref["shards"] or raw["llama_version"] != ref["llama_version"]:
        raise ValueError("unexpected runtime version or GGUF metadata")
    return raw["experiment"]


def timing(values: list[float]) -> dict[str, float]:
    if not values or not np.isfinite(values).all() or min(values) <= 0:
        raise ValueError("invalid timing data")
    return {f"p{p}_ms": round(float(np.percentile(values, p)), 3) for p in (50, 95)}


def unpack(data: dict[str, Any], mode: str, count: int) -> tuple[Matrix, list[int], list[float], dict[str, Any]]:
    rows = data["rows"]
    tokens = [r["tokens"] for r in rows]
    if (data["mode"] != mode or data["peak_rss_kib"] <= 0 or count < 1 or len(rows) != count + 2
            or not all(1 <= n <= 64 for n in tokens) or not tokens[0] == tokens[1] == tokens[-1]):
        raise ValueError("invalid run metadata")
    mat = np.asarray([r["feature"] for r in rows], dtype=np.float64)
    if mat.shape != (count + 2, 2048) or not np.isfinite(mat).all() or (np.ptp(mat, axis=1) == 0).any():
        raise ValueError("invalid features")
    error = check_error(float(np.max(np.abs(mat[[0, -1]] - mat[1]))))
    times = [r["ms"] for r in rows[1:-1]]
    return mat[1:-1], tokens[1:-1], times, {"peak_rss_kib": data["peak_rss_kib"], "replay_max_abs": error,
                                         **timing(times)}


def decisions(full: Matrix, prefix: Matrix, train: list[str], truth: list[str]) -> dict[str, int]:
    """Fit once using full-graph training rows only; compare paired held predictions."""
    n = len(train)
    if not truth or full.shape != prefix.shape or len(full) != n + len(truth):
        raise ValueError("misaligned decisions")
    fit = probes.r2.unit(full[:n])
    center = fit.mean(axis=0)
    held = probes.r2.unit(np.concatenate((full[n:], prefix[n:])))
    labels = probes.r2.linear_head(probes.r2.unit(fit - center), train, probes.r2.unit(held - center))
    a, b = labels[:len(truth)], labels[len(truth):]
    if a != b:
        raise ValueError("paired decisions diverged")
    return {"held": len(truth), "matched": len(a), "correct": sum(x == y for x, y in zip(a, truth, strict=True))}


def benchmark(cpu: Path, models: Path) -> dict[str, Any]:
    binary, libs = cpu / "probe", cpu / "build/bin"
    native.build(cpu / "src", libs, binary, probe=ROOT / "decision.cpp")
    cmd = native.sandbox(binary, libs, models, PROFILE, True)
    cases = probes.load()
    train, held = tools.load()
    corpora = {"c1+": [c.inputs.text for c in cases.train] + cases.held,
               "c2+": [c.text for c in train + held]}
    trace = trace_summary(invoke(cmd, "trace", PROMPTS + PROMPTS[:1]))
    times: dict[str, list[float]] = {"full": [], "prefix": []}
    runs: dict[str, Any] = {}
    heads = {}
    for name, texts in corpora.items():
        order = ["full", "prefix"] if name == "c1+" else ["prefix", "full"]
        mats, tokens, stats = {}, {}, {}
        for mode in order:
            raw = invoke(cmd, mode, texts[:1] + texts + texts[:1])
            mats[mode], tokens[mode], values, stats[mode] = unpack(raw, mode, len(texts))
            times[mode].extend(values)
        if tokens["prefix"] != tokens["full"]:
            raise ValueError("token counts diverged")
        full, prefix = mats["full"], mats["prefix"]
        error = check_error(float(np.max(np.abs(full - prefix))))
        runs[name] = {"rows": len(texts), "tokens": sum(tokens["full"]), "feature_max_abs": error, **stats}
        if name == "c1+":
            for field in ("task", "difficulty"):
                heads[field] = decisions(full, prefix, [getattr(c, field) for c in cases.train],
                                         [getattr(c, field) for c in cases.test] * 2)
        else:
            heads["flat_tool"] = decisions(full, prefix, [c.label for c in train], [c.label for c in held])
    return {"benchmark": "xdm-r3d1", "model": "qwen4", "threads": 16,
            "patch_sha256": hashlib.sha256((ROOT / "prefix.patch").read_bytes()).hexdigest(),
            "corpus_sha256": [probes.scan.FROZEN[probes.v2.CORPUS], probes.DIGEST, tools.DIGEST],
            "trace": trace, "runs": runs, "decisions": heads,
            "combined": {mode: {**timing(values), "peak_rss_kib": max(r[mode]["peak_rss_kib"] for r in runs.values())}
                         for mode, values in times.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=native.DEFAULT_RUNTIME)
    root = parser.parse_args().runtime.resolve()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory(prefix="xdm-d1-") as tmp:
        cpu = Path(tmp) / "cpu"
        subprocess.run(["bash", ROOT / "build.sh", root / "src/llama.cpp", cpu], stdout=sys.stderr,
                       check=True, timeout=1800)
        report = benchmark(cpu, root / "models")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        sys.exit(f"D1 failed: {exc}")
