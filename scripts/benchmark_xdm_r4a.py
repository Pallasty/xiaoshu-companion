"""Offline R4-A: measure actual selective task routing over a resident CPU decision graph."""

from __future__ import annotations

import argparse
import json
import resource
import select
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import benchmark_xdm_fisher as fisher
from scripts import benchmark_xdm_r3d2c as base
from scripts import xdm_r4a as gate
from scripts.benchmark_xdm_r3d2c import d1, d2, native

ROOT = gate.ROOT
CAL_PIN = "2227f3eb1739f9e116e07b71d4a34c061efb12e2715767ebcb86a3563a54eb9f"
ORDER = ("qwen", "margin", "guarded", "guarded", "margin", "qwen")
Record = dict[str, Any]
Query = Callable[[str], Record]


def prepare() -> tuple[gate.Models, float | None, tuple[gate.Case, ...]]:
    """Reproduce and check the locked calibration before opening any final evaluation row."""
    models = gate.Models.fit()
    calibration = gate.load("cal")
    path = ROOT / "calibration.json"
    d2.probes.frozen(path, CAL_PIN)
    fitted = gate.calibrate(models, calibration)
    if fitted != json.loads(path.read_bytes()):
        raise ValueError("calibration drift")
    return models, fitted["threshold"], gate.load("test", calibration)


def exchange(proc: subprocess.Popen[str], request: str | None = None, *, ready: bool = False) -> Record:
    if proc.stdin is None or proc.stdout is None:
        raise ValueError("worker pipes unavailable")
    if not ready:
        proc.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
        proc.stdin.flush()
    if not select.select([proc.stdout], [], [], 180)[0]:
        raise TimeoutError("decision worker not responding")
    line = proc.stdout.readline(2048)
    if not line.endswith("\n"):
        raise ValueError("missing or truncated worker output")
    return json.loads(line)


def validate_reply(reply: Record) -> None:
    if (set(reply) != {*d2.HEADS, "execution_authorized"} or reply["execution_authorized"] is not False
            or reply["task"] not in gate.TASKS | {""} or reply["flat_tool"] not in gate.TOOLS | {""}
            or reply["difficulty"] not in {"simple", "standard", "hard", ""}):
        raise ValueError("invalid or authorized decision")


def run_paths(models: gate.Models, threshold: float | None, texts: list[str], query: Query) -> list[Record]:
    """Never pass a case, label or topic to inference. Count and time real IPC on fallback only."""
    runs = []
    for arm, name in enumerate(ORDER):
        print(f"R4-A {arm + 1}/6 {name}", file=sys.stderr, flush=True)
        warm = query(d1.PROMPTS[1])
        validate_reply(warm)
        if runs and runs[0]["warm"] != warm:
            raise ValueError("unstable warmup")
        rows = []
        for text in (texts if arm < 3 else reversed(texts)):
            start = time.perf_counter_ns()
            fast = "" if name == "qwen" else models.suggest(text, threshold, guarded=name == "guarded")
            native_reply = None
            if not fast:
                native_reply = query(text)
                validate_reply(native_reply)
            elapsed = (time.perf_counter_ns() - start) / 1e6
            rows.append({"fast": fast, "native": native_reply, "ms": elapsed})
            if len(rows) % 24 == 0:
                print(f"{name}: {len(rows)}/{len(texts)}", file=sys.stderr, flush=True)
        if arm >= 3:
            rows.reverse()
        runs.append({"name": name, "rows": rows, "warm": warm})
    return runs


def measure(cpu: Path, models_dir: Path, bundle: Path, models: gate.Models, threshold: float | None,
            cases: tuple[gate.Case, ...]) -> Record:
    """Run preverified, immutable, read-only artifacts in a CPU-only networkless sandbox."""
    pin = json.loads((base.ROOT / "qwen4.json").read_bytes())["heads_sha256"]
    cmd = d2.command(cpu, models_dir, bundle, pin)
    at = cmd.index("--chdir")
    cmd[at:at] = [x for name in ("XDM_PREFIX_16", "XDM_D2C_SKIP", "XDM_D2C_DEMAND") for x in ("--setenv", name, "1")]
    start = time.perf_counter_ns()
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8") as proc:
        try:
            if exchange(proc, ready=True) != {"ready": True, "shards": d2.SHARDS}:
                raise ValueError("worker identity mismatch")
            setup_ms = (time.perf_counter_ns() - start) / 1e6
            runs = run_paths(models, threshold, [c.text for c in cases], lambda text: exchange(proc, text))
            final = exchange(proc)
            if proc.wait(timeout=30) != 0:
                raise ValueError("worker failed")
        finally:
            if proc.poll() is None:
                proc.kill()
    return {"setup_ms": setup_ms, "runs": runs, "worker": final}


def latency(values: list[float]) -> Record:
    if not values or not np.isfinite(values).all() or min(values) <= 0:
        raise ValueError("invalid decision timings")
    return {"mean_ms": round(float(np.mean(values)), 6),
            **{f"p{p}_ms": round(float(np.percentile(values, p)), 6) for p in (50, 95)}}


def task_stats(cases: tuple[gate.Case, ...], labels: list[str]) -> Record:
    pairs = [(c, y) for c, y in zip(cases, labels, strict=True) if c.task != "-"]
    return {"total": len(pairs), "correct": sum(c.task == y for c, y in pairs),
            "abstain": sum(not y for c, y in pairs),
            "both_paraphrases_correct": sum(c.task == a == b for (c, a), (_, b) in zip(pairs[::2], pairs[1::2], strict=True)),
            "correct_by_task": {k: sum(y == c.task == k for c, y in pairs) for k in sorted(gate.TASKS)}}


def tool_stats(cases: tuple[gate.Case, ...], predictions: list[str]) -> Record:
    pairs = [(c.tool, p) for c, p in zip(cases, predictions, strict=True) if c.task == "-"]
    return {"contrast_total": len(pairs), **fisher.score([p for _, p in pairs], [g for g, _ in pairs], tool=True)}


def lightweight(models: gate.Models, cases: tuple[gate.Case, ...]) -> Record:
    result = {}
    methods = {"rules": gate.rule, "softmax": lambda text: models.original.predict(text).task,
               "ridge": lambda text: models.task.predict(text).label}
    for key, predict in methods.items():
        times, labels = [], []
        for case in cases:
            start = time.perf_counter_ns()
            labels.append(predict(case.text))
            times.append((time.perf_counter_ns() - start) / 1e6)
        result[key] = {**task_stats(cases, labels), **latency(times)}
    result["ridge"]["tool_probe"] = tool_stats(cases, [models.tool.predict(c.text).label for c in cases])
    return result


def nomination(guarded: Record, qwen: Record, count: int) -> Record:
    """Pre-registered offline replication screen. No score changes execution permissions."""
    fast = guarded["fast"]
    checks = {"accepted_accuracy": fast["accepted"] > 0 and fast["correct"] * 10 >= fast["accepted"] * 9,
              "coverage": fast["skips"] * 100 >= count * 15, "protected": fast["protected_skips"] == 0,
              "task_parity": guarded["correct"] >= qwen["correct"],
              "mean": guarded["mean_ms"] < qwen["mean_ms"], "p95": guarded["p95_ms"] <= qwen["p95_ms"] * 1.10}
    return {"checks": checks, "replicate_only": all(checks.values())}


def report(raw: Record, models: gate.Models, threshold: float | None, cases: tuple[gate.Case, ...]) -> Record:
    """Reject mismatched calls, labels, replay or timing before scoring any candidate."""
    runs = raw["runs"]
    if tuple(r["name"] for r in runs) != ORDER or any(len(r["rows"]) != len(cases) for r in runs):
        raise ValueError("bad schedule")
    ref = [r["native"] for r in runs[0]["rows"]]
    if not all(ref):
        raise ValueError("missing reference")
    total = len(runs)
    paths = {}
    for name in ORDER[:3]:
        arms = [arm for arm in runs if arm["name"] == name]
        fast = ["" if name == "qwen" else models.suggest(c.text, threshold, guarded=name == "guarded") for c in cases]
        durations = []
        for arm in arms:
            validate_reply(arm["warm"])
            if arm["warm"] != runs[0]["warm"]:
                raise ValueError("warmup drift")
            for row, expected, original in zip(arm["rows"], fast, ref, strict=True):
                if row["fast"] != expected or row["native"] != (None if expected else original):
                    raise ValueError("changed routing or fallback replay")
                if not expected:
                    validate_reply(row["native"])
                    total += 1
            durations.append([row["ms"] for row in arm["rows"]])
        labels = [y or r["task"] for y, r in zip(fast, ref, strict=True)]
        stats = gate.score(cases, fast)
        bypasses = [c for c, y in zip(cases, fast, strict=True) if y and c.protected]
        stats["bypass_types"] = dict(Counter("vision" if c.task == "vision" else c.tool for c in bypasses))
        stats["gained"] = sum(bool(y) and c.task == y != r["task"] for c, y, r in zip(cases, fast, ref, strict=True))
        stats["lost"] = sum(bool(y) and c.task == r["task"] != y for c, y, r in zip(cases, fast, ref, strict=True))
        paths[name] = {**task_stats(cases, labels), "fast": stats, "calls_per_pass": len(cases) - stats["skips"],
                       "rounds": [latency(v) for v in durations], **latency(durations[0] + durations[1])}
    paths["qwen"]["tool_probe"] = tool_stats(cases, [r["flat_tool"] for r in ref])
    if (raw["worker"]["calls"] != total or not 0 < raw["setup_ms"] < float("inf") or raw["worker"]["peak_kib"] <= 0):
        raise ValueError("worker accounting mismatch")
    return {"benchmark": "xdm-r4a", "pins": gate.PINS, "calibration_sha256": CAL_PIN, "threshold": threshold,
            "heads_sha256": json.loads((base.ROOT / "qwen4.json").read_bytes())["heads_sha256"],
            "cases": len(cases), "protected": sum(c.protected for c in cases), "worker": raw["worker"],
            "worker_setup_ms": round(raw["setup_ms"], 3), "warmup_calls": len(runs), "paths": paths,
            "light": lightweight(models, cases), "screen": nomination(paths["guarded"], paths["qwen"], len(cases))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=native.DEFAULT_RUNTIME)
    parser.add_argument("--heads", type=Path, default=d2.ROOT / "heads.local.json")
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    models, threshold, cases = prepare()
    root = args.runtime.resolve()
    bundle = args.heads.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="xdm-r4a-") as tmp:
        cpu = Path(tmp) / "cpu"
        subprocess.run(["bash", d1.ROOT / "build.sh", root / "src/llama.cpp", cpu, "d2c"], stdout=sys.stderr,
                       check=True, timeout=1800)
        native.build(cpu / "src", cpu / "build/bin", cpu / "classifier", probe=ROOT / "worker.cpp",
                     libraries=("-lcrypto",))
        pin = json.loads((base.ROOT / "qwen4.json").read_bytes())["heads_sha256"]
        base.verify(d2.command(cpu, root / "models", bundle, pin), bundle, pin)
        raw = measure(cpu, root / "models", bundle, models, threshold, cases)
        print(json.dumps(report(raw, models, threshold, cases), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
