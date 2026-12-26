"""XDM-R3B: dual-tap CPU probes on synthetic XACR v2. No generation or vector files."""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import audit_xdm_r3 as native
from scripts import benchmark_xacr_v2 as v2
from scripts import benchmark_xdm_r2 as r2
from scripts.benchmark_xdm import task_metrics
from scripts.xdm_r1 import LinearTaskModel

TAPS = ("middle", "final")


def extract(runtime: Path, name: str, texts: list[str], *, layers: tuple[int, ...] = ()) -> dict[str, Any]:
    """Send only synthetic text, then repeat the first train row as a reset control."""
    source = runtime.resolve() / "src/llama.cpp"
    libs = source / "build-vulkan/bin"
    with tempfile.TemporaryDirectory(prefix="xdm-r3b-") as tmp:
        binary = Path(tmp) / "probe"
        native.build(source, libs, binary)
        cmd = native.sandbox(binary, libs, runtime / "models", native.PROFILES[name], True,
                             extract=True, scan=bool(layers))
        inputs = texts + texts[:1]
        payload = {"layers": layers, "texts": inputs} if layers else inputs
        start = perf_counter()
        result = subprocess.run(cmd, input=json.dumps(payload), text=True, stdout=subprocess.PIPE,
                                timeout=3600, check=True)
        report = json.loads(result.stdout)
        report["elapsed_s"] = round(perf_counter() - start, 3)
    return report


def unpack(name: str, report: dict[str, Any], count: int, *,
           layers: tuple[int, ...] = ()) -> tuple[dict[str, r2.Matrix], dict[str, Any]]:
    """Check the R3A contract and replay before fitting. Drop the control row."""
    native.validate(report, native.PROFILES[name], False)
    reference = json.loads(native.SOURCE.with_name("cpu_audit.json").read_text())["models"][name]
    if report["shards"] != reference["shards"] or report["llama_version"] != reference["llama_version"]:
        raise ValueError("runtime or GGUF metadata changed since R3A")
    shape = reference["prefill"]
    data = report["extract"]
    rows = data["rows"]
    if (len(rows) != count + 1 or data["tap_index"] != shape["tap_index"] or not count
            or rows[0]["tokens"] != rows[-1]["tokens"] or data["peak_rss_kib"] <= 0):
        raise ValueError("invalid extraction metadata")
    features, errors = {}, {}
    widths = {"middle": shape["tap_width"], "final": shape["last_width"]}
    if layers:
        widths.update({f"layer_{i}": shape["tap_width"] for i in layers if i != shape["tap_index"]})
        if any(row.keys() != set(widths) | {"ms", "tokens", "read_us"} for row in rows):
            raise ValueError("unexpected scan outputs")
    for key, width in widths.items():
        matrix = np.asarray([row[key] for row in rows], dtype=np.float64)
        if matrix.shape != (count + 1, width) or not np.isfinite(matrix).all() or (np.ptp(matrix, axis=1) == 0).any():
            raise ValueError("invalid hidden states")
        errors[key] = float(np.max(np.abs(matrix[0] - matrix[-1])))
        if errors[key] > native.REPLAY_TOLERANCE:
            raise ValueError("first train row changed after context reset")
        features[key] = matrix[:-1]
    times = [r["ms"] for r in rows[:-1]]
    stats = {"rows": count, "tokens": sum(r["tokens"] for r in rows[:-1]), "tap_index": data["tap_index"],
             "peak_rss_kib": data["peak_rss_kib"], "elapsed_s": report["elapsed_s"], "replay_max_abs": errors,
             "p50_ms": round(float(np.percentile(times, 50)), 3), "p95_ms": round(float(np.percentile(times, 95)), 3)}
    if layers:
        read = np.asarray([r["read_us"] for r in rows[:-1]])
        if not np.isfinite(read).all() or (read < 0).any():
            raise ValueError("invalid layer timing")
        stats.update(read_p50_us=round(float(np.median(read)), 3),
                     read_p95_us=round(float(np.percentile(read, 95)), 3))
    return features, stats


def score(train: list[v2.Example], held: list[v2.Example], matrices: dict[str, r2.Matrix]) -> dict[str, Any]:
    """Fit three independent heads per tap. No topic, policy, held labels or ordering as features."""
    if (not train or any(c.split != "train" for c in train) or not held or held[0].split not in ("dev", "test")
            or any(c.split != held[0].split for c in held)):
        raise ValueError("expected train and one held split")
    baseline = v2.fit_probes(train)["linear_v2"]
    task = LinearTaskModel.fit(((c.inputs.text, c.task) for c in train), max_n=2)
    truth = [c.task for c in held]
    reports = {"linear_v2": v2.evaluate(held, baseline)}
    reports["linear_v2"]["task"] = task_metrics(truth, [task.predict(c.inputs.text).task for c in held])
    for key in TAPS:
        matrix = matrices[key]
        if len(matrix) != len(train) + len(held):
            raise ValueError("misaligned features")
        fit = r2.unit(matrix[:len(train)])
        center = fit.mean(axis=0)
        fit = r2.unit(fit - center)
        test = r2.unit(r2.unit(matrix[len(train):]) - center)
        tasks, levels, budgets = [r2.linear_head(fit, [getattr(c, label) for c in train], test)
                                  for label in ("task", "difficulty", "budget")]
        predictions = {c.inputs: v2.constrained(c.inputs, level, budget)
                       for c, level, budget in zip(held, levels, budgets, strict=True)}
        reports[key] = v2.evaluate(held, predictions.__getitem__)
        reports[key]["task"] = task_metrics(truth, tasks)
    if any(r["counts"]["forbidden"] for r in reports.values()):
        raise ValueError("local-only boundary violated")
    result = {"reports": reports}
    if held[0].split == "dev":
        result["dev_gate_failures"] = r2.development_gate(reports, TAPS)
    return result


def benchmark(runtime: Path, name: str, *, pilot: bool, with_test: bool) -> dict[str, Any]:
    cases = v2.load_cases()
    train = [c for c in cases if c.split == "train"]
    splits = () if pilot else (("dev", "test") if with_test else ("dev",))
    selected = train[:3] if pilot else train.copy()
    for split in splits:
        selected.extend(c for c in cases if c.split == split)
    raw = extract(runtime, name, [c.inputs.text for c in selected])
    features, stats = unpack(name, raw, len(selected))
    out = {"benchmark": "xdm-r3b", "model": name, "pilot": pilot, "extraction": stats}
    for split in splits:
        indices = [i for i, c in enumerate(selected) if c.split in ("train", split)]
        out[split] = score(train, [c for c in selected if c.split == split],
                           {k: v[indices] for k, v in features.items()})
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=native.DEFAULT_RUNTIME)
    parser.add_argument("--model", choices=native.PROFILES, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true", help="Time three train inputs without fitting")
    mode.add_argument("--with-test", action="store_true", help="Also report test, never for tuning")
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    report = benchmark(args.runtime, args.model, pilot=args.pilot, with_test=args.with_test)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        sys.exit(f"R3B failed: {exc}")
