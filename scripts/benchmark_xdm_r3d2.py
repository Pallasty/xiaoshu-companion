"""D2: export frozen CPU prefix heads, compare native inference and inventory Qwen4 GGUFs."""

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

from scripts import audit_xdm_r3d2 as inventory
from scripts import benchmark_xdm_r3d1 as d1
from scripts.benchmark_xdm_r3d1 import Matrix, native, probes, tools

ROOT = d1.ROOT.with_name("xdm_r3d2")
R2 = probes.r2
HEADS = ("task", "difficulty", "flat_tool")
SHARDS = ["6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033",
          "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"]


def corpus() -> tuple[list[str], list[str], dict[str, list[str]], dict[str, list[str]]]:
    """Keep text, training targets and held-only evaluation targets separate."""
    cases = probes.load()
    train, held = tools.load()
    inputs = [c.inputs.text for c in cases.train] + [c.text for c in train]
    tests = cases.held + [c.text for c in held]
    labels = {k: [getattr(c, k) for c in cases.train] for k in HEADS[:2]}
    truth = {k: [getattr(c, k) for c in cases.test] * 2 for k in HEADS[:2]}
    labels["flat_tool"] = [c.label for c in train]
    truth["flat_tool"] = [c.label for c in held]
    if len(set(inputs + tests)) != 328:
        raise ValueError("unexpected duplicate or incomplete split")
    return inputs, tests, labels, truth


def fit_head(features: Matrix, labels: list[str]) -> dict[str, Any]:
    fit = R2.unit(features)
    center = fit.mean(axis=0)
    names, weights = R2.fit_linear_head(R2.unit(fit - center), labels)
    return {"labels": names, "center": center.tolist(), "weights": weights.T.tolist()}


def reference(head: dict[str, Any], features: Matrix) -> tuple[Matrix, list[str]]:
    x = R2.unit(R2.unit(features) - np.asarray(head["center"]))
    scores = x @ np.asarray(head["weights"]).T
    gaps = np.diff(np.sort(scores, axis=1)[:, -2:], axis=1).ravel()
    names = np.asarray(head["labels"])
    return scores, np.where(gaps > 1e-12, names[scores.argmax(axis=1)], "").tolist()


def extract(cpu: Path, models: Path, texts: list[str]) -> Matrix:
    cmd = native.sandbox(cpu / "reference", cpu / "build/bin", models, d1.PROFILE, True)
    raw = d1.invoke(cmd, "prefix", texts[:1] + texts + texts[:1])
    return d1.unpack(raw, "prefix", len(texts))[0]


def export(cpu: Path, models: Path, output: Path, hashes: list[str]) -> str:
    """Fit on training features only and exclusively create a versioned JSON artifact."""
    inputs, _, labels, _ = corpus()
    train = extract(cpu, models, inputs)
    heads = {k: fit_head(train[:144] if k != "flat_tool" else train[144:], labels[k]) for k in HEADS}
    bundle = {"schema": 1, "arch": "qwen4exp", "layer": 16, "width": 2048, "norm": "l2-center-l2",
              "shards": hashes, "heads": heads}
    data = json.dumps(bundle, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    with output.open("xb") as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest()


def command(cpu: Path, models: Path, bundle: Path, digest: str) -> list[str]:
    """Bind only the selected heads and model. The expected digest is a separate trust input."""
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("expected lowercase SHA-256 pin")
    cmd = native.sandbox(cpu / "classifier", cpu / "build/bin", models, d1.PROFILE, True)
    idx = cmd.index("--chdir")
    cmd[idx:idx] = ["--ro-bind", str(bundle.resolve(strict=True)), "/heads.json", "--setenv", "XDM_HEAD_SHA256", digest]
    return cmd


def predict(cmd: list[str], texts: list[str], *, audit: bool = False) -> list[dict[str, Any]]:
    result = subprocess.run(cmd, input=json.dumps({"texts": texts, "audit": audit}), stdout=subprocess.PIPE,
                            text=True, check=True, timeout=1800)
    rows = json.loads(result.stdout)
    expected = {*HEADS, "execution_authorized"} | ({"scores"} if audit else set())
    if (len(rows) != len(texts) or any(set(r) != expected or r["execution_authorized"] is not False for r in rows)):
        raise ValueError("invalid native response or unauthorized action")
    return rows


def compare(expected: dict[str, tuple[Matrix, list[str]]], actual: list[dict[str, Any]],
            truth: dict[str, list[str]]) -> dict[str, Any]:
    """Check scores on all texts, but accuracy only on each head's own labeled held set."""
    if len(actual) != 121 or actual[0] != actual[-1]:
        raise ValueError("missing or unequal replay")
    prior = json.loads((d1.ROOT / "qwen4.json").read_text())["decisions"]
    result = {}
    for key in HEADS:
        ref, labels = expected[key]
        predicted = [r[key] for r in actual[:-1]]
        scores = np.asarray([r["scores"][key] for r in actual[:-1]])
        if scores.shape != ref.shape or not np.isfinite(scores).all() or predicted != labels:
            raise ValueError("native decisions differ")
        error = float(np.max(np.abs(scores - ref)))
        if not 0 <= error <= 1e-9:
            raise ValueError("score mismatch")
        labeled = predicted[72:] if key == "flat_tool" else predicted[:72]
        correct = sum(x == y for x, y in zip(labeled, truth[key], strict=True))
        if correct != prior[key]["correct"]:
            raise ValueError("accuracy changed since D1")
        result[key] = {"matched": len(predicted), "scores": int(scores.size), "max_abs": error,
                       "labeled": len(labeled), "correct": correct}
    return result


def reject_faults(cpu: Path, models: Path, bundle: Path) -> list[str]:
    """Exercise the native loader before model load. Supply fresh pins for schema faults."""
    errors = {"corruption": "head digest mismatch", "layer": "head schema mismatch",
              "labels": "invalid label order", "width": "bad head width", "shard": "model digest mismatch"}
    original = bundle.read_bytes()
    tmp = cpu / "invalid.json"
    for case, message in errors.items():
        data = json.loads(original)
        head = data["heads"]["difficulty"]
        if case == "layer":
            data["layer"] = 20
        elif case == "labels":
            head["labels"].reverse()
        elif case == "width":
            head["weights"][0].pop()
        tmp.write_bytes(original + b" " if case == "corruption" else json.dumps(data).encode())
        pin = hashlib.sha256(original if case == "corruption" else tmp.read_bytes()).hexdigest()
        cmd = command(cpu, models, tmp, pin)
        if case == "shard":
            # Mount a tiny wrong file instead of reading the actual first shard.
            cmd[cmd.index(cmd[-2]) - 1] = str(tmp)
        proc = subprocess.run(cmd, input=json.dumps({"texts": ["你好！"]}), capture_output=True, text=True, timeout=60)
        if proc.returncode != 1 or proc.stdout or message not in proc.stderr:
            raise ValueError(f"unexpected rejection behavior: {case}")
    return list(errors)


def report(bundle: Path, summary: dict[str, Any], stats: dict[str, Any], faults: list[str]) -> dict[str, Any]:
    return {"benchmark": "xdm-r3d2", "model": "qwen4", "shards_sha256": SHARDS,
            "heads_sha256": hashlib.sha256(bundle.read_bytes()).hexdigest(), "heads_bytes": bundle.stat().st_size,
            "corpus_sha256": [probes.scan.FROZEN[probes.v2.CORPUS], probes.DIGEST, tools.DIGEST],
            "rejected": faults, "decisions": stats, "inventory": summary}


def benchmark(cpu: Path, models: Path, destination: Path | None) -> dict[str, Any]:
    libs = cpu / "build/bin"
    native.build(cpu / "src", libs, cpu / "reference", probe=d1.ROOT / "decision.cpp")
    native.build(cpu / "src", libs, cpu / "inventory", probe=ROOT / "inventory.cpp")
    cmd = native.sandbox(cpu / "inventory", libs, models, d1.PROFILE, True)
    # Verify exact training weights inside the same read-only sandbox before export.
    hashes = subprocess.check_output(cmd[:-5] + ["/usr/bin/sha256sum", *cmd[-2:]], text=True, timeout=1200)
    if [line.split()[0] for line in hashes.splitlines()] != SHARDS:
        raise ValueError("unexpected training model digests")
    summary = inventory.summarize(json.loads(subprocess.check_output(cmd, timeout=600)))
    bundle = cpu / "heads.json"
    pin = export(cpu, models, bundle, SHARDS)
    faults = reject_faults(cpu, models, bundle)
    _, tests, _, truth = corpus()
    features = extract(cpu, models, tests)
    heads = json.loads(bundle.read_bytes())["heads"]
    expected = {k: reference(heads[k], features) for k in HEADS}
    rows = predict(command(cpu, models, bundle, pin), tests + tests[:1], audit=True)
    stats = compare(expected, rows, truth)
    result = report(bundle, summary, stats, faults)
    if destination:
        with destination.open("xb") as out:
            out.write(bundle.read_bytes())
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=native.DEFAULT_RUNTIME)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--export", type=Path, help="Create a new validated heads file; never overwrite")
    mode.add_argument("--reuse", type=Path, help="Native inference only on fixed D1 prompts; requires --sha256")
    parser.add_argument("--sha256", help="Trusted digest of the exported heads file")
    args = parser.parse_args()
    if bool(args.reuse) != bool(args.sha256):
        parser.error("--reuse and --sha256 are required together")
    if args.export and args.export.exists():
        parser.error("destination exists")
    root = args.runtime.resolve()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory(prefix="xdm-d2-") as tmp:
        cpu = Path(tmp) / "cpu"
        subprocess.run(["bash", d1.ROOT / "build.sh", root / "src/llama.cpp", cpu], stdout=sys.stderr,
                       check=True, timeout=1800)
        native.build(cpu / "src", cpu / "build/bin", cpu / "classifier", probe=ROOT / "native.cpp",
                     libraries=("-lcrypto",))
        if args.reuse:
            result = predict(command(cpu, root / "models", args.reuse, args.sha256), d1.PROMPTS)
        else:
            result = benchmark(cpu, root / "models", args.export)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        sys.exit(f"D2 failed: {exc}")
