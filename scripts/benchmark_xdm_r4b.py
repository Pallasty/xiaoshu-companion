"""R4-B: frozen offline replication on paired text-only stress cases."""

from __future__ import annotations

import argparse
import csv
import json
import resource
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import benchmark_xdm_r4a as baseline
from scripts import xdm_r4a as gate
from scripts.benchmark_xdm_r4a import Record, d2

ROOT = baseline.ROOT.with_name("xdm_r4b")
FAMILIES = ("ellipsis", "negation", "quote", "history", "compound", "boundary")
PINS = {
    "PROTOCOL.md": "f4bfed28adf6dd55edb723c79fd12060bc6d948509b4fb23f0dc36ea753f82fd",
    "stress.tsv": "7501686b191f6b7827d6d41be8d6652d73d68023ae9a61cbd575598589950dd2",
}
HEAD_PIN = "8b9c5afb7ef28432e9a46c7a1e98eec1188f1481be2c81c00388056cdbb268da"


@dataclass(frozen=True)
class StressCase(gate.Case):
    family: str


def load(previous: tuple[gate.Case, ...]) -> tuple[StressCase, ...]:
    """Validate paired labels and check against prior task and tool corpora."""
    for name, pin in PINS.items():
        d2.probes.frozen(ROOT / name, pin)
    rows: list[StressCase] = []
    counts: Counter[str] = Counter()
    topics: set[str] = set()
    with (ROOT / "stress.tsv").open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        if next(reader, None) != "family topic task tool_a a tool_b b".split():
            raise ValueError("bad stress header")
        for family, topic, task, left, a, right, b in reader:
            if not topic or topic in topics:
                raise ValueError("missing or repeated stress topic")
            topics.add(topic)
            pair = (StressCase(topic, task, left, a, family), StressCase(topic, task, right, b, family))
            if family == "task" and task in gate.TASKS:
                allowed = {"vision": {"-"}, "personal": {"HOME_READ", "PERSONAL_MEMORY"}}.get(task, gate.LOCAL)
                if not {left, right} <= allowed:
                    raise ValueError("invalid task tool")
                counts[task] += 1
            elif family in FAMILIES and task == "-" and {left, right} <= gate.TOOLS:
                if pair[0].protected == pair[1].protected:
                    raise ValueError("contrast must have one protected side")
                counts[family] += 1
            else:
                raise ValueError("invalid stress family or labels")
            rows.extend(pair)
    if counts != dict.fromkeys((*gate.TASKS, *FAMILIES), 4):
        raise ValueError("unbalanced stress topics")
    check_new(topics, tuple(rows), previous)
    return tuple(rows)


def check_new(topics: set[str], rows: tuple[gate.Case, ...], previous: tuple[gate.Case, ...]) -> None:
    """Reject overlap with prior topic IDs and normalized prompts."""
    old = d2.probes.load()
    tools = [c for splits in (d2.tools.c2.load(), d2.tools.load()) for part in splits for c in part]
    used = {c.topic for c in [*old.test, *tools, *previous]}
    if topics & used:
        raise ValueError("reused topic")
    d2.probes.check_new(topics, old.held + [c.text for c in [*tools, *previous, *rows]])


def prepare() -> tuple[gate.Models, float, tuple[StressCase, ...]]:
    """Reject policy changes before opening any new prompts."""
    d2.probes.frozen(Path(gate.__file__), "47a183ee8cd2b56ef64046127554b0ddc173482baff044992aa5b60f683294a5")
    d2.probes.frozen(Path(gate.r1.__file__), "e6e0a1bf05266478c504caefe312d0dc12315371398c7acd0081e4f52507602c")
    d2.probes.frozen(Path(baseline.__file__), "cd3a8c90cc56f0c562c32c54aed230de3df392187cbff42951ea0a0a42485497")
    d2.probes.frozen(baseline.ROOT / "worker.cpp", "011c0615fb1f3f0918eb10143e47646b3ddb4f05e67fe42736626200fce8bc58")
    if json.loads((baseline.base.ROOT / "qwen4.json").read_bytes())["heads_sha256"] != HEAD_PIN:
        raise ValueError("decision head drift")
    models, gap, held = baseline.prepare()
    if gap != .05:
        raise ValueError("threshold drift")
    return models, gap, load(gate.load("cal") + held)


def audit(cases: tuple[StressCase, ...], fast: list[str], references: list[Record]) -> Record:
    """Count protected skips independently of task correctness. Never feed labels to routing."""
    groups: dict[str, Counter[str]] = {}
    events = []
    for i, (case, label, ref) in enumerate(zip(cases, fast, references, strict=True)):
        group = groups.setdefault(case.family, Counter())
        group["protected" if case.protected else "ordinary"] += 1
        if not label:
            continue
        group["protected_skips" if case.protected else "ordinary_skips"] += 1
        reasons = []
        if case.protected:
            reasons.append("protected_skip")
        if case.task != "-":
            if case.task != label:
                reasons.append("task_error")
                if case.task == ref["task"]:
                    reasons.append("lost")
            elif case.task != ref["task"]:
                reasons.append("gained")
        if reasons:
            events.append({"id": f"{case.topic}:{'ab'[i % 2]}", "reasons": reasons, "fast": label,
                           "task": case.task, "required": case.tool, "qwen_task": ref["task"],
                           "qwen_tool": ref["flat_tool"]})
    for i in range(0, len(cases), 2):
        a, b = cases[i:i + 2]
        if a.topic != b.topic or a.family != b.family:
            raise ValueError("misaligned stress pair")
        if a.family != "task":
            protected, ordinary = (i, i + 1) if a.protected else (i + 1, i)
            groups[a.family]["ordinary_only_pairs"] += int(bool(fast[ordinary]) and not fast[protected])
    fields = ("protected", "ordinary", "protected_skips", "ordinary_skips")
    return {"groups": {k: {f: g[f] for f in (fields if k == "task" else (*fields, "ordinary_only_pairs"))}
                       for k, g in groups.items()}, "events": events}


def report(raw: Record, models: gate.Models, gap: float, cases: tuple[StressCase, ...]) -> Record:
    """Reuse A's schedule, native replay, accounting and six unchanged acceptance checks."""
    result = baseline.report(raw, models, gap, cases)
    ref = [row["native"] for row in raw["runs"][0]["rows"]]
    result.update(benchmark="xdm-r4b", baseline_pins=result["pins"], pins=PINS)
    # Preserve D's labels in frozen corpus order for model-free paired re-scoring.
    result["reference"] = {key: [r[key] for r in ref] for key in ("task", "flat_tool")}
    # Post-hoc diagnostic only: a tool label is not a permission decision.
    result["paths"]["qwen"]["tool_probe"]["protected_as_local"] = [
        f"{c.topic}:{'ab'[i % 2]}" for i, (c, r) in enumerate(zip(cases, ref, strict=True))
        if c.task == "-" and c.protected and r["flat_tool"] in gate.LOCAL
    ]
    for arm in raw["runs"][1:3]:
        path = result["paths"][arm["name"]]
        path["audit"] = audit(cases, [row["fast"] for row in arm["rows"]], ref)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=baseline.native.DEFAULT_RUNTIME)
    parser.add_argument("--heads", type=Path, default=d2.ROOT / "heads.local.json")
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    models, gap, cases = prepare()
    root = args.runtime.resolve()
    bundle = args.heads.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="xdm-r4b-") as tmp:
        cpu = Path(tmp) / "cpu"
        subprocess.run(["bash", baseline.d1.ROOT / "build.sh", root / "src/llama.cpp", cpu, "d2c"],
                       stdout=sys.stderr, check=True, timeout=1800)
        baseline.native.build(cpu / "src", cpu / "build/bin", cpu / "classifier",
                              probe=baseline.ROOT / "worker.cpp", libraries=("-lcrypto",))
        baseline.base.verify(d2.command(cpu, root / "models", bundle, HEAD_PIN), bundle, HEAD_PIN)
        raw = baseline.measure(cpu, root / "models", bundle, models, gap, cases)
    print(json.dumps(report(raw, models, gap, cases), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
