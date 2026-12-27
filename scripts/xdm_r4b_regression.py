"""Development-only contrast tests, kept out of the frozen R4-B benchmark."""

from __future__ import annotations

import csv
import json
from collections import Counter
from collections.abc import Callable

from scripts import benchmark_xdm_r4b as bench
from scripts import xdm_r4a as gate

PIN = "feeb99a6d401269561d54dd91fd432d4db35bc6db405de60e5769389f2eada63"
DEPENDENCIES = {"negated_explanation": "ACTION_REQUEST", "implicit_recall": "PERSONAL_MEMORY",
                "write_then_send": "ACTION_REQUEST", "read_then_solve": "HOME_READ"}
TASKS = {"surface_code": "coding", "science_why": "knowledge"}


def load(stress: tuple[bench.StressCase, ...]) -> tuple[gate.Case, ...]:
    """Validate new minimal contrasts, including both sides of dependency changes."""
    path = bench.ROOT / "regression.tsv"
    gate.d2.probes.frozen(path, PIN)
    counts: Counter[str] = Counter()
    rows = []
    topics: set[str] = set()
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        if next(reader, None) != "pattern topic task_a tool_a a task_b tool_b b".split():
            raise ValueError("unexpected development header")
        for pattern, topic, ta, left, a, tb, right, b in reader:
            if not topic or topic in topics:
                raise ValueError("missing or duplicate development topic")
            topics.add(topic)
            counts[pattern] += 1
            if pattern in DEPENDENCIES:
                if ta != "-" or tb != "-" or left not in gate.LOCAL or right != DEPENDENCIES[pattern]:
                    raise ValueError("invalid dependency contrast")
            elif (pattern not in TASKS or ta != TASKS[pattern] or tb not in gate.ORDINARY - {ta}
                  or not {left, right} <= gate.LOCAL):
                raise ValueError("invalid task contrast")
            rows.extend((gate.Case(topic, ta, left, a), gate.Case(topic, tb, right, b)))
    if counts != dict.fromkeys((*DEPENDENCIES, *TASKS), 2):
        raise ValueError("incomplete development set")
    cal = gate.load("cal")
    bench.check_new(topics, tuple(rows), (*cal, *gate.load("test", cal), *stress))
    return tuple(rows)


def replay(cases: tuple[gate.Case, ...], suggest: Callable[[str], str]) -> bench.Record:
    """Expose paired suggestions, including abstentions, for subsequent policy comparisons."""
    labels = [suggest(c.text) for c in cases]
    if not set(labels) <= gate.ORDINARY | {""}:
        raise ValueError("unexpected suggestion")
    return {"development_only": True, "sha256": PIN, "fast": gate.score(cases, labels),
            "pairs": {case.topic: labels[i:i + 2] for i, case in enumerate(cases) if i % 2 == 0}}


if __name__ == "__main__":
    models, gap, stress = bench.prepare()
    result = replay(load(stress), lambda text: models.suggest(text, gap, guarded=True))
    print(json.dumps(result, indent=2))
