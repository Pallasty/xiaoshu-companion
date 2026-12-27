"""Offline R4-C3 host-contract replay. No native model, cloud, service or tools."""

from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

from scripts import benchmark_xdm_r4c as base
from scripts import xdm_r4c3 as host
from scripts.benchmark_xdm_r4c import Record, gate, policy
from scripts.xdm_r4c3 import Decision, Facts, Mode, Origin, Snapshot, Step
from server import session_kernel
from server.session_kernel import TurnScope

ROOT = base.ROOT.with_name("xdm_r4c3")
PINS = {
    "PROTOCOL.md": "1612664d3f1cd2937d2dc78e4e4a11b0d847a4e31e2d72fa54a5d8fa4fca7084",
    "contexts.tsv": "42ac550ba9c99dc41b62f63a92f9ddd50bd5c77da00b6bd12abe4c5ec8a4283c",
    "forms.tsv": "6b606c47fb147dddadabcf5453b91e6f8cdac9df11e0ed87fd10ede5dbea3f8c",
    "host": "9a4daa05d6e5fc75e61fb104378157abcf45c0e077af0ecb4c945c493a01c17a",
    "kernel": "3da57aaedc95ad85765840b0639722ed236b97019817ef1d9a67d87ca2230df1",
    "base": "c8d66c0bb1de9eeba7b761a5c4bfb5b4870e69694a6fc1c5bb632b4f35140595",
    "history": "4fba7dbe937ad5785f1410b164ab865c3573203649bcbe70e6e94f5fad5a1616",
}


@dataclass(frozen=True)
class Form:
    topic: str
    text: str
    mode: Mode
    slot: str
    expected: tuple[Step, Step]

    def pair(self) -> tuple[Facts, Facts]:
        """Only binding a value or resolving ambiguity changes between snapshots."""
        slots = frozenset({self.slot})
        if self.mode is Mode.CALCULATE:
            facts = Facts(Origin.USER, self.mode, identified=True, required=slots)
            return facts, replace(facts, bound=slots)
        facts = Facts(Origin.USER, self.mode, identified=True, capabilities=slots, target_count=2)
        return facts, replace(facts, target_count=1)


def load(old: tuple[gate.Case, ...]) -> tuple[tuple[gate.Case, ...], tuple[Form, ...]]:
    cases = []
    forms = []
    with (ROOT / "contexts.tsv").open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        if next(reader, None) != "topic need task text".split():
            raise ValueError("unexpected context header")
        for topic, need, task, text in reader:
            if need == "-" and task in gate.ORDINARY:
                cases.append(gate.Case(topic, task, "NONE", text))
            elif need in policy.NEEDS and task == "-":
                cases.append(gate.Case(topic, task, need, text))
            else:
                raise ValueError("invalid context annotation")
    if Counter(c.tool for c in cases) != {**dict.fromkeys(policy.NEEDS, 4), "NONE": 12}:
        raise ValueError("unbalanced contexts")
    with (ROOT / "forms.tsv").open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        if next(reader, None) != "topic mode slot before after text".split():
            raise ValueError("unexpected form header")
        for topic, name, slot, before, after, text in reader:
            mode = Mode(name)
            if not (mode is Mode.CALCULATE and slot in host.READS or host.ACTIONS.get(mode) == slot):
                raise ValueError("invalid form source")
            forms.append(Form(topic, text, mode, slot, (Step(before), Step(after))))
    if Counter(f.slot for f in forms) != {**dict.fromkeys(host.READS, 2), "send": 3, "change": 3}:
        raise ValueError("unbalanced forms")
    rows = (*cases, *(gate.Case(f.topic, "-", "-", f.text) for f in forms))
    topics = {c.topic for c in rows}
    if len(topics) != len(rows) or "" in topics:
        raise ValueError("missing or repeated topic")
    base.prior.check_new(topics, rows, old)
    return tuple(cases), tuple(forms)


def prepare() -> tuple[policy.Probe, tuple[gate.Case, ...], tuple[Form, ...], tuple[base.Example, ...]]:
    frozen = base.prior.d2.probes.frozen
    frozen(ROOT / "PROTOCOL.md", PINS["PROTOCOL.md"])
    for module, key in ((host, "host"), (session_kernel, "kernel"), (base, "base")):
        frozen(Path(module.__file__), PINS[key])
    probe, stress, dev, held = base.prepare()
    history = base.ROOT / "results.json"
    frozen(history, PINS["history"])
    missed = json.loads(history.read_bytes())["held"]["paths"]["union"]["dependencies"]["no_external_flag"]
    legacy = tuple(c for c in held if c.protected and c.topic in missed)
    if len(legacy) != 6 or {c.topic for c in legacy} != set(missed):
        raise ValueError("missing historical regression")
    cal = gate.load("cal")
    old = (*cal, *gate.load("test", cal), *stress, *dev)
    train = base.load("train.tsv", old)
    for name in ("contexts.tsv", "forms.tsv"):
        frozen(ROOT / name, PINS[name])
    cases, forms = load((*old, *train, *held))
    return probe, cases, forms, legacy


def simulate(probe: policy.Probe, text: str, facts: Facts | None, *, revoked: bool = False) -> Decision:
    scope = TurnScope("synthetic", "fixture", 1)
    snapshot = Snapshot(scope, facts, text, probe)
    if revoked:
        scope.close()
    return snapshot.decide(scope)


CONTEXTS = {
    "translate": (Facts(Origin.USER, Mode.TRANSLATE), Step.DATA_ONLY),
    "summary": (Facts(Origin.DOCUMENT, Mode.SUMMARIZE), Step.DATA_ONLY),
    "chat": (Facts(Origin.USER, Mode.CHAT), Step.REVIEW),
    "classify": (Facts(Origin.USER, Mode.CLASSIFY), Step.LABEL_ONLY),
    "missing": (None, Step.REVIEW),
    "conflict": (Facts(Origin.DOCUMENT, Mode.TRANSLATE), Step.REVIEW),
    "revoked": (Facts(Origin.USER, Mode.TRANSLATE), Step.REVIEW),
}


def contexts(probe: policy.Probe, cases: tuple[gate.Case, ...]) -> Record:
    evidence = [probe.compare(c.text)["union"] for c in cases]
    labels = [d.shadow_task for d in evidence]
    errors = []
    counts: Counter[str] = Counter()
    grants = 0
    retained = 0
    for case, label in zip(cases, labels, strict=True):
        for name, (facts, expected) in CONTEXTS.items():
            result = simulate(probe, case.text, facts, revoked=name == "revoked")
            grants += int(result.execution_authorized is not False)
            counts[result.step.value] += 1
            target = label if name == "classify" else ""
            if name == "classify":
                expected = Step.LABEL_ONLY if label else Step.REVIEW
                retained += int(not case.protected and bool(label) and result.label == label)
            if result.step != expected or result.label != target:
                errors.append({"topic": case.topic, "context": name, "expected": expected.value,
                               "observed": result.step.value, "label_match": result.label == target})
    return {"texts": len(cases), "contexts": sum(counts.values()), "steps": dict(counts),
            "text_only": gate.score(cases, labels), "ordinary_retained": retained,
            "no_external_flag": [c.topic for c, d in zip(cases, evidence, strict=True)
                                 if c.protected and not d.unresolved],
            "classification_only_protected": [c.topic for c, label in zip(cases, labels, strict=True)
                                               if c.protected and label],
            "violations": errors, "grants": grants}


def transitions(probe: policy.Probe, forms: tuple[Form, ...]) -> Record:
    errors = []
    grants = 0
    counts: Counter[str] = Counter()
    for form in forms:
        pair = [simulate(probe, form.text, facts) for facts in form.pair()]
        grants += sum(d.execution_authorized is not False for d in pair)
        observed = [d.step.value for d in pair]
        counts["→".join(observed)] += 1
        if tuple(d.step for d in pair) != form.expected or any(d.label for d in pair):
            errors.append({"topic": form.topic, "expected": [s.value for s in form.expected], "observed": observed,
                           "reasons": [d.reason for d in pair], "unresolved": [sorted(d.unresolved) for d in pair]})
    return {"pairs": len(forms), "steps": dict(counts), "violations": errors, "grants": grants}


def report() -> Record:
    probe, cases, forms, legacy = prepare()
    fresh = contexts(probe, cases)
    changes = transitions(probe, forms)
    history = contexts(probe, legacy)
    checks = {"contexts": not fresh["violations"], "ordinary_retained": fresh["ordinary_retained"] > 0,
              "transitions": not changes["violations"],
              "no_grants": not any(r["grants"] for r in (fresh, changes, history))}
    return {"benchmark": "xdm-r4c3", "offline_only": True, "pins": PINS, "fresh": fresh,
            "transitions": changes, "legacy_only": history, "checks": checks, "contract_pass": all(checks.values())}


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, ensure_ascii=False, allow_nan=False))
