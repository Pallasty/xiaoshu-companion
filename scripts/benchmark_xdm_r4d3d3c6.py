"""Offline C6: bounded development encounters, sealed family tests and hindsight only."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from scripts.benchmark_xdm_r4d3d3c5 import SEEDS, rebuild
from scripts.xdm_desks import TABLES, TASKS, Diagnosis, dataset, diagnose, direct, examples, table_for
from scripts.xdm_residual import TRAIN_MAC, Network, Strategy
from scripts.xdm_trail import Candidate, Day, Policy, Seal, check, context, develop, explore

ROOT = Path(__file__).resolve().parents[1] / 'benchmarks/xdm_r4d3d3c6'
PIN = '6b647df6f2e9e00450ff1c6cab967825f07c8b2cdb1117a5d6b4223cf772ca73'
Report = dict[str, Any]


@dataclass(frozen=True)
class Plan:
    parent: Network
    task: str
    seed: int
    diagnosis: Diagnosis
    trails: dict[Policy, tuple[Day, ...]]
    nominations: dict[Policy, Candidate | None]
    options: dict[Strategy, Candidate]


def encounters(parent: Network, task: str, seed: int) -> Plan:
    """Build all nominations without constructing FINAL. Cache identical branches within a day."""
    trails: dict[Policy, tuple[Day, ...]] = {p: () for p in Policy}
    nominations: dict[Policy, Candidate | None] = {}
    for day in (1, 2):
        raw = examples(task, 'fit', day)
        diagnosis = diagnose(raw)
        cache: dict[Strategy, Candidate] = {}
        if diagnosis.blocked:
            return Plan(parent, task, seed, diagnosis, trails, {}, cache)
        fit = dataset(raw, 'fit', diagnosis)
        dev = dataset(examples(task, 'dev', day), 'dev', diagnosis)
        key = context(parent, fit, diagnosis.action)

        def train(method: Strategy) -> Candidate:
            if method not in cache:
                cache[method] = develop(parent, fit, dev, method, seed + 1000 * (day - 1))
            return cache[method]

        for policy in Policy:
            previous = Day.restore(trails[policy][-1].snapshot()) if trails[policy] else None
            entry, nominations[policy] = explore(policy, key, day, train, previous)
            trails[policy] += (entry,)
    return Plan(parent, task, seed, diagnosis, trails, nominations, cache)


def evaluate(plan: Plan) -> Report:
    row: Report = {'task': plan.task, 'seed': plan.seed, **asdict(plan.diagnosis), 'policies': {}}
    if plan.diagnosis.blocked:
        return row
    rows = examples(plan.task, 'final', 2)
    final = dataset(rows, 'final', plan.diagnosis)
    control = dataset(rows, 'final', Diagnosis(0, 'recency'))
    row['program'] = int((direct(control.x, table_for(plan.task)) == control.y).sum())
    row['final_n'] = len(final.y)
    for policy, nominee in plan.nominations.items():
        gate = Seal(plan.parent, nominee)
        outcome = gate.decide(final)
        days = plan.trails[policy]
        trials = [a for d in days for a in d.attempts]
        charge = len(final.y) * nominee.net.mac_per_example if nominee else 0
        failed = sum(a.mac for a in trials if not a.passed)
        if nominee is not None and outcome is not None and not outcome.passed:
            failed += nominee.attempt.mac + charge
        row['policies'][policy.value] = {
            'days': [d.record() for d in days],
            'nominee': nominee.attempt.method.value if nominee else None,
            'final': asdict(outcome) if outcome is not None else None,
            'status': 'no_nominee' if outcome is None else ('accepted' if outcome.passed else 'rollback'),
            'retained_parent': gate.selected is plan.parent,
            'update_mac': TRAIN_MAC * len(trials), 'total_mac': sum(a.mac for a in trials) + charge,
            'failed_mac': failed, 'retained_inference_mac': gate.selected.mac_per_example,
        }
    # Retrospective ceiling, not callable by either development encounter.
    row['hindsight'] = [method.value for method, c in plan.options.items()
                        if c.attempt.passed and check(c.net, final).passed]
    return row


def summarize(records: list[Report]) -> Report:
    result = {}
    for policy in Policy:
        runs = [r['policies'][policy.value] for r in records if r['task'] in TABLES]
        result[policy.value] = {
            **{status: sum(r['status'] == status for r in runs) for status in ('accepted', 'rollback', 'no_nominee')},
            'attempts': sum(len(d['attempts']) for r in runs for d in r['days']),
            **{k: sum(r[k] for r in runs) for k in ('update_mac', 'total_mac', 'failed_mac')},
        }
    clean = [r for r in records if r['task'] in TABLES]
    return {'clean': result, 'n': len(clean), 'hindsight': sum(bool(r['hindsight']) for r in clean),
            'program': sum(r['program'] == r['final_n'] for r in clean)}


def benchmark() -> Report:
    if hashlib.sha256((ROOT / 'PROTOCOL.md').read_bytes()).hexdigest() != PIN:
        raise ValueError('protocol changed')
    plans = []
    for seed in SEEDS:
        parent = rebuild(seed)
        plans.extend(encounters(parent, task, seed) for task in TASKS)
    records = [evaluate(plan) for plan in plans]
    return {'protocol': PIN, 'summary': summarize(records), 'episodes': records}


def render(report: Report) -> str:
    header = {k: v for k, v in report.items() if k != 'episodes'}
    lines = []
    for row in report['episodes']:
        fields = {k: v for k, v in row.items() if k != 'policies'}
        runs = [f'        "{k}": ' + json.dumps(v, sort_keys=True, allow_nan=False) for k, v in row['policies'].items()]
        lines.append('    ' + json.dumps(fields, sort_keys=True)[:-1] + ', "policies": {\n' + ',\n'.join(runs) + '\n    }}')
    return json.dumps(header, indent=2, sort_keys=True)[:-2] + ',\n  "episodes": [\n' + ',\n'.join(lines) + '\n  ]\n}'


if __name__ == '__main__':
    print(render(benchmark()))
