"""Post-hoc C9 diagnostic: mute the inherited logits only in the new scope."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

from scripts.benchmark_xdm_r4d3d3c9 import ROOT, SEEDS, Plan, Report, compare, evaluate, rebuild
from scripts.xdm_relations import FIT, Experts, targets

PINS = {'results.json': 'ca4039f8ebbaa60a666fcde457f4070c602703d827e6e4b16d34befeafb4bae4',
        'OFFSET.md': '3bc76bd710edaa59ec5a1877321db57320cceff0daa08084b92bfc7fd1b6f9a1'}


def grouped(rows: list[Report]) -> dict[str, int]:
    return {'wrong': sum(r['host']['wrong'] for r in rows),
            'xor_wrong': sum(r['host']['wrong'] for r in rows if r['world'] < 6),
            'unless_wrong': sum(r['host']['wrong'] for r in rows if r['world'] >= 6),
            'fit_and_final_perfect': sum(not (r['fit_errors'] or r['host']['wrong'] or r['old_lost']) for r in rows),
            'old_lost': sum(r['old_lost'] for r in rows)}


def diagnostic() -> Report:
    for file, pin in PINS.items():
        if hashlib.sha256((ROOT / file).read_bytes()).hexdigest() != pin:
            raise ValueError('changed diagnostic input')
    original = json.loads((ROOT / 'results.json').read_text())['traces']
    features = ('raw', 'relations', 'wide')
    frozen = []
    for seed in SEEDS:
        root = rebuild(seed)
        models = {f: replace(Experts.initialize(f, seed, 'joint'), isolate=True).train(root, targets(FIT))
                  for f in features}
        frozen.append(Plan(seed, root, models, {}))
    report: Report = {'pins': PINS}
    for f in features:
        baseline = original[f + '_joint']
        muted = [row for p in frozen for row in evaluate(p, p.models[f])]
        report[f] = {'inherited': grouped(baseline), 'isolated': grouped(muted),
                     'isolated_vs_inherited': compare(muted, baseline)}
    return report


if __name__ == '__main__':
    print(json.dumps(diagnostic(), indent=2, sort_keys=True))
