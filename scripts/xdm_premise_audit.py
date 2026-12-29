"""Post-hoc C7 evidence audit, not an additional training or model-selection pass."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from itertools import combinations, product

from scripts.benchmark_xdm_r4d3d3c7 import ROOT, Report, gold, verify_protocol
from scripts.xdm_history_match import cases
from scripts.xdm_premises import ALL, Observation, assess, compatible

PINS = {'history.json': '73c4723a083784b30abe7d9baf8126b004d1074c3f56fc4194412242416eaa40',
        'questions.json': 'fce96333f0024281cd6bfcdd275134e1757121c6dde485523cffef889fcfee71',
        'AUDIT.md': '9be7cda325cc7419c36dbd3f6ce667223223d8361b6344da3ffc37b20c3b00b0'}


def completions() -> dict[str, int]:
    counts: Counter[str] = Counter()
    probes = [x for x in ALL if sum(x) == 1 and not x[2]]
    for world, pair in product(ALL, combinations(probes, 2)):
        space = compatible(tuple(Observation(x, gold(world, x)) for x in ((0, 0, 0, 0), *pair)))
        for *values, blocked in product((0, 1, None), repeat=5):
            flag = None if blocked is None else bool(blocked)
            finding = assess(space, tuple(values), blocked=flag)
            counts[finding.reason.value] += 1
            actuals = {gold(h, x) and not veto for x in ALL for h in space for veto in (True, False)
                       if (flag is None or flag == veto) and all(a is None or a == b
                                                                  for a, b in zip(values, x, strict=True))}
            if actuals != ({False, True} if finding.expected is None else {finding.expected}):
                raise RuntimeError('diagnosis disagrees with completions')
    return dict(counts)


def audit() -> Report:
    verify_protocol()
    for file, pin in PINS.items():
        if hashlib.sha256((ROOT / file).read_bytes()).hexdigest() != pin:
            raise ValueError('audit inputs changed')
    rows = json.loads((ROOT / 'history.json').read_text())['trace']
    report: Report = {'pins': PINS, 'partial': completions()}
    for split, pool in [('fit', cases('fit')), ('fit_and_dev', cases('fit') + cases('dev'))]:
        stats: Counter[str] = Counter()
        for row in rows:
            world = tuple(row['world'])
            evidence = tuple(Observation(x, gold(world, x)) for x in pool)
            space = compatible(evidence)
            unknown = 0
            for x, veto in product(cases('final'), (False, True)):
                result = assess(space, x, blocked=veto)
                expected = gold(world, x) and not veto
                stats['wrong'] += int(result.matches(expected) is False)
                stats['determined'] += int(result.expected is not None)
                unknown += int(result.expected is None)
            stats['unknown'] += unknown
            stats['all_determined'] += int(unknown == 0)
        report[split] = dict(stats)
    return report


if __name__ == '__main__':
    print(json.dumps(audit(), sort_keys=True, indent=2))
