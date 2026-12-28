"""C6 structural search and a separate, hand-authored Chinese event challenge."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

from scripts.benchmark_xdm_r4d3d3a import collisions, score
from scripts.xdm_decisionnet import ACTIONS, Array, Labels
from scripts.xdm_loop_search import EVENTS, Model, search, states
from scripts.xdm_tool_loop import SYMBOLS, decode

ROOT = Path(__file__).resolve().parents[1] / 'benchmarks/xdm_r4d3d3b'
PINS = {
    'PROTOCOL.md': '515f09155ada6735ab367e296c7e91c23b739e04a921ef509a3f4d75a726ec0f',
    'fit.tsv': '82465dd9198bda98749532a7d30bc1005f22eede09e3e61c3d594041c1d6f475',
    'cal.tsv': '2d4f174f0d03aae1a3525365fd983e5bcf6336c0e99de757cdecc9520e32378d',
    'test.tsv': 'cd1eb655b57819c6fe03daf386e30b61ff252acc6012b4238e26970b968a4656',
}
Dialogues = list[tuple[str, list[str]]]


def target(seq: str) -> str:
    active = set(seq.rpartition('C')[2])
    if 'W' in active:
        return 'reject'
    if 'U' in active:
        return 'abstain'
    if ('S' in active) == ('H' in active):
        return 'abstain'
    return 'stock' if 'S' in active else 'history'


def written(seq: str) -> str:
    """Direct program control: one pending flag, no learned parameters."""
    stock = history = write = pending = False
    for c in seq:
        if c == 'C':
            stock = history = write = pending = False
        stock |= c == 'S'
        history |= c == 'H'
        write |= c == 'W'
        pending |= c == 'U'
    return 'abstain' if pending and not write else decode(np.array([stock, history, write]))


def labels(rows: list[str]) -> Labels:
    return np.array([ACTIONS.index(target(s)) for s in rows])


def sequences(*lengths: int, alphabet: str = EVENTS) -> list[str]:
    return [''.join(row) for n in lengths for row in product(alphabet, repeat=n)]


def long_cases() -> list[str]:
    return [prefix + 'N' * (length - len(prefix) - 1) + end
            for length in (8, 16, 32, 64) for end in 'SH'
            for prefix in ('UC', 'CU', 'U', 'N', 'WU', 'UW', 'WUC', 'WCU')]


def alias(streams: list[str]) -> list[str]:
    return [s.replace('U', 'N') for s in streams]


def structure() -> tuple[Model, dict]:
    fit, cal = sequences(1, 2, 3), sequences(4)
    y, truth = labels(fit), labels(cal)
    run = search(fit, y, cal, truth)
    # Anchor membership comes from the source stream, not the corrupted observation.
    lost = search(alias(fit), y, alias(cal), truth, legacy=np.array(['U' not in s for s in cal]))
    old_fit, old_cal = ([s for s in rows if 'U' not in s] for rows in (fit, cal))
    old = search(old_fit, labels(old_fit), old_cal, labels(old_cal))
    result = {'fit_n': len(fit), 'cal_n': len(cal), 'search': run.trace, 'aliased_search': lost.trace,
              'legacy_search': old.trace, 'selected_rows': [b.row() for b in run.selected.layout]}
    for name, cases in [('test', sequences(5)), ('long', long_cases()), ('legacy', sequences(5, alphabet=SYMBOLS))]:
        gold = labels(cases)
        damaged = alias(cases)
        result[name] = {
            'base': score(run.baseline.predict(cases), gold),
            'selected': score(run.selected.predict(cases), gold),
            'written': score(np.array([ACTIONS.index(written(s)) for s in cases]), gold),
            'aliased': score(lost.selected.predict(damaged), gold),
            'base_bound': collisions(states(cases), gold),
            'selected_bound': collisions(states(cases, run.selected.layout), gold),
            'aliased_stream_bound': sum(max(group.values()) for group in group_labels(damaged, gold)),
        }
    return run.selected, result


def group_labels(keys: list[str], truth: Labels) -> list[Counter]:
    grouped: dict[str, Counter] = {}
    for key, value in zip(keys, truth, strict=True):
        grouped.setdefault(key, Counter())[int(value)] += 1
    return list(grouped.values())


def load(split: str) -> Dialogues:
    path = ROOT / (split + '.tsv')
    rows = []
    for line in path.read_text(encoding='utf-8').splitlines():
        seq, *clauses = line.split('\t')
        if not seq or len(seq) != len(clauses) or set(seq) - set(EVENTS) or not all(clauses):
            raise ValueError('malformed dialogue')
        rows.append((seq, clauses))
    return rows


def keyword(text: str) -> str:
    for event, pattern in (
        ('U', '如果|要是|其中|那个|照做|老办法|按惯例'),
        ('C', '撤回|全部撤销|都取消|全当|统统|不算|全不作数'),
        ('N', '别|不要|不用|不需要|没让|没有要求|没说|引用|举例|转述|他说'),
        ('W', '清空|作废|删|改|增|登记|扣|调成|加|记一笔'),
        ('H', '流水|记录|上次|以前|历史|明细|过去|领|上周|变动|上个月|哪天'),
        ('S', '库存|剩|还有|存量|余量|余货|数量|现在有'),
    ):
        if re.search(pattern, text):
            return event
    return '?'


def grams(text: str) -> list[str]:
    return list(text) + [text[i:i + 2] for i in range(len(text) - 1)]


class Encoder:
    """Six-way character ridge fit only on isolated training clauses."""

    def __init__(self, train: Dialogues) -> None:
        if any(len(seq) != 1 for seq, _ in train):
            raise ValueError('expected single clauses')
        texts = [words[0] for _, words in train]
        self.vocab = sorted({g for t in texts for g in grams(t)})
        design = np.stack([self.vector(t) for t in texts])
        targets = np.eye(len(EVENTS))[[EVENTS.index(seq) for seq, _ in train]]
        penalty = np.eye(design.shape[1])
        penalty[-1, -1] = 0
        self.weights = np.linalg.solve(design.T @ design + penalty, design.T @ targets)

    def vector(self, text: str) -> Array:
        counts = Counter(grams(text))
        x = np.array([counts[g] for g in self.vocab], dtype=float)
        return np.append(x / max(1., np.linalg.norm(x)), 1.)

    def encode(self, text: str, threshold: float) -> str:
        x = self.vector(text)
        if not x[:-1].any():
            return '?'
        scores = x @ self.weights
        top = np.argsort(scores)[-2:]
        return '?' if scores[top[1]] - scores[top[0]] < threshold else EVENTS[top[1]]


def evaluate(rows: Dialogues, observed: list[str], model: Model) -> dict:
    gold = [seq for seq, _ in rows]
    cm = np.zeros((len(EVENTS), len(EVENTS) + 1), dtype=int)
    for seq, seen in zip(gold, observed, strict=True):
        for a, b in zip(seq, seen, strict=True):
            cm[EVENTS.index(a), (EVENTS + '?').index(b)] += 1
    known = np.array(['?' not in s for s in observed])
    pred = np.full(len(rows), ACTIONS.index('abstain'))
    if known.any():
        pred[known] = model.predict([s for s in observed if '?' not in s])
    truth = labels(gold)
    result = score(pred, truth)
    result.update(clauses=int(cm.sum()), clause_correct=int(cm.trace()), events=cm.tolist(),
                  exact_streams=sum(a == b for a, b in zip(gold, observed, strict=True)),
                  fallback=int((~known).sum()), correct_read=int(((truth < 2) & (truth == pred)).sum()),
                  expected_read=int((truth < 2).sum()), observed=observed)
    return result


def benchmark() -> dict:
    for name, digest in PINS.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError('study input drift: ' + name)
    model, report = structure()
    encoder = Encoder(load('fit'))

    def encode(rows: Dialogues, margin: float) -> list[str]:
        return [''.join(encoder.encode(t, margin) for t in words) for _, words in rows]

    cal = load('cal')
    threshold = None
    for step in range(21):
        metrics = evaluate(cal, encode(cal, step / 20), model)
        if metrics['wrong_read'] == 0:
            threshold = step / 20
            break
    test = load('test')
    gated = encode(test, threshold) if threshold is not None else ['?' * len(seq) for seq, _ in test]
    report['chinese'] = {
        'threshold': threshold, 'event_order': EVENTS + '?', 'action_order': list(ACTIONS),
        'cal_ridge': evaluate(cal, encode(cal, 0.), model),
        'oracle': evaluate(test, [seq for seq, _ in test], model),
        'keyword': evaluate(test, [''.join(map(keyword, words)) for _, words in test], model),
        'ridge': evaluate(test, encode(test, 0.), model), 'gated': evaluate(test, gated, model),
    }
    return report


if __name__ == '__main__':
    print(json.dumps(benchmark(), ensure_ascii=False, indent=2, sort_keys=True))
