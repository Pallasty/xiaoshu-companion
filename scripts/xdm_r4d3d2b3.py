"""Frozen evaluation contract, schedule and pre-answer routing. No model I/O."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from typing import Any

from scripts.benchmark_xdm_r4c3dag import ROOT
from scripts.collect_xdm_r4d3d2a import _digest, plan, request
from scripts.xdm_r4d3d1 import Task, _decode
from scripts.xdm_r4d3d2a import Pair, partitions, schedule
from scripts.xdm_r4d3d2b2 import FAMILY_ON, POLICIES as BASELINES, conforms, select

DEST = ROOT / 'benchmarks/xdm_r4d3d2b3'
PINS = {
    'benchmarks/xdm_r4d3d2b3/PROTOCOL.md': '58d3e04c4d52c15841ef34f10a746057eef5718c3e9e7c9fb679ff2e75d0a64e',
    'benchmarks/xdm_r4d3d2a/results.json': 'c0bcc6260b991d70e27f6fd667cee819ae62f0227956e225746803e89c85ae69',
    'scripts/collect_xdm_r4d3d2a.py': '105bdaa76d0697169ef6c4c315214830eac71b192231baa89b053d1dbb38504f',
    'scripts/xdm_r4d3d2a.py': '7d15eac51b605dd09da6c278cdbf69d2745277022cdf88ce49d29aee3d574d04',
    'scripts/xdm_r4d3d2b2.py': '898e4701b70762780931748d0053983c6db8a89625ef0d618b99cd2acff64224',
    'scripts/xdm_r4d3d_trace.py': '2be038e726c322892ed3c4daaf7612490b14e1b457aee43155221fd1edf07a6f',
}
TYPED = frozenset({'math', 'condition', 'structure', 'tool'})
POLICIES = (*BASELINES[:-1], 'schema_first', 'hybrid_contract', 'oracle')


def design() -> tuple[Pair, ...]:
    """Verify dependencies and the original two-arm evaluation schedule."""
    for path, expected in PINS.items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f'evaluation dependency drift: {path}')
    pairs = schedule(partitions(), 'evaluation')
    baseline = json.loads((ROOT / 'benchmarks/xdm_r4d3d2a/results.json').read_text())['partitions']['evaluation']
    if (len(pairs) != 128 or sum(p.task.family in TYPED for p in pairs) != 64
            or not plan(pairs, 'evaluation').items() <= baseline.items()):
        raise ValueError('evaluation plan drift')
    return pairs


def schema(family: str) -> dict[str, Any]:
    """Public types only; no task-specific values or reference answers."""
    if family in ('condition', 'math'):
        return {'type': 'boolean' if family == 'condition' else 'number'}
    if family == 'structure':
        fields = {'depot': {'type': 'string'}, 'equal': {'type': 'boolean'}}
    elif family == 'tool':
        fields = {'action': {'type': 'string', 'enum': ['stock', 'history', 'reject']},
                  'site': {'type': 'string'}, 'ticket': {'type': 'string'}}
    else:
        raise ValueError('no constrained arm')
    return {'type': 'object', 'properties': fields, 'required': list(fields), 'additionalProperties': False}


def contract(family: str, text: str) -> bool:
    if family != 'structure':
        return conforms(family, text)
    try:
        value = _decode(text, 16384)
    except ValueError:
        return False
    return (type(value) is dict and value.keys() == {'depot', 'equal'}
            and type(value['depot']) is str and type(value['equal']) is bool)


def route(policy: str, family: str, off_valid: bool) -> tuple[str, ...]:
    """Charge every requested arm; only contract_first consumes the off format bit."""
    if policy == 'hybrid_contract' and family in FAMILY_ON:
        return ('on',)
    if policy in ('schema_first', 'hybrid_contract'):
        return ('schema',) if family in TYPED else ('off',)
    return select(policy, family, off_valid)


def steps(pairs: tuple[Pair, ...]) -> Iterator[tuple[Task, str]]:
    for pair in pairs:
        for arm in pair.efforts:
            yield pair.task, arm
    for pair in pairs:
        if pair.task.family in TYPED:
            yield pair.task, 'schema'


def payload(task: Task, arm: str) -> dict[str, Any]:
    if arm != 'schema':
        return request(task.prompt, arm)
    body = request(task.prompt, 'off')
    body['response_format'] = {'type': 'json_schema', 'json_schema': {
        'name': 'output', 'strict': True, 'schema': schema(task.family)}}
    return body


def manifest(pairs: tuple[Pair, ...]) -> dict[str, Any]:
    requests = [(arm, payload(task, arm)) for task, arm in steps(pairs)]
    routes = [(p, f, valid, route(p, f, valid)) for p in POLICIES if p != 'oracle'
              for f in sorted({pair.task.family for pair in pairs}) for valid in (False, True)]
    return {'plan': _digest([PINS, requests, routes]), 'tasks': len(pairs), 'calls': len(requests),
            'base': plan(pairs, 'evaluation')}
