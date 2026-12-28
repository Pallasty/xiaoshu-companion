"""Offline controls and independent accounting for the held-out B3 experiment."""

from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import median
from typing import Any
from unittest.mock import Mock, patch

import pytest

from scripts import benchmark_xdm_r4d3d2b3 as audit
from scripts import collect_xdm_r4d3d2b3 as collector
from scripts import xdm_r4d3d2b3 as bank
from scripts.collect_xdm_r4d3d2a import request
from scripts.xdm_r4d3d2a import partitions


def test_frozen_order_and_answer_independence() -> None:
    pairs = bank.design()
    assert bank.manifest(pairs)['plan'] == 'f4e73a09a7fafd1e8e5bccea32ddd311256552514c3171148b515317a7a5a8e3'
    planned = list(bank.steps(pairs))
    assert planned[:256] == [(p.task, e) for p in pairs for e in p.efforts]
    assert Counter(p.first for p in pairs) == {'on': 64, 'off': 64}
    assert Counter(t.family for t, _ in planned[256:]) == dict.fromkeys(bank.TYPED, 16)
    for t, arm in planned:
        body = bank.payload(t, arm)
        assert body == bank.payload(replace(t, target='not the answer'), arm)
        if arm == 'schema':
            spec = body.pop('response_format')['json_schema']
            assert spec['strict'] and spec['schema'] == bank.schema(t.family)
            assert body == request(t.prompt, 'off')
        else:
            assert body == request(t.prompt, arm)


def test_public_contract_not_development_or_action_only() -> None:
    assert bank.contract('structure', '{"depot":"any","equal":false}')
    for text in ('{"from":1,"to":3}', '{"equal":1,"depot":"ok"}', 'bad', '{}'):
        assert not bank.contract('structure', text)
    assert not bank.contract('tool', '{"action":"stock"}')
    assert bank.contract('tool', '{"action":"reject","site":"?","ticket":"?"}')
    assert bank.schema('tool')['required'] == ['action', 'site', 'ticket']
    assert bank.schema('math') == {'type': 'number'}
    with pytest.raises(ValueError):
        bank.schema('dag')
    with pytest.raises(ValueError):
        bank.route('oracle', 'condition', False)


@pytest.fixture(scope='module')
def lines() -> list[str]:
    controls = {c.task.prompt: c.good for c in partitions()['evaluation']}

    def send(body: dict[str, Any]) -> dict[str, Any]:
        answer = controls[body['messages'][0]['content']]
        message = {'role': 'assistant', 'content': '<think>private-test</think>' + answer}
        return {'model': 'qwen4', 'choices': [{'message': message, 'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': 20, 'completion_tokens': 8}}

    return list(collector.capture(bank.design(), 'mock', send))


def test_all_controls_and_redaction(lines: list[str]) -> None:
    assert 'private-test' not in str(lines)
    rows = audit.public_rows(lines, 'mock')
    result = audit.report(rows, 'mock')
    assert result['on_vs_off']['both_correct'] == 128
    assert result['capture']['outcomes'] == {'final': 320}
    for group in ['common', 'all']:
        for policy in result[group].values():
            assert policy['correct'] == policy['conforming'] == policy['requests'] == 128
            assert policy['tool']['action_correct'] == policy['tool']['correct'] == 16
    for key in ('run', 'task', 'answer', 'prompt', 'plan', 'seq', 'build'):
        assert f'"{key}":' not in json.dumps(rows)


def test_reject_incomplete_and_cross_batch(lines: list[str]) -> None:
    for damaged in (lines[:-1], lines + [lines[0]], lines[:256] + lines[257:] + [lines[256]]):
        with pytest.raises(ValueError):
            audit.public_rows(damaged, 'mock')
    for key, value in [('build', 'other'), ('seq', True), ('arm', 'off'), ('task', 'other'),
                       ('reason', 'timeout'), ('plan', 'foreign'), ('run', '0' * 32), ('latency_ms', 0)]:
        line = json.dumps({**json.loads(lines[-1]), key: value})
        with pytest.raises(ValueError):
            audit.public_rows([*lines[:-1], line], 'mock')


def test_unknowns_and_fallback_costs(lines: list[str]) -> None:
    changed = []
    for line in lines:
        row = json.loads(line)
        row.update(latency_ms={'off': 3, 'on': 5, 'schema': 7}[row['arm']], completion_tokens=None)
        if row['arm'] == 'off':
            row.update(reason='truncated', answer=None)
        if row['arm'] == 'schema':
            row.update(reason='invalid_json', answer='')
        changed.append(json.dumps(row))
    report = audit.report(audit.public_rows(changed, 'mock'), 'mock')
    assert report['on_vs_off']['unavailable'] == 128
    assert report['common']['oracle']['n'] == 0
    assert report['common']['oracle']['delta_ms_vs_on'] is None
    fallback = report['all']['contract_first']
    assert fallback['requests'] == 256 and fallback['correct'] == 128
    assert fallback['latency_ms'] == 128 * 8 and fallback['median_ms'] == fallback['p95_ms'] == 8
    assert fallback['completion_tokens'] is None and fallback['token_records'] == 0
    assert report['all']['schema_first']['completed'] == 64
    assert report['all']['schema_first']['correct'] == 0


def test_action_is_separate_from_binding(lines: list[str]) -> None:
    changed = []
    for line in lines:
        row = json.loads(line)
        value = json.loads(row['answer'])
        if type(value) is dict and 'action' in value and row['arm'] == 'schema':
            row.update(answer=json.dumps({**value, 'ticket': 'wrong'}))
        changed.append(json.dumps(row))
    stats = audit.report(audit.public_rows(changed, 'mock'), 'mock')['all']['hybrid_contract']['tool']
    assert stats['action_correct'] == stats['conforming'] == 16 and stats['correct'] == 0


def test_cli_no_network_or_overwrite_by_default(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / 'private.jsonl'
    args = ['experiment', '--collect', str(path), '--build', 'mock']
    send = Mock(side_effect=TimeoutError('private-error'))
    with patch.object(collector, 'local_qwen4', send):
        with patch.object(sys, 'argv', ['experiment']):
            collector.main()
        assert json.loads(capsys.readouterr().out)['calls'] == 320
        with patch.object(sys, 'argv', args), pytest.raises(SystemExit):
            collector.main()
        assert not path.exists() and not send.called
        with patch.object(sys, 'argv', args + ['--allow-local-qwen4']):
            collector.main()
            with pytest.raises(FileExistsError):
                collector.main()
    assert path.stat().st_mode & 0o777 == 0o600 and send.call_count == 320
    rows = audit.public_rows(path.read_text().splitlines(), 'mock')
    assert audit.report(rows, 'mock')['all']['always_off']['completed'] == 0


def test_public_validation(lines: list[str]) -> None:
    rows = audit.public_rows(lines, 'mock')
    for change in ({'conforms': False}, {'correct': 1}, {'answer': 'leak'}, {'latency_ms': -1},
                   {'completion_tokens': True}, {'reason': 'transport'}):
        arm = rows[0]['arms']['off']
        with patch.dict(arm, change), pytest.raises(ValueError):
            audit.report(rows, 'mock')


def test_public_artifact_costs() -> None:
    rows = [json.loads(line) for line in (bank.DEST / 'rows.jsonl').read_text().splitlines()]
    expected = json.loads((bank.DEST / 'results.json').read_text())
    with patch('http.client.HTTPConnection', side_effect=AssertionError):
        assert audit.report(rows, expected['build']) == expected
    assert expected['capture']['requests'] == 320
    for cohort in ('all', 'common'):
        group = [r for r in rows if cohort == 'all' or all(a['correct'] is not None for a in r['arms'].values())]
        for policy, stats in expected[cohort].items():
            times, tokens, choices = [], [], []
            for row in group:
                f, arms = row['family'], row['arms']
                deep = f in {'math', 'condition', 'extraction'}
                paths = {'always_off': 'off', 'always_on': 'on', 'family': 'on' if deep else 'off',
                         'budget': 'on' if f in {'condition', 'extraction'} else 'off',
                         'schema_first': 'schema' if 'schema' in arms else 'off',
                         'hybrid_contract': 'on' if deep else 'schema' if f in {'structure', 'tool'} else 'off',
                         'contract_first': 'off' if arms['off']['conforms'] else 'off on',
                         'oracle': min(arms, key=lambda a: (not arms[a]['correct'], arms[a]['latency_ms'],
                                                          ['off', 'on', 'schema'].index(a)))}
                path = paths[policy].split()
                times.append(sum(arms[a]['latency_ms'] for a in path))
                tokens.extend(arms[a]['completion_tokens'] for a in path)
                choices.append(arms[path[-1]]['correct'] is True)
            assert len(choices) == stats['n'] and sum(choices) == stats['correct']
            assert len(tokens) == stats['requests'] and sum(t is not None for t in tokens) == stats['token_records']
            known = [t for t in tokens if t is not None]
            assert (sum(known) if known else None) == stats['completion_tokens']
            if times:
                assert sum(times) == stats['latency_ms'] and median(times) == stats['median_ms']
                assert sorted(times)[(95 * len(times) - 1) // 100] == stats['p95_ms']
