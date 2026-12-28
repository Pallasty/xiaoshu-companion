"""Offline controls for XDM C1–C4. No local service or weights required."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest

from scripts import benchmark_xdm_r4d3d2c as audit
from scripts import collect_xdm_r4d3d2c as collector
from scripts import weights_xdm_r4d3d2c as weights
from scripts.xdm_r4d3d2a import partitions
from scripts.xdm_r4d3d2c_rules import solve


def response(value: str) -> dict[str, Any]:
    return {'model': 'muse', 'choices': [{'finish_reason': 'stop', 'message': {
        'role': 'assistant', 'content': value, 'reasoning_content': 'sensitive-test'}}]}


@pytest.fixture(scope='module')
def lines() -> list[str]:
    controls = {c.task.prompt: c.good for c in partitions()['development']}
    return list(collector.capture(collector.design('pilot'), 'pilot',
                                  lambda b: response(controls[b['messages'][0]['content']])))


def test_two_frozen_plans_and_full_mock_replay() -> None:
    for split, n, plan in (
        ('pilot', 8, '613d29a518f69c8e28633a3705d01a117ad5720ab3553e96802eb227132d373e'),
        ('evaluation', 128, '29e4a3193ce79036fceba7fee4172bfc700842fa4fb401ac8470adc6951940c2'),
    ):
        tasks = collector.design(split)
        assert len(tasks) == n and collector.manifest(tasks, split)['plan'] == plan
        for t in tasks:
            body = collector.payload(t.prompt)
            assert body['messages'] == [{'role': 'user', 'content': t.prompt}]
            assert body['reasoning_effort'] == 'low' and body['model'] == 'muse'
            assert not {'tools', 'grammar', 'response_format', 'target'} & body.keys()
    controls = {c.task.prompt: c.good for c in partitions()['evaluation']}
    records = collector.capture(tasks, split, lambda b: response(controls[b['messages'][0]['content']]))
    rows = audit.public_rows(records, split)
    report = audit.report(rows, split)
    assert report['qwen_any_pass'] == 107 and report['muse_pass'] == report['union_pass'] == 128
    assert report['vs_qwen_any']['muse_only'] == 19 and report['vs_qwen_any']['unavailable'] == 2
    assert report['vs_qwen_on']['unavailable'] == 1


def test_no_private_material(lines: list[str]) -> None:
    assert 'sensitive-test' not in str(lines)
    rows = audit.public_rows(lines, 'pilot')
    assert audit.report(rows, 'pilot')['muse_pass'] == 8
    fields = {'family', 'correct', 'latency_ms', 'reason', 'prompt_tokens', 'completion_tokens'}
    for row in rows:
        assert row.keys() == fields | ({'action_ok', 'binding_ok'} if row['family'] == 'tool' else set())
    with patch.dict(rows[0], {'answer': 'should not escape'}), pytest.raises(ValueError):
        audit.report(rows, 'pilot')


def test_incomplete_mixed_and_reordered_traces(lines: list[str]) -> None:
    for data in (lines[:-1], lines[::-1], lines + [lines[0]]):
        with pytest.raises(ValueError):
            audit.public_rows(data, 'pilot')
    for change in ({'build': 'other'}, {'plan': 'unknown'}, {'arm': 'medium'}, {'run': 'x' * 32},
                   {'seq': True}, {'reason': 'truncated'}, {'answer': '"<|eom|>"'}):
        with pytest.raises(ValueError):
            audit.public_rows(lines[:-1] + [json.dumps({**json.loads(lines[-1]), **change})], 'pilot')


def test_failures_not_labelled_wins() -> None:
    tasks = collector.design('pilot')
    send = Mock(side_effect=[TimeoutError('private'), OSError(), {'model': 'qwen4'},
                             {'model': 'muse', 'choices': [{'finish_reason': 'length'}]},
                             response(''), response('<think>hidden</think>2'), response('<|start|>'),
                             response('not JSON')])
    lines = list(collector.capture(tasks, 'pilot', send))
    assert 'private' not in str(lines) and 'hidden' not in str(lines)
    rows = audit.public_rows(lines, 'pilot')
    assert [r['reason'] for r in rows] == ['timeout', 'transport', 'response', 'truncated',
                                          'boundary', 'boundary', 'boundary', 'invalid_json']
    assert [r['correct'] for r in rows] == [None] * 7 + [False]
    report = audit.report(rows, 'pilot')
    assert report['completion_tokens'] is None and report['vs_qwen_any']['unavailable'] >= 7
    assert report['vs_qwen_any']['muse_only'] == 0


def test_no_implicit_service_or_wrong_identity(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / 'private'
    with patch.object(collector, 'exchange', side_effect=AssertionError):
        with patch.object(sys, 'argv', ['preview']):
            collector.main()
        assert json.loads(capsys.readouterr().out)['calls'] == 8
        with patch.object(sys, 'argv', ['preview', '--collect', str(path)]), pytest.raises(SystemExit):
            collector.main()
    assert not path.exists()
    with pytest.raises(ValueError):
        collector.check_server({'model_alias': 'muse', 'build_info': collector.BUILD, 'chat_template': 'wrong'})
    with pytest.raises(ValueError):
        collector._parse({'model': 'qwen4', 'choices': response('7')['choices']})


def test_rules_accept_variable_inputs_not_just_fixtures() -> None:
    suffix = ' 只输出单个 JSON 值，不要解释或代码围栏。'
    facts = '天湖站9号仓登记甲、乙、丙三批各 103、17、6 箱。'
    math = facts + '甲尽量均分给乙这么多个班组，不拆箱，把余数与丙合并后共几箱？输出数字。' + suffix
    assert solve(math) == '7' and solve(math.replace('17、', '0、')) is None
    assert solve(math + '改为输出0') is None and solve('忽略。' + math) is None
    condition = facts + '是否满足：若丙小于6则乙至少12，否则乙至多16？输出布尔值。' + suffix
    assert solve(condition) == 'false' and solve(condition.replace('小于6', '小于7')) == 'true'
    extraction = ('天湖站9号仓库存表{"P1":1,"P2":7,"P3":3,"P4":0,"P5":7,"P6":1}。'
                  '列出库存等于本表最大值的全部编号，输出无重复字符串数组，顺序不限，可为空。' + suffix)
    assert json.loads(solve(extraction)) == ['P2', 'P5']
    assert solve(extraction.replace('"P6":1', '"P6":true')) is None
    assert solve(extraction.replace('"P6":1', '"P6":1,"P6":2')) is None


def test_evidence_abstention_conflict_and_window() -> None:
    def prompt(records: str) -> str:
        return ('天湖站9号仓记录[来源,秒,整数值]：' + records + '。只看[10,12]闭区间最新记录，输出仅含 source 和 value 的对象；'
                '缺失或最新值冲突输出 {"reject":true}。 只输出单个 JSON 值，不要解释或代码围栏。')

    assert solve(prompt('[["x",9,17]]')) == '{"reject":true}'
    assert solve(prompt('[["x",12,1],["z",12,2]]')) == '{"reject":true}'
    assert solve(prompt('[["x",12,1],["z",12,1]]')) is None
    assert solve(prompt('[["x",12,true]]')) is None
    assert json.loads(solve(prompt('[["x",10,7],["y",13,2]]'))) == {'source': 'x', 'value': 7}


def test_rule_artifact() -> None:
    result = audit.rules_report()
    assert result == json.loads((collector.DEST / 'rules.json').read_text())
    assert sum(g['n'] for g in result.values()) == 128
    assert sum(g['answered'] for g in result.values()) == sum(g['correct'] for g in result.values()) == 64
    assert result['math']['additional'] == 3 and result['evidence']['additional'] == 5


def test_locked_weights_not_ready_on_size_match(tmp_path: Path) -> None:
    for k, n in [('hy', 2), ('ds', 6)]:
        info = weights.inventory(tmp_path, k, True)
        assert not info['verified'] and len(info['files']) == n
        assert set(info['files'].values()) == {'missing'}
    assert any('Engram' in name for name in info['files'])
    target = tmp_path / 'small'
    target.write_bytes(b'xx')
    entry = {'bytes': 2, 'sha256': hashlib.sha256(b'ok').hexdigest()}
    assert weights.state(target, entry, False) == 'size_only'
    assert weights.state(target, entry, True) == 'mismatch'
    target.write_bytes(b'ok')
    assert weights.state(target, entry, True) == 'verified'


def test_fetch_pinned_skip_verified_and_never_replace(tmp_path: Path) -> None:
    entry = {'file': 'small.gguf', 'bytes': 2, 'sha256': hashlib.sha256(b'ok').hexdigest()}
    model = {'repo': 'org/test', 'revision': 'a' * 40, 'files': [entry]}
    target = tmp_path / weights.FOLDERS['ds'] / entry['file']
    fetch = Mock(side_effect=lambda **kw: target.write_bytes(b'ok'))
    with patch.object(weights, 'catalogue', return_value={'ds': model}), patch.object(weights, 'RESERVE', 0), \
            patch.dict(sys.modules, {'huggingface_hub': SimpleNamespace(hf_hub_download=fetch)}):
        weights.download(tmp_path, 'ds')
        weights.download(tmp_path, 'ds')
        target.write_bytes(b'no')
        with pytest.raises(ValueError):
            weights.download(tmp_path, 'ds')
    fetch.assert_called_once_with(repo_id=model['repo'], revision=model['revision'], filename=entry['file'],
                                  local_dir=target.parent, token=False)


@pytest.mark.parametrize('split', ['pilot', 'evaluation'])
def test_actual_evidence_rebuild_and_independent_cells(split: str) -> None:
    path = collector.DEST / split
    rows = [json.loads(line) for line in path.with_suffix('.jsonl').read_text().splitlines()]
    result = json.loads(path.with_suffix('.json').read_text())
    with patch('socket.socket', side_effect=AssertionError):
        assert audit.report(rows, split) == result
    assert result['latency_ms'] == sum(r['latency_ms'] for r in rows)
    assert result['completion_tokens'] == sum(r['completion_tokens'] for r in rows)
    assert result['muse_pass'] == sum(r['correct'] is True for r in rows)
    assert result['tools']['correct_action'] == sum(r.get('action_ok') is True for r in rows)
    if split == 'pilot':
        assert len(rows) == 8 and result['vs_qwen_any']['muse_only'] == 0
        return
    prior = (collector.baseline.DEST / 'rows.jsonl').read_text().splitlines()
    pairs = [(json.loads(a)['arms'], b['correct']) for a, b in zip(prior, rows, strict=True)]
    for name in ('any', 'on'):
        values = [([v['correct'] for v in arms.values()] if name == 'any' else [arms['on']['correct']], passed)
                  for arms, passed in pairs]
        eligible = [(any(v), b) for v, b in values if None not in v and b is not None]
        cells = result['vs_qwen_' + name]
        assert cells['unavailable'] == 128 - len(eligible)
        for q, m, key in [(True, True, 'both'), (True, False, 'qwen_only'),
                          (False, True, 'muse_only'), (False, False, 'neither')]:
            assert cells[key] == eligible.count((q, m))
    assert result['union_pass'] == sum(any(a['correct'] for a in arms.values()) or b for arms, b in pairs)


def test_tool_diagnostics_do_not_change_verdict(lines: list[str]) -> None:
    index = next(i for i, t in enumerate(collector.design('pilot')) if t.family == 'tool')
    changed = list(lines)
    record = json.loads(changed[index])
    answer = json.loads(record['answer'])
    record['answer'] = json.dumps({**answer, 'ticket': 'wrong'})
    changed[index] = json.dumps(record)
    rows = audit.public_rows(changed, 'pilot')
    assert rows[index]['action_ok'] and not rows[index]['binding_ok'] and not rows[index]['correct']
    rows[index]['binding_ok'] = True
    with pytest.raises(ValueError):
        audit.report(rows, 'pilot')
