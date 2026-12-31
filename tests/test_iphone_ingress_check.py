import json
from subprocess import CompletedProcess
from unittest.mock import patch

import pytest

from scripts import iphone_ingress_check as check


def chain(hook='input', family='inet', policy='drop'):
    return dict(family=family, table='private_table', name='private_chain',
                hook=hook, policy=policy, prio=0, type='filter')


def rule(c, *expr):
    return {'rule': dict(family=c['family'], table=c['table'], chain=c['name'],
                         expr=list(expr), comment='PRIVATE')}


def match(left, right):
    return {'match': dict(op='==', left=left, right=right)}


def port(value):
    return match({'payload': {'protocol': 'tcp', 'field': 'dport'}}, value)


def collect(c, *rules):
    with patch.object(check, '_read', side_effect=[[{'chain': c}], [{'chain': c}, *rules]]):
        return check.snapshot()[0]


def test_no_chain_is_not_authorization():
    with patch.object(check, '_read', return_value=[]):
        assert check.snapshot()[0] == {'v4': {}, 'v6': {}}


def test_inet_both_families_and_no_leak():
    c = chain()
    summary = collect(c, rule(c, match({'meta': {'key': 'iifname'}}, 'PRIVATE'),
                              match({'payload': {'protocol': 'ip', 'field': 'saddr'}}, 'PRIVATE'),
                              port(9444), {'accept': None}))
    assert set(summary['v4']['input']) == {'default_drop', 'iface', 'source', 'accept', 'port'}
    assert summary['v6']['input'] == ['default_drop']
    assert 'PRIVATE' not in json.dumps(summary) and 'private' not in json.dumps(summary)


@pytest.mark.parametrize('value', [9444, {'range': [9000, 9500]}, {'set': [22, 9444]}])
def test_forward_port_and_other_port(value):
    c = chain('forward', 'ip6', 'accept')
    result = collect(c, rule(c, port(value), {'reject': None}), rule(c, port(443), {'drop': None}))
    assert result['v4'] == {}
    assert set(result['v6']['forward']) == {'default_accept', 'port', 'reject'}


def test_prerouting_other_port_can_be_redirected():
    c = chain('prerouting', 'ip', 'accept')
    result = collect(c, rule(c, port(443), {'redirect': {'port': 9444}}))
    assert 'rewrite' in result['v4']['prerouting']


def test_jump_and_unknown_expression():
    c = chain()
    child = dict(family='inet', table=c['table'], name='next_chain')
    with patch.object(check, '_read', side_effect=[
            [{'chain': c}, {'chain': child}],
            [{'chain': c}, rule(c, {'jump': {'target': child['name']}})],
            [{'chain': child}, rule(child, port('@PRIVATE'), {'vmap': 'PRIVATE'})]]):
        summary = check.snapshot()[0]
    assert set(summary['v4']['input']) == {'default_drop', 'branch', 'unknown'}


def test_list_only_no_external_args():
    response = CompletedProcess([], 0, json.dumps({'nftables': [{'metainfo': {'json_schema_version': 1}}]}), '')
    with patch.object(check.subprocess, 'run', return_value=response) as run:
        assert check._read() == []
        assert check._read('inet', 'private_table', 'private_chain') == []
        for call in run.call_args_list:
            args, = call.args
            assert args[:4] == ['/usr/bin/sudo', '-n', '--', '/usr/sbin/nft']
            assert args[4:9] == ['-j', '-n', '-s', '-t', 'list']
            assert args[9] in ('chains', 'chain') and call.kwargs['capture_output']
        for bad in ['x;flush', '-x', 'a b', 'x\n', 'a/b', 'x*']:
            with pytest.raises(ValueError):
                check._read('ip', 'base', bad)
        assert run.call_count == 2


@pytest.mark.parametrize('reply', [CompletedProcess([], 1, 'PRIVATE', ''),
                                   CompletedProcess([], 0, 'PRIVATE', 'warning'),
                                   CompletedProcess([], 0, '{"nftables": []}', '')])
def test_read_failure_is_redacted(reply, capsys):
    with patch.object(check.os, 'geteuid', return_value=1000), patch.object(
            check.subprocess, 'run', return_value=reply) as run:
        assert check.main(['--owner-check']) == 1
        assert run.call_count == 1
    output = capsys.readouterr()
    assert not output.err and 'PRIVATE' not in output.out and 'HOLD' in output.out


def test_no_implicit_sudo():
    with patch.object(check.subprocess, 'run') as run, patch.object(check.os, 'geteuid', return_value=0):
        for args in ([], ['--owner-check'], ['--owner-check', '1234']):
            assert check.main(args) == 1
        run.assert_not_called()


def test_snapshot_change_or_stable_always_hold(capsys):
    with patch.object(check.os, 'geteuid', return_value=1000), patch.object(
            check, 'snapshot', side_effect=[({}, b'a'), ({}, b'b'), ({}, b'c'), ({}, b'c')]):
        assert check.main(['--owner-check']) == 1
        assert check.main(['--owner-check']) == 2
    assert all(json.loads(line)['decision'] == 'HOLD' for line in capsys.readouterr().out.splitlines())


def test_mixed_default_policies_not_merged_to_one_verdict():
    one, two = chain(), dict(chain('input', 'ip', 'accept'), name='another')
    with patch.object(check, '_read', side_effect=[
            [{'chain': one}, {'chain': two}], [{'chain': two}], [{'chain': one}]]):
        report, _ = check.snapshot()
    assert report['v4']['input'] == ['default_accept', 'default_drop']
    assert report['v6']['input'] == ['default_drop']


def test_shared_chain_policies_and_unrelated_hooks():
    c = chain('input', 'ip')
    with patch.object(check, '_read', side_effect=[
            [{'chain': c}, {'chain': chain('output', 'ip6')}],
            [{'chain': c}, rule(c, {'accept': None})]]) as read:
        result, _ = check.snapshot()
    assert read.call_count == 2 and not result['v6']
    assert 'unconditional_accept' in result['v4']['input']


def test_unresolved_named_source_and_set_are_not_treated_as_proof():
    c = chain()
    result = collect(c, rule(c, match({'meta': {'key': 'iifname'}}, '@PRIVATE'),
                             {'accept': None}))
    assert set(result['v6']['input']) == {'iface', 'default_drop', 'accept', 'unknown'}


def test_read_stage_is_safe_to_share(capsys):
    with patch.object(check.os, 'geteuid', return_value=1000), patch.object(
            check.subprocess, 'run', return_value=CompletedProcess([], 1, '', 'PRIVATE')):
        assert check.main(['--owner-check']) == 1
    assert json.loads(capsys.readouterr().out)['status'] == 'metadata_unavailable'
