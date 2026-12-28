"""No LAN traffic: drive the production reader with synthetic wire events."""
from unittest.mock import MagicMock

import pytest

from server import onkyo_eiscp as avr
from server.status_snapshot import requested_status, summarize


def read(monkeypatch, *chunks, connect_error=None):
    udp = MagicMock()
    udp.recvfrom.return_value = avr.build_eiscp_packet('ECNPR-RZ5100/60128/XX/demo'), ('127.0.0.1', 60128)
    tcp = MagicMock()
    tcp.__enter__.return_value = tcp
    tcp.recv.side_effect = (*chunks, TimeoutError())
    monkeypatch.setattr(avr.socket, 'socket', lambda *args: udp)
    monkeypatch.setattr(avr.socket, 'create_connection', MagicMock(return_value=tcp, side_effect=connect_error))
    result = avr.OnkyoEiscpClient('127.0.0.1')._probe_sync().to_dict()
    assert all(avr.parse_eiscp_frames(call.args[0])[0].endswith('QSTN') for call in tcp.sendall.call_args_list)
    return result


def report(row):
    return summarize('home_status', {'ok': True, 'devices': {'adapters': {'onkyo': row}}}, query='客厅功放现在是什么状态')


@pytest.mark.parametrize('case,expected', [('timeout','timeout'), ('refused','connect_error'),
                                          ('closed','closed'), ('partial','incomplete')])
def test_transport_is_not_a_power_reading(monkeypatch, case, expected):
    chunks = {'closed':[b''], 'partial':[b'ISCP']}.get(case, [])
    row = read(monkeypatch, *chunks, connect_error=ConnectionRefusedError() if case == 'refused' else None)
    assert row['reachable'] and not row['tcp_responding']
    assert row['zones'][0]['power'] == 'unknown' and '待机' not in row['note']
    assert row['tcp_status'] == expected
    assert '实时状态未确认' in report(row) and '待机' not in report(row)


def test_incomplete_power_not_inferred_from_other_zones(monkeypatch):
    row = read(monkeypatch, avr.build_eiscp_packet('ZPW00') + avr.build_eiscp_packet('MVL28'))
    assert row['zones'][0]['power'] == 'unknown' and row['zones'][1]['power'] == 'standby'
    assert '电源未确认' in report(row) and '待机' not in report(row)


@pytest.mark.parametrize('power,label', [('00','待机'), ('01','开机')])
def test_complete_frames_survive_later_reset(monkeypatch, power, label):
    payload = b''.join(avr.build_eiscp_packet(cmd) for cmd in ('PWR'+power, 'MVL28', 'AMT01', 'SLI10'))
    row = read(monkeypatch, payload[:7], payload[7:], ConnectionResetError())
    assert row['tcp_responding'] and row['tcp_status'] == 'responding'
    text = report(row)
    assert label in text and 'demo' not in text
    if power == '01':
        assert '音量 40' in text and '已静音' in text and 'BD/DVD' in text
    else:
        assert '音量' not in text and 'BD/DVD' not in text


def test_bogus_data_not_spoken(monkeypatch):
    row = read(monkeypatch, avr.build_eiscp_packet('PWR01'))
    row['zones'][0].update(source='private', volume=True, muted='private')
    assert '开机' in report(row) and 'private' not in report(row) and '音量' not in report(row)


@pytest.mark.parametrize('text', ['客厅功放现在是什么状态', '安桥功放开机了吗？', 'Onkyo功放现在待机吗'])
def test_local_query(text):
    assert requested_status(text) == ('home_status',)


@pytest.mark.parametrize('text', ['打开客厅功放', '功放待机', '功放静音', '为什么功放不能开机？'])
def test_not_a_status_query(text):
    assert not requested_status(text)


@pytest.mark.parametrize('raw', [avr.build_eiscp_packet('PWR00', destination='x'),
                                avr.build_eiscp_packet('PWR000').replace(b'000', b'0\xff0'),
                                avr.build_eiscp_packet('PWR00').replace(b'!1', b'  ')])
def test_invalid_receiver_reply_cannot_confirm_standby(monkeypatch, raw):
    row = read(monkeypatch, raw)
    assert row['zones'][0]['power'] == 'unknown'
    assert '待机' not in report(row)


def test_discovery_destination_is_separate_from_state():
    payload = avr.build_eiscp_packet('ECNPR-RZ5100/60128/XX/demo', destination='x')
    assert avr.parse_eiscp_frames(payload) == []
    assert avr.parse_eiscp_frames(payload, discovery=True) == ['ECNPR-RZ5100/60128/XX/demo']
