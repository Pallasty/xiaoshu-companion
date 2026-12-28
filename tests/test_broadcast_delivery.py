"""No family data, network, audio or real satellite required."""
import pytest

from tests.test_daily_readonly_role_workflows import admin, connection, env  # noqa: F401

URL = '/api/household/broadcast'


def sync(ws, **message):
    ws.send_json(message)
    ws.send_json({'type': 'ping'})
    assert ws.receive_json()['type'] == 'pong'


def test_receipt_requires_original_socket_and_is_terminal(env):
    headers = admin(env)[1]
    with connection(env, kind='phone') as a, connection(env, kind='pad') as b:
        sent = env.client.post(URL, headers=headers, json={'message': '开饭啦', 'target_body_ids': ['phone-test1234']}).json()
        msg = a.receive_json()
        url = URL + '/' + msg['broadcast_id']
        assert sent['delivered_ws_body_ids'] == ['phone-test1234']
        assert env.client.get(url).status_code == 403

        def state():
            report = env.client.get(url, headers=headers).json()
            assert '开饭啦' not in str(report)
            return report['receipts']['phone-test1234']

        assert state() == 'pending'
        receipt = dict(type='broadcast_receipt', broadcast_id=msg['broadcast_id'], status='played')
        sync(b, **receipt, body_id='phone-test1234')
        sync(a, **dict(receipt, status='bogus'))
        assert state() == 'pending'
        sync(a, **receipt)
        sync(a, **dict(receipt, status='aborted'))
        assert state() == 'played'


def test_disconnect_marks_unknown_and_replacement_cannot_confirm(env):
    headers = admin(env)[1]
    with connection(env) as ws:
        sent = env.client.post(URL, headers=headers, json={'message':'晚饭', 'target_body_ids':['phone-test1234']}).json()
        ws.receive_json()
    with connection(env) as replacement:
        sync(replacement, type='broadcast_receipt', broadcast_id=sent['broadcast_id'], status='played')
        report = env.client.get(URL + '/' + sent['broadcast_id'], headers=headers).json()
        assert report['receipts'] == {'phone-test1234': 'unknown'}


def test_broadcast_dnd_does_not_mute_interactive_speech(env):
    headers = admin(env)[1]
    with connection(env, kind='pad') as quiet, connection(env, kind='phone') as phone:
        sync(quiet, type='broadcast_preferences', muted=True)
        assert not env.rt.satellite_hub.get_satellite('pad-test1234').dnd
        sent = env.client.post(URL, headers=headers, json={'message':'晚饭', 'target_rooms':['living_room']}).json()
        assert 'pad-test1234' in sent['skipped_body_ids']
        assert 'pad-test1234' not in sent['delivered_ws_body_ids']
        assert phone.receive_json()['message'] == '晚饭'
        sync(quiet, type='broadcast_preferences', muted=False)
        sent = env.client.post(URL, headers=headers, json={'message':'晚饭', 'target_body_ids':['pad-test1234']}).json()
        assert quiet.receive_json()['broadcast_id'] == sent['broadcast_id']


@pytest.mark.parametrize('value', ['kitchen', [' '], [2], []])
def test_bad_target_never_expands_to_whole_house(env, value):
    response = env.client.post(URL, headers=admin(env)[1], json={'message':'晚饭', 'target_rooms':value})
    assert response.status_code == 400


def test_missing_receipt_expires_without_replay():
    from server.broadcast_receipts import BroadcastReceipts

    now = [0]
    ledger = BroadcastReceipts(clock=lambda: now[0])
    key = object()
    ledger.start('a', {'phone': key, 'offline': None})
    assert ledger.report('a') == {'phone': 'pending', 'offline': 'unknown'}
    now[0] = 45
    ledger.finish('a', 'phone', key, 'played')
    assert ledger.report('a')['phone'] == 'unknown'
    for i in range(256):
        ledger.start(str(i), {})
    assert ledger.report('a') is None


def test_only_explicit_emergency_override_passes_broadcast_mute(env):
    with connection(env) as ws:
        sync(ws, type='broadcast_preferences', muted=True)
        headers = admin(env)[1]
        data = {'category': 'emergency_alert', 'message': '模拟演练', 'override_dnd': 'false'}
        assert not env.client.post(URL, headers=headers, json=data).json()['delivered_ws_body_ids']
        data['override_dnd'] = True
        assert env.client.post(URL, headers=headers, json=data).json()['delivered_ws_body_ids']
        assert ws.receive_json()['override_dnd'] is True
