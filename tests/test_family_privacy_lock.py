"""The everyday path is not a permanent grant to private data."""
from server import app as api
from tests.test_daily_readonly_role_workflows import admin, collect, connection, env, text_turn  # noqa: F401


def test_daily_default_does_not_expose_raw_history(env):
    assert api.ParentControls().family_daily_mode
    with connection(env) as ws:
        assert any(e.get('decision') == 'status_snapshot' for e in text_turn(ws, '家里有哪些设备'))
        assert env.client.get('/api/household/history?member_id=dad').status_code == 403
        assert not next(iter(env.rt.sessions.values())).authorized()


def lock(ws):
    ws.send_json({'type': 'lock_member', 'member_id': 'dad'})
    msg = collect(ws, ('personal_access',))[-1]
    assert msg['privacy_locked'] and not msg['enabled']


def test_member_lock_survives_reconnect_and_requires_explicit_resume(env):
    old, _ = admin(env)
    with connection(env) as ws:
        lock(ws)
    assert env.rt.verify_advanced_token(old) is None
    token, _ = admin(env)
    with connection(env) as ws:
        assert any(e.get('public_mode') is True for e in text_turn(ws, '家里有哪些设备'))
        assert env.client.post('/api/household/members/dad/ai_prefs', json={}).status_code == 403
        for credential, resume, expected in [('', True, True), (token, False, True), (token, True, False)]:
            ws.send_json({'type': 'unlock_member', 'member_id': 'dad', 'advanced_token': credential,
                          'resume_daily': resume})
            msg = collect(ws, ('personal_access',))[-1]
            assert msg['privacy_locked'] is expected
            assert msg['enabled'] is bool(credential)
    env.inventory.assert_not_awaited()
    with connection(env) as ws:
        assert any(e.get('decision') == 'status_snapshot' for e in text_turn(ws, '家里有哪些设备'))


def test_lock_revokes_other_socket_and_grant_not_other_members(env):
    token, _ = admin(env)
    with env.client, connection(env) as first, connection(env, kind='pad') as other:
        other.send_json({'type': 'unlock_member', 'member_id': 'dad', 'advanced_token': token})
        grant = collect(other, ('personal_access',))[-1]['history_token']
        headers = {'X-Member-Token': grant}
        assert env.client.get('/api/household/history?member_id=dad', headers=headers).status_code == 200
        lock(first)
        assert env.client.get('/api/household/history?member_id=dad', headers=headers).status_code == 403
        assert collect(other, ('personal_access',))[-1]['privacy_locked']
        assert any(e.get('public_mode') is True for e in text_turn(other, '家里有哪些设备'))
        with connection(env, member='child') as child:
            assert any(e.get('decision') == 'status_snapshot' for e in text_turn(child, '家里有哪些设备'))
