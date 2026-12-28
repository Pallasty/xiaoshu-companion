"""No production entity names or network. Verify exact HA reads through the UI boundary."""
import json
from types import SimpleNamespace

import httpx
import pytest

from tests.test_daily_readonly_role_workflows import admin, connection, env, text_turn, voice_turn  # noqa: F401

PATH = '/api/parent/device-directory'
MAP = [dict(entity_id='light.a', room='study', name='主灯', aliases=['阅读灯']),
       dict(entity_id='light.b', room='kitchen', name='主灯'),
       dict(entity_id='fan.c', room='study', name='吊扇'),
       dict(entity_id='sensor.temp', room='study', name='室温', metric='temperature')]


def ask(ws, token, text):
    events = text_turn(ws, text, advanced_token=token)
    answer, = [e for e in events if e['type'] == 'assistant_text']
    assert answer['decision'] == 'ha_readonly'
    return answer['text']


def test_no_config_no_invention(env):
    with connection(env) as ws:
        assert '未接入' in ask(ws, admin(env)[0], '家里现在有哪些灯是开着的？')
    assert not env.calls
    env.control.assert_not_awaited()


@pytest.fixture
def ha(env, monkeypatch):
    from server.ha_readonly import ReadonlyHA
    fixture = SimpleNamespace(calls=[], states={'light.a':'on', 'light.b':'off', 'fan.c':'unavailable', 'sensor.temp':'21.5'})
    def read(req):
        assert req.method == 'GET' and req.headers['authorization'] == 'Bearer fake'
        entity = req.url.path.removeprefix('/api/states/')
        fixture.calls.append(entity)
        state = fixture.states[entity]
        if isinstance(state, BaseException):
            raise state
        if callable(state):
            return state()
        return httpx.Response(200, json={'entity_id':entity, 'state':state,
            'attributes':{'friendly_name':'private', 'unit_of_measurement':'°C', 'device_class':'temperature'}})
    reader = ReadonlyHA('http://127.0.0.1:8123', 'fake', MAP, transport=httpx.MockTransport(read))
    monkeypatch.setattr(env.rt, 'ha_readonly', reader)
    return fixture


def test_directory_read_is_private_and_deduplicated(env, ha):
    assert env.client.get(PATH).status_code == 403 and not ha.calls
    result = env.client.get(PATH, headers=admin(env)[1])
    assert result.status_code == 200
    entries = [r for r in result.json()['entries'] if r['source']=='HA REST · 只读']
    assert len(entries)==4 and len(set(ha.calls))==len(ha.calls)==4
    assert any('21.5' in r['status'] and '阅读灯' not in r['aliases'] for r in entries)
    assert '阅读灯' in result.text
    assert not any(s in result.text for s in ['light.a','private','Bearer','127.0.0.1'])
    ha.calls.clear()
    assert '阅读灯' not in env.client.get('/api/home/devices').text and not ha.calls


def test_specific_question_only_reads_selected_entity_and_never_dispatches(env, ha):
    with connection(env) as ws:
        token = admin(env)[0]
        assert '书房' in ask(ws, token, '主灯开着吗？') and not ha.calls
        assert '开启' in ask(ws, token, '书房的主灯开着吗？')
        ha.states['light.a'] = 'off'
        assert '关闭' in ask(ws, token, '阅读灯现在是什么状态？')
    assert ha.calls == ['light.a', 'light.a'] and not env.calls and not env.store.list_turns(member_id='dad')
    env.control.assert_not_awaited()


def test_aggregate_distinguishes_no_response_from_off(env, ha):
    ha.states['light.b'] = httpx.ReadTimeout('private')
    with connection(env) as ws:
        token = admin(env)[0]
        answer = ask(ws, token, '小舒，家里现在有哪些灯是开着的？')
        assert '书房' in answer and '未确认' in answer and 'private' not in answer
        assert sorted(ha.calls) == ['light.a','light.b']
        answer = ask(ws, token, '哪些设备已经离线了？')
        assert '吊扇' in answer and '不可用' in answer and '未确认' in answer
        assert '21.5' in ask(ws, token, '书房温度是多少？')


def test_revocation_while_reading_and_restricted_voice(env, ha):
    with connection(env) as ws:
        token = admin(env)[0]
        assert '解锁' in ask(ws, '', '阅读灯开着吗')
        voice_turn(env,ws,'阅读灯开着吗',token=token)
        assert not ha.calls
        def revoke():
            env.rt.revoke_advanced_token(token)
            return httpx.Response(200,json=dict(entity_id='light.a',state='on'))
        ha.states['light.a'] = revoke
        answer = ask(ws, token, '阅读灯开着吗')
        assert '开启' not in answer and '解锁' in answer
    assert ha.calls == ['light.a']


@pytest.mark.parametrize('response',[httpx.Response(302,headers={'location':'https://example.org'}),
    httpx.Response(200,json={'entity_id':'light.other','state':'on'}), httpx.Response(401),
    httpx.Response(200,json={'entity_id':'light.a','state':'private'}), httpx.Response(200,text='private')])
def test_no_redirect_no_guess_on_invalid_response(env,ha,response):
    ha.states['light.a'] = lambda: response
    with connection(env) as ws:
        assert '未确认' in ask(ws,admin(env)[0],'阅读灯开着吗')
    assert ha.calls == ['light.a']


@pytest.mark.parametrize('url,rows', [('https://example.org',MAP),('http://192.168.1.5',MAP),
    ('https://127.0.0.1/?bad',MAP), ('https://127.0.0.1',[dict(MAP[0],entity_id='lock.front')]),
    ('https://127.0.0.1',[dict(MAP[0],entity_id='light.a/../b')]),('https://127.0.0.1',MAP+MAP),
    ('https://127.0.0.1',[dict(MAP[0],name='私人<标签>')])])
def test_fail_closed_on_invalid_config(url,rows):
    from server.ha_readonly import ReadonlyHA
    with pytest.raises(ValueError):
        ReadonlyHA(url, 'fake', rows)


def test_no_shared_terminal_or_child_access(env, ha):
    for options in ({'kind':'pad'}, {'member':'child'}):
        with connection(env, **options) as ws:
            assert '解锁' in ask(ws, admin(env)[0], '阅读灯开着吗')
    assert not ha.calls


def test_file_permissions_and_no_legacy_fallback(tmp_path, monkeypatch):
    from server.ha_readonly import ReadonlyHA
    monkeypatch.setenv('XIAOSHU_HA_URL','http://127.0.0.1:8123')
    monkeypatch.setenv('XIAOSHU_HA_TOKEN','fake')
    assert ReadonlyHA.configured().status == '未接入'
    conf = tmp_path / 'reader.json'
    conf.write_text(json.dumps(dict(url='http://127.0.0.1',token='fake',entities=MAP)))
    monkeypatch.setenv('XIAOSHU_HA_READ_CONFIG', str(conf))
    conf.chmod(0o644)
    assert ReadonlyHA.configured().status == '配置无效'
    conf.chmod(0o600)
    reader = ReadonlyHA.configured()
    assert reader.status == '已配置'
    for question in ['打开书房主灯', '把吊扇关了', '帮我检查主灯开着吗然后关掉']:
        assert reader.query(question) is None
    assert not reader.query('客厅的空调现在是什么状态？').entities


def test_bad_sensor_unit_and_no_sensitive_domain(env, ha):
    ha.states['sensor.temp'] = lambda: httpx.Response(200, json={
        'entity_id': 'sensor.temp', 'state': '85',
        'attributes': {'device_class': 'temperature', 'unit_of_measurement': '%'},
    })
    with connection(env) as ws:
        token = admin(env)[0]
        assert '未确认' in ask(ws, token, '书房的室温是多少度？')
        assert '未开放' in ask(ws, token, '客厅的空调现在是什么状态？')
    assert ha.calls == ['sensor.temp']
    env.control.assert_not_awaited()


def test_restricted_workflow_never_reads_entities(env, ha, monkeypatch):
    from server import app as api
    monkeypatch.setattr(api, 'load_role_workflow', lambda role: dict(workflow='conversation', tools=[]))
    token, headers = admin(env)
    assert env.client.get(PATH, headers=headers).status_code == 403
    with connection(env) as ws:
        assert '解锁' in ask(ws, token, '阅读灯开着吗')
    assert not ha.calls


def test_invalid_config_fails_closed_without_bringing_down_app(tmp_path, monkeypatch):
    from server.ha_readonly import ReadonlyHA
    path = tmp_path / 'broken.json'
    path.write_text('{')
    path.chmod(0o600)
    monkeypatch.setenv('XIAOSHU_HA_READ_CONFIG', str(path))
    assert ReadonlyHA.configured().status == '配置无效'
