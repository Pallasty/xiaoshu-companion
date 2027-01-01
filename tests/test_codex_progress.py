"""No external Codex service. Exercise the exact request and limited status reply."""
import time
import pytest

from scripts.codex_progress import CodexBroker, project_status
from scripts.desktop_companion import Assistant, Choice
from scripts.task_grants import Authority
from server.task_broker import credentials
from server import task_focus as focus


THREAD = '01900000-0000-7000-8000-000000000003'
PROJECT = '/synthetic'


def row(**overrides):
    return dict(id=THREAD, cwd=PROJECT, turns=[], updatedAt=123, name='PRIVATE', preview='PRIVATE',
                status={'type': 'idle'}, path='PRIVATE') | overrides


def reply(ticket, **fields):
    return {'id': ticket, 'result': {'thread': row(**fields)}}


@pytest.mark.parametrize('state,phrase', [
    ({'type': 'notLoaded'}, '无法确认它是否仍在运行'),
    ({'type': 'idle'}, '空闲'),
    ({'type': 'systemError'}, '系统错误'),
    ({'type': 'active', 'activeFlags': []}, '正在运行'),
    ({'type': 'active', 'activeFlags': ['waitingOnApproval']}, '正在等你确认'),
    ({'type': 'active', 'activeFlags': ['waitingOnUserInput']}, '正在等你回复'),
    ({'type': 'active', 'activeFlags': ['waitingOnUserInput','waitingOnApproval']}, '确认和回复'),
])
def test_only_bounded_status_reaches_answers(state, phrase):
    info = project_status(reply('a', status=state), 'a', THREAD, PROJECT)
    assert set(info) == {'activity', 'updated'}
    checkpoint = focus.Checkpoint('codex-' + 'a'*32, 120, 500)
    last = focus.LastAnswer(checkpoint, 122, time.monotonic())
    text, card = focus.answer('需要我确认吗？', checkpoint, info, last)
    assert phrase in text and '上次查询后有线程更新' in text
    assert all(secret not in str((text, card)) for secret in (THREAD, PROJECT, 'PRIVATE', checkpoint.sid))
    assert '还不能确认' in focus.answer('做完了吗？', checkpoint, info, last)[0]
    assert '没有可核对的测试结果' in focus.answer('测试通过了吗？', checkpoint, info, last)[0]


@pytest.mark.parametrize('bad', [
    reply('b'), reply('a', id='elsewhere'), reply('a', cwd='/other'), reply('a', turns=[{}]),
    reply('a', updatedAt=True), reply('a', updatedAt=10**14), reply('a', updatedAt=-3),
    reply('a', status={'type':'active'}), reply('a', status={'type':'completed'}),
    reply('a', status={'type':'active','activeFlags':['different']}),
    reply('a') | {'error': {'message':'PRIVATE'}}, reply('a') | {'method':'message'}, None,
])
def test_never_guess_on_mismatch_or_failure(bad):
    with pytest.raises(ValueError, match='unavailable|unexpected|unknown'):
        project_status(bad, 'a', THREAD, PROJECT)


def test_natural_followups_remain_about_the_selected_tool():
    codex = focus.Checkpoint('codex-' + '0'*32, 123, 500)
    other = focus.Checkpoint('20261227-111111-abcdef', 123, 500)
    for query in ('小舒，Codex 那项工作怎么样了？', '我关注的 Codex 任务还在跑吗？', 'Codex 需要我确认吗？'):
        assert focus.is_followup(query) and focus.source_matches(query, codex)
        assert not focus.source_matches(query, other)
    for query in ('需要我确认吗？', '在等我回复吗？', '卡住了吗？'):
        assert not focus.is_followup(query) and not focus.continues_answer(query, None)
        assert focus.continues_answer(query, focus.LastAnswer(codex, 123, time.monotonic()))
        assert not focus.continues_answer(query, focus.LastAnswer(codex, 123, time.monotonic()-121))
    assert not focus.source_matches('我关注的 Freehand 任务怎么样了？', codex)
    assert not focus.is_followup('Codex 帮我继续执行')
    assert '无法确认' in focus.answer('需要我确认吗？', other, {'activity':'running','updated':123}, None)[0]


def paired(root, rpc):
    (root/'view').mkdir()
    b = CodexBroker(root, member='dad', project=PROJECT, thread_id=THREAD, rpc=rpc)
    assert not Authority.valid_sid(b.alias)
    a = Assistant(b.control, 'dad', None, [Choice('Codex demo', PROJECT, b.alias)])
    desktop, phone = [credentials('dad', label, b.generation) for label in ('desktop','phone')]
    with pytest.raises(ValueError):
        b.control(dict(op='link_listen', member='mom', project=PROJECT, sid=b.alias))
    assert a.tick()['state'] == 'link'
    digits = b.dispatch(dict(desktop, op='link'))
    assert digits['digits'] == a.tick()['digits']
    a.decide(a.ticket, True)
    for op in ('sessions', 'history', 'suggest', 'turn/steer', 'thread/list', 'selected', 'thread/read'):
        with pytest.raises(ValueError):
            b.dispatch(dict(desktop, op=op))
    return a, b, desktop, phone


def test_timeout_is_not_retried_or_substituted(tmp_path):
    calls = []

    def rpc(packet, *, timeout):
        calls.append(packet)
        raise TimeoutError('PRIVATE')

    a, b, desk, _ = paired(tmp_path, rpc)
    assert not calls
    with pytest.raises(ValueError, match='task unavailable'):
        a.choose(0)
    with pytest.raises(ValueError):
        b.dispatch(dict(desk, op='selected'))
    assert len(calls) == 1


def test_selection_member_and_withdrawal_while_reading(tmp_path):
    calls = []
    withdraw = False

    def rpc(packet, *, timeout):
        assert timeout == 1 and packet['id'] not in calls
        calls.append(packet['id'])
        assert packet == dict(id=packet['id'], method='thread/read', params=dict(threadId=THREAD, includeTurns=False))
        if withdraw:
            assert b.dispatch(dict(phone, op='revoke')) == 'revoked'
        return reply(packet['id'])

    a, b, desk, phone = paired(tmp_path, rpc)
    with pytest.raises(ValueError):
        b.control(dict(op='desktop_pick', member='dad', project=PROJECT, sid='codex-'+'f'*32, reference=a.reference))
    assert not calls
    a.choose(0)
    assert b.dispatch(dict(desk, op='selected')) == {'id':b.alias, 'updated':123}
    request = dict(op='share', sid=b.alias, selection='e'*64)
    b.dispatch(dict(request, **desk, action='offer'))
    b.dispatch(dict(request, **phone, action='join'))
    query = dict(request, **phone, op='progress')
    with pytest.raises(ValueError):
        b.dispatch(query)
    assert len(calls) == 2
    a.tick()
    a.decide(a.ticket, True)
    for change in (dict(member='mom'), dict(selection='a'*64), dict(sid=THREAD), dict(op='history')):
        with pytest.raises(ValueError):
            b.dispatch(query | change)
    assert len(calls) == 3
    assert b.dispatch(query) == {'activity':'idle', 'updated':123}
    withdraw = True
    for _ in range(2):
        with pytest.raises(ValueError):
            b.dispatch(query)
    assert len(calls) == 5
