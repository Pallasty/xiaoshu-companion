"""Only synthetic lock files and timestamps. No local Freehand installation needed."""
import fcntl
import os
from pathlib import Path
import time

import pytest

from scripts.freehand_progress import SelectedSignal, SignalBroker, checked
from scripts.desktop_companion import Assistant, Choice
from server import task_focus as focus
from server.task_broker import credentials
from tests.test_daily_readonly_role_workflows import admin, connection, env  # noqa: F401
from tests.test_home_operations import local  # noqa: F401
from tests.test_task_continuity import ask, choose


@pytest.fixture
def folder(tmp_path):
    work = tmp_path/'20261227-111111-abcdef'
    (work/'log').mkdir(parents=True)
    (work/'.state').mkdir()
    (work/'log/journal.jsonl').write_text('NOT A STATUS FIELD')
    (work/'.state/session.lock').touch()
    return work


def test_only_lock_and_time(folder, monkeypatch):
    journal = folder/'log/journal.jsonl'
    stamp = int(time.time()) - 5
    os.utime(journal, (stamp, stamp))
    selected = SelectedSignal(folder)
    with (folder/'.state/session.lock').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        actual = os.open

        def limited(name, flags, **kwargs):
            assert name in (folder, 'log', '.state', 'session.lock')
            return actual(name, flags, **kwargs)

        with monkeypatch.context() as m:
            m.setattr(os, 'open', limited)
            m.setattr(Path, 'open', lambda *_a, **_k: pytest.fail('opened content'))
            assert selected() == {'activity':'running', 'updated':stamp}
    os.utime(journal, (stamp + 1, stamp + 1))
    assert selected() == {'activity':'idle', 'updated':stamp + 1}


@pytest.mark.parametrize('file', ['log/journal.jsonl', '.state/session.lock'])
@pytest.mark.parametrize('change', ['missing', 'replaced', 'link'])
def test_identity_pinned(folder, file, change):
    selected = SelectedSignal(folder)
    selected()
    target = folder/file
    previous = target.rename(folder/'old')
    if change == 'replaced':
        target.touch()
    if change == 'link':
        target.symlink_to(previous)
    with pytest.raises((ValueError, OSError)):
        selected()


@pytest.mark.parametrize('change', [dict(updated=True), dict(updated=10**12), dict(updated=-2),
                                    dict(title='PRIVATE'), dict(activity='done')])
def test_bounded_projection(change):
    with pytest.raises(ValueError):
        checked(dict(activity='idle', updated=123) | change)


def test_project_name_never_chooses_work(env, local, monkeypatch):
    choose(env, local)
    monkeypatch.setattr(local.fh, 'session_info', lambda *_: pytest.fail('wrong task queried'))
    monkeypatch.setattr(local.fh, 'sessions', lambda: pytest.fail('enumeration'))
    with connection(env) as ws:
        token = admin(env)[0]
        for text in ('小舒，我们正在开发的小舒项目怎么样了？', '小舒研发任务进度如何？', '小舒项目做完了吗？'):
            assert '没有查询其他任务' in ask(ws, token, text)
    assert not env.calls and not env.store.list_turns(member_id='dad')


def test_project_topic_not_derived_from_title_or_path():
    f = focus.TaskFocus()
    for sid in ('work-'+'b'*32, 'codex-'+'a'*32, '20261227-111111-abcdef'):
        f.set('dad', dict(id=sid, updated=123, title='小舒研发', project='xiaoshu'))
        assert not focus.source_matches('小舒项目怎么样了', f.get('dad'))
    assert not focus.is_followup('小舒项目继续执行')
    assert not focus.is_followup('需要我做什么吗？')
    assert not focus.continues_answer('需要我做什么吗？', None)


def test_explicit_selection_and_phone_withdrawal(tmp_path):
    (tmp_path/'view').mkdir()
    reads = []

    def read():
        reads.append(True)
        return {'updated': 100 + len(reads), 'activity': 'running'}

    b = SignalBroker(tmp_path, member='dad', project='/demo', read=read, topic='xiaoshu')
    a = Assistant(b.control, 'dad', None, [Choice('小舒研发', '/demo', b.alias)])
    desktop, phone = [credentials('dad', token, b.generation) for token in ('desk', 'phone')]
    with pytest.raises(ValueError):
        b.control(dict(op='link_listen', member='mom', project='/demo', sid=b.alias))
    a.tick()
    digits = b.dispatch(dict(desktop, op='link'))
    assert digits['digits'] == a.tick()['digits']
    a.decide(a.ticket, True)
    for op in ('suggest', 'sessions', 'history', 'selected', 'info'):
        with pytest.raises(ValueError):
            b.dispatch(dict(desktop, op=op))
    assert not reads
    a.choose(0)
    picked = b.dispatch(dict(desktop, op='selected'))
    assert picked == {'id': b.alias, 'topic': 'xiaoshu', 'updated': 101}
    f = focus.TaskFocus()
    f.set('dad', picked)
    ref = f.get('dad')
    assert focus.source_matches('小舒项目有新进展吗？', ref)
    request = dict(op='share', sid=b.alias, selection='b'*64)
    b.dispatch(dict(request, **desktop, action='offer'))
    b.dispatch(dict(request, **phone, action='join'))
    query = dict(request, **phone, op='progress')
    with pytest.raises(ValueError):
        b.dispatch(query)
    assert len(reads) == 1
    a.tick()
    a.decide(a.ticket, True)
    for change in [dict(member='mom'), dict(sid='work-'+'f'*32), dict(selection='c'*64), dict(topic='xiaoshu')]:
        with pytest.raises(ValueError):
            b.dispatch(query | change)
    assert len(reads) == 1
    text, card = focus.answer('小舒项目有新进展吗？', ref, b.dispatch(query), None)
    assert '有新记录' in text and card['title'] == '小舒研发 · 工作进度'
    assert b.dispatch(dict(request, **phone, action='stop')) == {'state':'stopped'}
    with pytest.raises(ValueError):
        b.dispatch(query)
    assert len(reads) == 2
