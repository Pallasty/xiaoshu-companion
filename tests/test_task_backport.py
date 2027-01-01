"""B36: test the isolated transform on public source bytes only."""
import pytest

from scripts import verify_task_backport as probe


def test_two_file_backport_preserves_legacy_dependencies():
    base = {path: probe.blob(probe.BASE, path) for path in probe.TARGETS}
    candidate = probe.backport(base)
    assert set(candidate) == {'server/app.py', 'web/app.js'}
    assert all(base[file] != candidate[file] for file in candidate)
    server = candidate['server/app.py']
    assert b'member_call(' not in server and b'from .task_broker' not in server
    assert b'if authorized() != owner:' in server and b"snap['checked_at']" in server
    assert server.split(probe.START)[0] == base['server/app.py'].split(probe.START)[0]
    assert server.split(probe.END)[1] == base['server/app.py'].split(probe.END)[1]
    web = candidate['web/app.js']
    assert b'routerRehearsal' not in web and b'heartbeatAge(' in web
    assert b'clearNodeTasks();' in web and b'nodeTasksList.innerHTML' not in web


@pytest.mark.parametrize('path', ['web/app.js', 'server/app.py'])
def test_drift_must_not_be_patched(path):
    source = {p: probe.blob(probe.BASE, p) for p in probe.TARGETS}
    source[path] += b'\n'
    with pytest.raises(ValueError):
        probe.backport(source)


def test_owner_candidate_replaces_only_summary_read_and_view():
    original = {p: probe.blob(probe.BASE, p) for p in probe.TARGETS}
    old = probe.backport(original)
    scoped = probe.owner_candidate(original)
    assert scoped.keys() == old.keys()
    server = scoped['server/app.py']
    assert server.startswith(old['server/app.py'].split(probe.START)[0])
    assert server.endswith(old['server/app.py'].split(probe.END)[1])
    assert b'query_node_tasks(' not in server.split(probe.START)[1].split(probe.END)[0]
    assert b'owner-v1' in server and b'owner-v1' in scoped['web/app.js']
    assert b'last_heartbeat_at' not in scoped['web/app.js'].split(b'async function refreshNodeTasks()')[1].split(b'async function saveAgentPolicy')[0]
