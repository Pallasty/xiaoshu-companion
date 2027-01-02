"""Build and exercise the B43-A pair with existing restricted readers. Not an installer."""
from contextlib import closing, ExitStack
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess as sp
import sys
import tempfile
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import verify_companion_candidate as c
from scripts.companion_unit_rehearsal import MANIFEST


# The pre-B39 version already contains the bounded clients and revocation plumbing.
BRIDGE = c.PARENT


def use_progress_client(code):
    return c.once(code, b'from .task_broker import HeartbeatClient, TaskClient, member_call',
                  b'from .task_broker import HeartbeatClient, member_call\n'
                  b'from .progress_client import ProgressClient as TaskClient')


def adapter(server, ref):
    # Keep the B43-A closed route and the B39–41 or pre-B39 conversation, respectively.
    app = c.blob(ref, 'server/app.py')
    start = b'@app.get("/api/parent/node_tasks")'
    end = b'@app.get("/api/household/history")'
    app = c.once(app, c.section(app, start, end), c.section(server, start, end))
    app = c.once(app, b'from .parent_workspace import query_node_tasks\n', b'')
    app = c.once(app, b'self.freehand_sessions = FreehandSessions.configured()', b'''self.freehand_sessions = TaskClient()
        if self.freehand_sessions.heartbeat_only:
            raise RuntimeError('task reader required')
''')
    app = c.once(app, b'node_directory.check_windows_boundary()\nRUNTIME = CompanionRuntime()', b'''def _require_views():
    import os
    from . import presence_view
    if ('XIAOSHU_ROUTER_RECEIPT' not in os.environ or any(k in os.environ for k in (
            'XIAOSHU_ROUTER_SSH', 'SSH_AUTH_SOCK', 'XIAOSHU_ROUTER_REHEARSAL_VIEW',
            'XIAOSHU_HEARTBEAT_VIEW', 'XIAOSHU_WINDOWS_NODE', 'XIAOSHU_WINDOWS_BINDING'))):
        raise RuntimeError('restricted readers required')
    presence_view.mounted()


_require_views()
RUNTIME = CompanionRuntime()''')
    app = c.once(app, b'    node_directory.check_windows_boundary()', b'    _require_views()')
    app = c.once(app, b"    if allow_presence:\n        await node_directory.recheck_windows(entries if scope == 'nodes' else nodes)\n", b'')
    # A scoped read can fail for one login while another device can still read.
    # Do not interpret that as the member cancelling their shared selection.
    old = """                            fh.focus.clear(mid)
                            reply_text = '原会话已不可用，请在 Freehand 窗口重新选择。'"""
    retry = """                            reply_text = '这次查询暂时不可用，已保留关注。恢复查看权限后，可以再问“我关注的任务怎么样了？”'"""
    app = c.once(app, old.encode(), retry.encode())
    app = c.once(app, b'fh.session_info, ref.sid', b'fh.focus_info, ref')
    return use_progress_client(app)


def common():
    # No new submission/rehearsal API. Reuse the original router confirmation routes.
    parent = 'server/parent_operations.py'
    ops = c.blob(BRIDGE, parent)
    ops = c.once(ops, c.section(ops, b"    @router.get('/freehand/heartbeat/binding')",
                               b"    @router.get('/freehand/sessions')"), b'')
    old = c.blob(c.BASE, parent)
    ops = ops[:ops.index(b'    def rehearsal_action(')] + old[old.index(b'    def reboot_action('):]
    nodes = c.blob(c.BASE, 'server/node_directory.py')
    nodes = c.once(nodes, c.section(nodes, b'def _presence(', b'async def _observe('), b'''def _presence(node: str, *, now: int) -> str:
    from . import presence_view
    try:
        return presence_view.read(node, now)
    except (ValueError, OSError, RuntimeError, KeyError):
        return 'AB heartbeat unavailable'


''')
    files = {f'server/{key}.py': c.blob(BRIDGE, f'server/{key}.py') for key in (
        'task_broker', 'internet_router', 'router_executor', 'router_receipt', 'presence_view')}
    files['server/progress_client.py'] = (c.ROOT/'server/progress_client.py').read_bytes()
    ops = use_progress_client(ops)
    ops = c.once(ops, b"'heartbeat_only': client.heartbeat_only}",
                 b"'heartbeat_only': client.heartbeat_only, 'selection': client.selection(owner)}")
    return files | {parent: ops, 'server/node_directory.py': nodes}


def build_pair():
    upgrade, guard = c.closed_pair()
    manifest = dict(base=c.BASE, parent=c.PARENT, donor=c.DONOR, sha256=c.digests(upgrade),
                    fallback_sha256=c.digests(guard), production='HOLD', aggregate='retired-both-sides')
    if hashlib.sha256((json.dumps(manifest, sort_keys=True, indent=2) + '\n').encode()).hexdigest() != MANIFEST:
        raise ValueError('B43-A drift')
    for files, ref in ((upgrade, c.DONOR), (guard, BRIDGE)):
        files.update(common())
        files['server/app.py'] = adapter(files['server/app.py'], ref)
    name = 'server/compute_center.py'
    center = upgrade[name]
    center = c.once(center, b'from . import node_directory as nodes',
                    b'from . import node_directory as nodes\nfrom .task_broker import member_call')
    upgrade[name] = c.once(center, b'asyncio.to_thread(fh.session_info, ref.sid)',
                           b'member_call(runtime, grant, fh.focus_info, ref)')
    # Only the upgrade receives sharing UI. Keep the protected app untouched.
    upgrade['server/task_focus.py'] = (c.ROOT/'server/task_focus.py').read_bytes()
    app = 'server/app.py'
    # Move the task decision, conversation and diagnostics together, only on the upgrade.
    current = (c.ROOT/app).read_bytes()
    end = b'app.include_router(build_operations('
    upgrade[app] = c.once(upgrade[app], c.section(upgrade[app], b'def _can_access_freehand(member)', end),
                          c.section(current, b'def _freehand_denial(member)', end))
    start = b'        # Keep desktop session information out of ordinary model prompts'
    end = b'        if not frames and incomplete_utterance(child_text):'
    section = c.once(c.section(current, start, end), b'fh.session_info, ref.sid', b'fh.focus_info, ref')
    upgrade[app] = c.once(upgrade[app], c.section(upgrade[app], start, end), section)
    start = b'        if audio_bytes is not None or identity_restricted:'
    end = b'            try:\n                diag.update('
    upgrade[app] = c.once(upgrade[app], c.section(upgrade[app], start, end),
                          c.section(current, b"        if 'focus_result' in diag:", end))
    upgrade['server/progress_share.py'] = (c.ROOT/'server/progress_share.py').read_bytes()
    ops = 'server/parent_operations.py'
    upgrade[ops] = c.once(upgrade[ops], b'            fh.focus.clear(member)',
                          b"            fh.focus.end(member, 'cancelled')")
    upgrade[ops] = c.once(upgrade[ops], b'    return router', b'''    from .progress_share import register_share
    register_share(router, runtime, authorize)
    return router''')
    home = 'web/home-operations.js'
    upgrade[home] = c.once(c.blob(c.BASE, home),
        '30 分钟内，在另一台个人设备独立解锁后问“刚才那个任务怎么样了？”'.encode(),
        '已关注 30 分钟。点“分享进度到手机”，确认后手机最多查看 5 分钟。'.encode())
    js = 'web/app.js'
    controls = (c.ROOT/home).read_bytes()
    block = c.section(controls, b'  // B52 focus controls:', b'    closePanel();')
    upgrade[home] = c.once(upgrade[home], b'  function clear() {\n', block)
    upgrade[home] = c.once(upgrade[home], b'function setupHomeOperations(getGrant)',
                           b'function setupHomeOperations(getGrant, askStatus, desktop)')
    upgrade['web/role-workflows.js'] = (c.ROOT/'web/role-workflows.js').read_bytes()
    page = (c.ROOT/js).read_bytes()
    for start, end in ((b'  const closeOperations =', b'  const resumeDaily ='),
                       (b'          const statusCard = compute', b'          if (statusCard &&'),
                       (b'            : statusCard ?', '`路由='.encode())):
        new_start = {b'          const statusCard = compute': b'          const focusNotice =',
                     b'            : statusCard ?': b'            : focusNotice ?'}.get(start, start)
        upgrade[js] = c.once(upgrade[js], c.section(upgrade[js], start, end), c.section(page, new_start, end))
    hook = b'  let advancedUnlockToken = "";'
    upgrade[js] = c.once(upgrade[js], hook, hook + '''
  const resetShare = setupProgressShare(() => advancedUnlockToken, clearStatusReply, detectSatelliteKind, () => {
    if (!advancedUnlockToken || ws?.readyState !== WebSocket.OPEN || recording || startingRecording) return false;
    parentDrawer.classList.add('hidden');
    triggerQuestionTurn('我关注的任务怎么样了？');
    return true;
  });
  const resetHandoff = setupCurrentHandoff(() => advancedUnlockToken, detectSatelliteKind);'''.encode())
    upgrade[js] = c.once(upgrade[js], b'    advancedUnlockToken = "";', b'    resetShare(); resetHandoff();\n    advancedUnlockToken = "";')
    upgrade[js] += b'\n' + (c.ROOT/'web/progress-share.js').read_bytes()
    upgrade[js] += b'\n' + (c.ROOT/'web/current-handoff.js').read_bytes()
    upgrade['web/styles.css'] += b'\n' + (c.ROOT/'web/progress-share.css').read_bytes()
    return upgrade, guard


def exchange(proc, data, expected):
    from scripts.verify_router_boundary import line
    proc.stdin.write(json.dumps(data)+'\n')
    proc.stdin.flush()
    assert line(proc) == expected


def invoke(tree, state, root, phase, *, elapsed=False, snapshot=None, live_reader=None):
    from scripts.verify_router_boundary import line
    from scripts.verify_task_boundary import SID, seed
    from server import presence_view, router_receipt
    source, presence, receipt = root/'source', root/'projection', root/'receipt'
    for folder in (source, source/'view', presence, presence/'view', receipt):
        folder.mkdir(mode=0o700)
    seed(source)
    with closing(sqlite3.connect(source/'tasks.db')) as db, db:
        db.execute("INSERT INTO agent_presence VALUES ('win','only-win','/demo',?)",(presence_view.wall(),))
    registry = root/'registry.json'
    registry.write_text(json.dumps({'windows':{'host':'fixture','ab_node':'only-win'}}))
    registry.chmod(0o600)
    presence_view.publish(presence, source/'tasks.db', registry)
    router_receipt.write(receipt/router_receipt.NAME, dict(reachable=True, uptime_s=1234, default_route=True))
    cmd = c.sandbox(tree, root/'empty', 'broker')
    live = phase == 'live'
    if phase in ('codex', 'work', 'live'):
        staging = root/phase
        (staging/'view').mkdir(parents=True)
        staging.chmod(0o700)
        cmd[-2:-2] = ['--ro-bind', staging, '/source', '--bind', source/'view', '/source/view']
        probe = 'codex_progress_probe.py.in'
        if live:
            probe = 'freehand_live_probe.py.in'
        elif phase == 'work':
            from scripts.freehand_progress import checked
            if snapshot is None:
                snapshot = {'activity': 'running', 'updated': 1780000000}
            signal = root/'signal.json'
            signal.touch(mode=0o600)
            signal.write_text(json.dumps(checked(snapshot)))
            cmd[-2:-2] = ['--ro-bind', signal, '/run/signal.json']
            probe = 'freehand_signal_probe.py.in'
        cmd.extend(['-c', (c.ROOT/'tests'/probe).read_text()])
    elif phase == 'paired':
        # Only the explicitly selected synthetic session, not its siblings, home or DB.
        staging = root/'single'
        for folder in (staging, staging/'view', staging/'sessions', staging/'sessions'/SID):
            folder.mkdir(mode=0o700)
        cmd[-2:-2] = ['--ro-bind',staging,'/source',
                      '--ro-bind',source/'sessions'/SID,'/source/sessions/'+SID,
                      '--bind',source/'view','/source/view','--setenv','PYTHONUNBUFFERED','1']
        mode = '--paired'
    else:
        cmd[-2:-2] = ['--ro-bind', source, '/source', '--bind', source/'view', '/source/view',
                      '--setenv','PYTHONUNBUFFERED','1']
        mode = '--progress-share' if phase in ('share', 'desktop', 'handoff', 'upgrade') else '--progress-window'
    if phase not in ('codex', 'work', 'live'):
        cmd.extend(['-m','scripts.task_broker','/source','--project','/demo',mode])
    reader = c.sandbox(tree, state, phase)
    if phase in ('work', 'live'):
        reader[-2:-2] = ['--setenv', 'TZ', 'America/Los_Angeles']
    for folder, view in ((source/'view','/run/tasks'),(presence/'view','/run/presence'),
                         (receipt,'/run/receipt'),(registry,'/run/registry.json')):
        reader[-2:-2] = ['--ro-bind',folder,view]
    for key, value in {'TEST_ELAPSED':str(int(elapsed)), 'TASK_VIEW':'/run/tasks','PRESENCE_VIEW':'/run/presence',
                       'ROUTER_RECEIPT':'/run/receipt/'+router_receipt.NAME,
                       'NODE_REGISTRY':'/run/registry.json','RUNTIME_DIR':'/fixture',
                       'HOUSEHOLD_DB':'/fixture/demo.db','AB_DB':'/fixture/family/state.db',
                       'AB_CLI_BIN':'/bin/false','DEFAULT_MEMBER_ID':'dad'}.items():
        reader[-2:-2] = ['--setenv','XIAOSHU_'+key,value]
    reader.extend(['-c', (c.ROOT/'scripts/companion_reader.py.in').read_text()])
    def start(args):
        return sp.Popen(['/usr/bin/systemd-run','--user','--quiet','--wait','--pipe','--collect',
                         '-p','NoNewPrivileges=yes','-p','Restart=no','-p','RuntimeMaxSec=185' if elapsed else 'RuntimeMaxSec=50',
                         '-p','UnsetEnvironment=SSH_AUTH_SOCK','--',*args], text=True,stdin=sp.PIPE,stdout=sp.PIPE)
    with ExitStack() as stack:
        observations = None
        if live:
            from scripts.signal_channel import provide
            from scripts.freehand_progress import SelectedSignal, checked
            observations = []
            if live_reader is None:
                # A synthetic journal changes only for the second phone question.
                folder = source/'sessions'/SID
                (folder/'.state').mkdir(exist_ok=True)
                (folder/'.state/session.lock').touch()
                journal = folder/'log/journal.jsonl'
                sample = SelectedSignal(folder)
                def live_reader():
                    stamp = 1780000060 if len(observations) == 2 else 1780000000
                    os.utime(journal, (stamp, stamp))
                    return sample()
            def read():
                current = checked(live_reader())
                observations.append(current)
                return current
            peer = stack.enter_context(provide(read, limit=3))
            # Only the anonymous endpoint survives into the isolated broker.
            fd = peer.fileno()
            cmd.append(str(fd))
            process = sp.Popen(cmd, pass_fds=(fd,), stdin=sp.PIPE, stdout=sp.PIPE, text=True)
        else:
            process = start(cmd)
        broker = stack.enter_context(process)
        try:
            alias = line(broker) if phase in ('codex', 'work', 'live') else None
            assert line(broker) == 'ready'
            if phase in ('share','desktop','handoff','paired','codex','work','live'):
                from scripts.companion_share_browser import mobile
                mobile(reader, broker, root, source, native=phase != 'share', elapsed=elapsed,
                       handoff=phase in ('handoff', 'paired'), paired=phase in ('paired', 'codex', 'work', 'live'),
                       alias=alias, snapshot=snapshot, observations=observations)
            else:
                with start(reader) as web:
                    try:
                        ref = line(web)
                        assert len(ref) == 64 and ref.isalnum()
                        exchange(broker,dict(op='approve',member='dad',project='/demo',sid=SID,
                                             ttl=40,rights=['sessions','history'],reference=ref),'approved')
                        web.stdin.write('approved\n'); web.stdin.flush()
                        reply = line(web)
                        journal = source/'sessions'/SID/'log'/'journal.jsonl'
                        # Only the synthetic fixture changes, never an external session.
                        stamp = int(journal.stat().st_mtime) + 1
                        os.utime(journal, (stamp, stamp))
                        if phase == 'upgrade':
                            from scripts.companion_share_browser import synthetic_confirmation
                            def control(data):
                                broker.stdin.write(json.dumps(data)+'\n')
                                broker.stdin.flush()
                                return line(broker)
                            synthetic_confirmation(control, reply)
                        else:
                            phone_ref, selection = reply.split()
                            assert len(phone_ref) == 64 and phone_ref.isalnum() and phone_ref != ref
                            exchange(broker, dict(op='watch', member='dad', project='/demo', sid=SID,
                                                  seconds=180, selection=selection, reference=phone_ref), 'watching')
                        web.stdin.write('phone-approved\n'); web.stdin.flush()
                        if elapsed:
                            assert line(web) == 'waiting'
                            start_wait = time.monotonic()
                            # Maintain only the control link. No grant renewal, no task polling.
                            for _ in range(13):
                                time.sleep(10)
                                exchange(broker, {'op': 'pulse'}, 'alive')
                            assert time.monotonic() - start_wait >= 130
                            os.utime(journal, None)
                            web.stdin.write('changed\n'); web.stdin.flush()
                        assert line(web) == 'withdraw-phone'
                        if phase != 'upgrade':
                            exchange(broker,dict(op='revoke',reference=phone_ref),'revoked')
                        web.stdin.write('phone-revoked\n'); web.stdin.flush()
                        assert line(web) == 'withdraw'
                        exchange(broker,dict(op='revoke',reference=ref),'revoked')
                        web.stdin.write('revoked\n'); web.stdin.flush()
                        assert web.wait(timeout=16)==0
                    finally:
                        if web.poll() is None:
                            web.terminate()
            broker.stdin.close()
            assert broker.wait(timeout=8)==0
        finally:
            if broker.poll() is None:
                broker.terminate()
    assert not any((source/'view').iterdir())
    if phase in ('share','desktop','handoff','paired','codex','work','live'):
        return
    if elapsed:
        print('PASS 130s elapsed: desktop expired, independent phone saw later change', flush=True)
    print('PASS',phase,'desktop focus, phone progress only, separate revocation, router receipt, single heartbeat, closed aggregate',flush=True)


def main(*, live_reader=None):
    if (sys.argv[1:] not in ([], ['--elapsed'], ['--share'], ['--desktop'], ['--desktop', '--elapsed'], ['--handoff'], ['--handoff', '--elapsed'], ['--paired'], ['--paired', '--elapsed'], ['--codex'], ['--work'], ['--live']) or os.geteuid()==0 or sys.prefix==sys.base_prefix or not sys.flags.isolated
            or not sys.dont_write_bytecode or not __debug__):
        raise SystemExit('Use the non-root project venv with -IB')
    upgrade, guard = build_pair()
    support = {'scripts/'+name: (c.ROOT/'scripts'/name).read_bytes()
               for name in ('task_broker.py', 'progress_window.py', 'progress_share.py', 'paired_progress.py',
                            'task_grants.py', 'codex_progress.py', 'freehand_progress.py', 'signal_channel.py')}
    support['scripts/task_receipts.py'] = c.blob(BRIDGE, 'scripts/task_receipts.py')
    pair = {'broker': c.digests(support), 'upgrade': c.digests(upgrade), 'guard': c.digests(guard)}
    pair['desktop'] = c.digests({'scripts/desktop_companion.py': (c.ROOT/'scripts/desktop_companion.py').read_bytes()})
    pair['adapter'] = c.digests({'scripts/freehand_current.js': (c.ROOT/'scripts/freehand_current.js').read_bytes()})
    print('pair SHA256:', hashlib.sha256(json.dumps(pair, sort_keys=True).encode()).hexdigest(), flush=True)
    with tempfile.TemporaryDirectory(prefix='xs-readers-',dir='/tmp') as tmp:
        base = Path(tmp)
        state = base/'family'
        state.mkdir(mode=0o700)
        trees = {}
        for label, files in [('guard',guard),('upgrade',upgrade)]:
            tree = base/('tree-'+label)
            c.prepare(tree)
            for name, content in files.items():
                (tree/name).write_bytes(content)
            (tree/'scripts').mkdir()
            for name, content in support.items():
                (tree/name).write_bytes(content)
            trees[label] = tree,c.manifest(tree)
        phases = ('share',) if '--share' in sys.argv else ('guard','upgrade','fallback')
        if '--desktop' in sys.argv:
            phases = ('desktop',)
        if '--handoff' in sys.argv:
            phases = ('handoff',)
        if '--paired' in sys.argv:
            phases = ('paired',)
        if '--codex' in sys.argv:
            phases = ('codex',)
        if '--work' in sys.argv:
            phases = ('work',)
        if '--live' in sys.argv:
            phases = ('live',)
        for phase in phases:
            tree, expected = trees['upgrade' if phase in ('upgrade', 'share', 'desktop', 'handoff', 'paired', 'codex', 'work', 'live') else 'guard']
            root = base/phase
            (root/'empty').mkdir(parents=True)
            assert c.manifest(tree)==expected
            invoke(tree, state, root, phase, elapsed=phase in ('upgrade', 'desktop', 'handoff', 'paired') and '--elapsed' in sys.argv,
                   live_reader=live_reader)
            assert c.manifest(tree)==expected
    print('HOLD: no real Freehand delivery or confirmed router control in this composition')


if __name__ == '__main__':
    main()
