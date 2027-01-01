"""B45: real isolated local web app, two Chrome contexts, synthetic desktop confirmation."""
import json
import os
import socket
import subprocess as sp
from unittest.mock import patch

from scripts import progress_review
from scripts.verify_companion_candidate import ROOT
from scripts.verify_router_boundary import line
from scripts.verify_task_boundary import SID


def synthetic_confirmation(control, digits):
    assert len(digits) == 6 and digits.isdecimal()
    assert control({'op':'pulse'}) == 'alive'
    with patch.object(progress_review, 'confirm', side_effect=lambda m, d: (m, d) == ('dad', digits)) as local:
        assert progress_review.review_once(control) == 'shared'
        local.assert_called_once_with('dad', digits)


def mobile(reader, broker, root, source, *, native=False, elapsed=False, handoff=False, paired=False, alias=None, snapshot=None, observations=None):
    def control(packet):
        broker.stdin.write(json.dumps(packet)+'\n')
        broker.stdin.flush()
        return line(broker)

    reader[-1] = reader[-1].split('with TestClient(api.app)')[0] + '''
import uvicorn
sock = socket.socket(fileno=0)
uvicorn.Server(uvicorn.Config(api.app, lifespan='on', log_level='error')).run(sockets=[sock])
'''
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        listener.listen()
        url = f'http://127.0.0.1:{listener.getsockname()[1]}'
        app = sp.Popen(reader, stdin=listener)
    try:
        env = {'PATH':'/usr/bin:/bin', 'HOME':str(root), 'NODE_PATH':os.environ.get('NODE_PATH','')}
        mode = 'timed' if elapsed else 'native' if native else 'web'
        if observations is not None:
            assert alias.startswith('work-')
            mode = 'live'
        elif snapshot:
            assert alias.startswith('work-')
            mode = 'work'
        elif alias:
            mode = 'codex'
        elif handoff:
            mode = 'handoff-timed' if elapsed else 'handoff'
            if paired:
                mode = 'paired-timed' if elapsed else 'paired'
            if os.environ.get('XS_TEST_STATIC_WEB'):
                env['XS_TEST_STATIC_WEB'] = os.environ['XS_TEST_STATIC_WEB']
        with sp.Popen(['/usr/bin/node', ROOT/'tests/test_progress_share.cjs', url, mode], env=env,
                      text=True, stdin=sp.PIPE, stdout=sp.PIPE) as browser:
            try:
                ref = line(browser)
                assert ref == 'PAIR' if paired else len(ref) == 64 and ref.isalnum()
                if native:
                    from scripts.companion_native_probe import exercise
                    exercise(control, browser, source, ref, elapsed=elapsed, handoff=handoff, paired=paired, alias=alias)
                else:
                    assert control(dict(op='approve', member='dad', project='/demo', sid=SID,
                                        reference=ref, ttl=45, rights=['sessions','history'])) == 'approved'
                    browser.stdin.write('desktop\n'); browser.stdin.flush()
                    digits = line(browser)
                    synthetic_confirmation(control, digits)
                    journal = source/'sessions'/SID/'log'/'journal.jsonl'
                    stamp = int(journal.stat().st_mtime) + 1
                    os.utime(journal, (stamp, stamp))
                    browser.stdin.write('approved\n'); browser.stdin.flush()
                if snapshot or observations is not None:
                    # Compare the test household's local time, never a real device identifier.
                    from datetime import datetime
                    from zoneinfo import ZoneInfo
                    def display(item):
                        state = {'running':'会话运行中','idle':'会话空闲','unknown':'运行状态未确认'}[item['activity']]
                        stamp = datetime.fromtimestamp(item['updated'], ZoneInfo('America/Los_Angeles')).strftime('%m月%d日 %H:%M')
                        return state + '|' + stamp
                    actual = line(browser)
                    if observations is None:
                        assert actual == display(snapshot), 'unexpected phone projection'
                    else:
                        baseline, first, second = observations
                        changes = []
                        for before, after in ((baseline, first), (first, second)):
                            delta = after['updated'] - before['updated']
                            changes.append('有新记录' if delta > 0 else '未见新记录' if delta == 0 else '无法判断')
                        assert json.loads(actual) == [display(first), display(second), *changes], 'wrong live status'
                    browser.stdin.write('checked\n'); browser.stdin.flush()
                assert line(browser) == 'complete'
                assert browser.wait(timeout=10) == 0
            finally:
                if browser.poll() is None:
                    browser.terminate()
    finally:
        app.terminate()
        try:
            app.wait(timeout=6)
        except sp.TimeoutExpired:
            app.kill()
            app.wait()
    if observations is not None:
        print('PASS on-demand baseline + two separate phone queries, status, time and both changes matched')
    elif snapshot:
        print('PASS single Freehand snapshot, phone status and time match, natural follow-ups and stop')
    elif alias:
        print('PASS synthetic Codex thread/read, approval, input, idle without completion, withdrawal')
    if handoff and 'XS_TEST_STATIC_WEB' in env:
        print('PASS installed static Freehand JS + synthetic data + GTK + two Chrome contexts')
    print('PASS desktop offer, phone without native dialog, independent matched confirmation, progress and stop')
