"""Test-only headless Wayland desktop, distinct from the app and broker namespaces."""
import json
import os
import subprocess as sp
import time

from scripts.verify_companion_candidate import ROOT
from scripts.verify_router_boundary import line
from scripts.verify_task_boundary import SID


def exercise(control, browser, source, reference, *, elapsed=False, handoff=False, paired=False, alias=None):
    assert control({'op':'pulse'}) == 'alive'
    cmd = ['/usr/bin/bwrap','--die-with-parent','--new-session','--unshare-all','--clearenv',
           '--ro-bind','/usr','/usr','--ro-bind','/etc/fonts','/etc/fonts',
           '--symlink','usr/bin','/bin','--symlink','usr/lib','/lib','--symlink','usr/lib64','/lib64',
           '--dev','/dev','--proc','/proc','--tmpfs','/tmp','--dir','/run','--perms','0700','--dir','/run/gtk',
           '--ro-bind',ROOT/'scripts/desktop_companion.py','/app/desktop_companion.py',
           '--ro-bind',ROOT/'tests/desktop_companion_probe.py','/app/probe.py','--chdir','/app']
    for key, value in dict(HOME='/tmp', PATH='/usr/bin:/bin', LANG='C.UTF-8', NO_AT_BRIDGE='1',
                           GTK_USE_PORTAL='0', GSETTINGS_BACKEND='memory', XDG_RUNTIME_DIR='/run/gtk',
                           WLR_BACKENDS='headless', WLR_RENDERER='pixman', WLR_LIBINPUT_NO_DEVICES='1',
                           GDK_BACKEND='wayland').items():
        cmd.extend(['--setenv', key, value])
    cmd.extend(['--','/usr/bin/cage','--','/usr/bin/python3','-Bs','/app/probe.py'])
    if handoff:
        cmd.append('--handoff')
    if elapsed:
        cmd.append('--elapsed')
    with sp.Popen(cmd, text=True, stdin=sp.PIPE, stdout=sp.PIPE) as desktop:
        try:
            if alias:
                assert paired and not handoff and not elapsed and alias.startswith(('codex-', 'work-'))
                reference = alias
            desktop.stdin.write(reference+'\n'); desktop.stdin.flush()
            steps = []
            while True:
                request = json.loads(line(desktop))
                stage = request.get('test')
                if stage:
                    steps.append(stage)
                if stage == 'link':
                    assert paired
                    browser.stdin.write('link\n'); browser.stdin.flush()
                    response = 'ok'
                elif stage == 'match':
                    code = line(browser)
                    assert paired and len(code)==6 and code.isdecimal() and request['digits']==code
                    response = 'match'
                elif stage == 'listening':
                    browser.stdin.write('listening\n'); browser.stdin.flush()
                    response = 'ok'
                elif stage == 'selected':
                    browser.stdin.write('desktop\n'); browser.stdin.flush()
                    response = 'ok'
                elif stage == 'verify':
                    code = line(browser)
                    assert len(code) == 6 and code.isdecimal() and code == request['digits']
                    response = 'match'
                elif stage == 'confirmed':
                    if not alias:
                        journal = source/'sessions'/SID/'log'/'journal.jsonl'
                        stamp = int(journal.stat().st_mtime) + 1
                        os.utime(journal, (stamp, stamp))
                    browser.stdin.write('approved\n'); browser.stdin.flush()
                    response = 'ok'
                    since = time.monotonic()
                elif stage == 'later':
                    assert elapsed and time.monotonic() - since >= 130
                    assert line(browser) == 'waiting'
                    os.utime(journal, None)
                    browser.stdin.write('changed\n'); browser.stdin.flush()
                    assert line(browser) == 'updated'
                    response = 'stop'
                elif stage == 'stopped':
                    browser.stdin.write('stopped\n'); browser.stdin.flush()
                    response = 'ok'
                elif stage == 'done':
                    break
                else:
                    response = control(request)
                desktop.stdin.write(response+'\n'); desktop.stdin.flush()
            middle = ['later','stopped'] if elapsed else []
            assert desktop.wait(timeout=6) == 0 and steps == (['link','match'] if paired else []) + (['listening'] if handoff else []) + ['selected','verify','confirmed',*middle,'done']
            if paired:
                print('PASS native login paired from independent codes; no injected desktop reference')
            if handoff:
                print('PASS explicit current session handoff, native exact match and local approval')
            if elapsed:
                print('PASS 130s native control, later change, desktop GTK stop and phone check')
            print('PASS mapped GTK chooser and confirmation, matched phone, explicit click, observed end')
        finally:
            if desktop.poll() is None:
                desktop.terminate()
