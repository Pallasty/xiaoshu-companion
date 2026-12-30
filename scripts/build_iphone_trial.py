"""Emit one self-contained synthetic trial on stdout. No server, configuration or live input."""
import base64
import hashlib
from pathlib import Path
import re
import sys

TRIAL = Path(__file__).resolve().with_name('iphone_trial')
WEB = TRIAL.parents[1] / 'web'


def integrity(text):
    digest = hashlib.sha256(text.encode()).digest()
    return "'sha256-" + base64.b64encode(digest).decode() + "'"


def build():
    source = (WEB / 'index.html').read_text(encoding='utf-8')
    dialogs = []
    for name in ('hbDialog', 'fhDialog'):
        matches = re.findall(rf'<dialog id="{name}"[^>]*>.*?</dialog>', source, re.S)
        if len(matches) != 1:
            raise ValueError(f'Expected one {name}')
        dialogs.append(matches[0])
    css = (WEB / 'home-operations.css').read_text() + '\n' + (TRIAL / 'trial.css').read_text()
    component = (WEB / 'home-operations.js').read_text()
    # Bind fetch lexically to the fixture, without touching global browser APIs.
    script = '(() => {\n"use strict";\nconst fetch = fixture;\n' + component + '\n' + (
        TRIAL / 'trial.js').read_text() + '\n})();'
    if '</script' in script.lower() or '</style' in css.lower():
        raise ValueError('Cannot inline source')
    policy = ("default-src 'none'; connect-src 'none'; base-uri 'none'; form-action 'none'; "
              f"style-src {integrity(css)}; script-src {integrity(script)}")
    shell = (TRIAL / 'trial.html').read_text()
    return shell.replace('@@POLICY@@', policy).replace('@@STYLE@@', css).replace(
        '@@DIALOGS@@', '\n'.join(dialogs)).replace('@@SCRIPT@@', script)


if __name__ == '__main__':
    if len(sys.argv) != 1:
        sys.exit('Usage: python3 -IB scripts/build_iphone_trial.py > trial.html')
    sys.stdout.buffer.write(build().encode('utf-8'))
