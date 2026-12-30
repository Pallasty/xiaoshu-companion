"""A narrow, local adapter for Freehand journals and its existing web daemon."""
from __future__ import annotations

import fcntl
import json
import os
import re
import stat
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from .task_focus import TaskFocus

_SID = re.compile(r'\d{8}-\d{6}-[a-f0-9]{6,32}')
_SECRET = re.compile(r'(?i)(?:bearer\s+\S+|(?:api[_-]?key|token|password|passcode|secret)["\']?\s*[:=]\s*\S+|sk-[\w-]{12,}|gh[pousr]_[\w-]{12,})')


def _text(value: object) -> str:
    if not isinstance(value, str):
        return ''
    value = value.strip()
    if value.startswith('<context>'):
        value = value.partition('</context>')[2]
    if 'PRIVATE KEY-----' in value or '<context>' in value or '</context>' in value:
        return '[已隐藏敏感内容]'
    return _SECRET.sub('[已隐藏]', value.strip()[:32000])


def _metadata(path: Path) -> dict:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 65536:
        raise ValueError('invalid metadata')
    data = json.loads(path.read_text(encoding='utf8'))
    if not isinstance(data, dict):
        raise ValueError('invalid metadata')
    return data


def _activity(folder: Path) -> str:
    # Same shared, non-blocking probe as Freehand Controller.locked_elsewhere.
    try:
        lock = folder / '.state/session.lock'
        if not lock.is_file() or lock.is_symlink():
            return 'unknown'
        with lock.open('rb') as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return 'running'
        return 'idle'
    except OSError:
        return 'unknown'


class FreehandSessions:
    def __init__(self, home: Path, projects: set[str], *, allow_send: bool = False):
        self.focus = TaskFocus()
        self.home = home
        self.projects = projects
        self.allow_send = allow_send

    @classmethod
    def configured(cls):
        if 'XIAOSHU_TASK_VIEW' in os.environ:
            from .task_broker import TaskClient
            return TaskClient()
        home = Path(os.getenv('FREEHAND_HOME') or Path.home() / '.freehand')
        projects = os.getenv('XIAOSHU_FREEHAND_PROJECTS', '/Data/CascadeProjects/xiaoshu-companion:/Data/CascadeProjects/agent-bridge')
        return cls(home, {p for p in projects.split(os.pathsep) if p.startswith('/')},
                   allow_send=os.getenv('XIAOSHU_FREEHAND_SEND') == '1')

    def session_info(self, sid: str) -> dict:
        if not _SID.fullmatch(sid):
            raise ValueError('invalid id')
        folder = self.home / 'sessions' / sid
        journal = folder / 'log/journal.jsonl'
        if any(path.is_symlink() for path in (folder.parent, folder, folder / 'log', journal, folder / '.state')):
            raise ValueError('invalid path')
        info = _metadata(folder / 'session.json')
        if journal.lstat().st_nlink != 1:
            raise ValueError('invalid journal')
        project = info.get('project', info.get('cwd'))
        if (not isinstance(project, str) or project not in self.projects or info.get('id') != sid
                or info.get('archived') or info.get('interactive') is not True or not journal.is_file()):
            raise ValueError('not shared')
        return {'id': sid, 'project': Path(project).name, 'title': _text(info.get('title'))[:120] or sid,
                'activity': _activity(folder), 'updated': int(journal.stat().st_mtime)}

    def sessions(self) -> list[dict]:
        root = self.home / 'sessions'
        if not root.is_dir() or root.is_symlink():
            return []
        rows = []
        for folder in root.iterdir():
            try:
                rows.append(self.session_info(folder.name))
            except (OSError, ValueError):
                continue
        return sorted(rows, key=lambda row: row['updated'], reverse=True)[:60]

    def history(self, sid: str, before: int = 0) -> dict:
        row = self.session_info(sid)
        path = self.home / 'sessions' / sid / 'log/journal.jsonl'
        # Honor rewind boundaries, including those outside the visible page. Never
        # expose model input, command arguments/results, hidden context or reasoning.
        starts, messages = [], []
        with path.open('rb') as stream:
            if os.fstat(stream.fileno()).st_size > 64 * 1024 * 1024:
                raise ValueError('journal too large')
            for line in stream:
                if not line.endswith(b'\n'):
                    break  # concurrent append
                event = json.loads(line)
                if not isinstance(event, dict):
                    raise ValueError('invalid journal')
                kind = event.get('kind')
                if kind == 'rewind':
                    n = max(0, int(event.get('users') or 0))
                    if n < len(starts):
                        del messages[starts[n]:]
                        del starts[n:]
                if kind not in ('user', 'assistant') or event.get('context_only'):
                    continue
                if kind == 'user' and not event.get('queued'):
                    starts.append(len(messages))
                text = _text(event.get('text'))
                if text:
                    messages.append({'role': kind, 'text': text, 'ts': event.get('ts') if isinstance(event.get('ts'), (int, float)) else None})
        end = min(before, len(messages)) if before > 0 else len(messages)
        start = max(0, end - 60)
        return {**row, 'messages': messages[start:end], 'before': start, 'turns': len(starts)}

    def _daemon(self) -> tuple[str, str]:
        if not self.allow_send:
            raise ValueError('sending disabled')
        state = _metadata(self.home / 'web.json')
        url = urlsplit(str(state.get('url', '')))
        token = state.get('token')
        if (url.scheme != 'http' or url.hostname != '127.0.0.1' or not url.port or url.username is not None
                or not isinstance(token, str) or not token):
            raise ValueError('no local daemon')
        return f'http://127.0.0.1:{url.port}', token

    def can_send(self) -> bool:
        try:
            self._daemon()
            return True
        except (OSError, ValueError):
            return False

    async def send(self, sid: str, text: str) -> str:
        self.session_info(sid)
        base, token = self._daemon()
        async with httpx.AsyncClient(trust_env=False, follow_redirects=False, timeout=5) as client:
            response = await client.post(f'{base}/api/sessions/{sid}/message',
                                         headers={'Authorization': f'Bearer {token}'},
                                         json={'text': text, 'mode': 'queue'})
            if response.status_code in (400, 403, 404, 409):
                return 'rejected'
            if response.is_success:
                body = response.json()
                result = body.get('result') if isinstance(body, dict) else None
                if result in ('queued', 'started'):
                    return result
        return 'unknown'
