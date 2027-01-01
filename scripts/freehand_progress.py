"""A single explicitly selected Freehand work item. No title, list or message API."""
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import re
import secrets
import stat
import time

from scripts.paired_progress import PairedBroker
from scripts.task_grants import Authority
from server.freehand_sessions import _SID


class SelectedSignal:
    """Trusted source side only. The caller must already have authorized this exact folder."""
    def __init__(self, folder: Path):
        if not folder.is_absolute() or not _SID.fullmatch(folder.name):
            raise ValueError('one explicit session required')
        self.folder = folder
        self.identity = None

    def __call__(self):
        # Open directory handles without following links. Only stat the journal;
        # never open it, even to check whether it contains a record.
        with ExitStack() as stack:
            def opened(name, parent=None, *, directory=True):
                flags = os.O_NOFOLLOW | (os.O_DIRECTORY | os.O_PATH if directory else os.O_RDONLY | os.O_NONBLOCK)
                fd = os.open(name, flags, dir_fd=parent)
                stack.callback(os.close, fd)
                return fd

            if self.folder.resolve(strict=True) != self.folder:
                raise ValueError('unexpected path')
            root = opened(self.folder)
            log = opened('log', root)
            state = opened('.state', root)
            journal = os.stat('journal.jsonl', dir_fd=log, follow_symlinks=False)
            lock = opened('session.lock', state, directory=False)
            mutex = os.fstat(lock)
            if not all(stat.S_ISREG(s.st_mode) and s.st_nlink == 1 and s.st_uid == os.geteuid()
                       for s in (journal, mutex)):
                raise ValueError('invalid status files')
            current = tuple((s.st_dev, s.st_ino) for s in (os.fstat(root), journal, mutex))
            if self.identity is not None and self.identity != current:
                raise ValueError('source changed')
            self.identity = current
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                activity = 'running'
            else:
                fcntl.flock(lock, fcntl.LOCK_UN)
                activity = 'idle'
            return checked({'activity': activity, 'updated': int(journal.st_mtime)})


def checked(sample):
    if (not isinstance(sample, dict) or set(sample) != {'activity', 'updated'}
            or sample['activity'] not in ('running', 'idle', 'unknown')
            or type(sample['updated']) is not int or not 0 < sample['updated'] <= time.time() + 1):
        raise ValueError('invalid work signal')
    return {'activity': sample['activity'], 'updated': sample['updated']}


class SignalAuthority(Authority):
    @staticmethod
    def valid_sid(sid):
        return isinstance(sid, str) and re.fullmatch('work-[0-9a-f]{32}', sid)


class SignalBroker(PairedBroker):
    """The independent desktop supplies the authorized member and a pinned reader."""
    authority_type = SignalAuthority
    pick_operation = 'desktop_pick'

    def __init__(self, root, *, member, project, read, topic=None):
        super().__init__(root, {project})
        if (not isinstance(member, str) or not re.fullmatch('[A-Za-z0-9_-]{1,64}', member)
                or not callable(read) or topic not in (None, 'xiaoshu') or set(root.iterdir()) != {root/'view'}):
            raise ValueError('expected isolated view and one approved selection')
        self.alias = 'work-' + secrets.token_hex(16)
        self._owner, self._read, self._topic = member, read, topic
        self.sessions = None
        self._initial = None

    def control(self, data):
        if isinstance(data, dict) and data.get('op') == 'link_listen':
            if data.get('member') != self._owner or data.get('sid') != self.alias:
                raise ValueError('wrong desktop selection')
        return super().control(data)

    def _source(self, sid):
        if sid != self.alias:
            raise ValueError('selection changed')
        return self.generation, self.alias

    def _progress(self, project, sid):
        self._source(sid)
        if self.projects != (project,):
            raise ValueError('wrong project')
        return checked(self._read())

    def _baseline(self, project, sid):
        # Only the once-paired native choice reads the source during setup.
        # Reuse its timestamp for selection and invitation; never answer a query from it.
        with self.authority.lock:
            self._source(sid)
            if self.projects != (project,):
                raise ValueError('wrong project')
            if self._initial is None:
                self._initial = self._progress(project, sid)['updated']
            return {'updated': self._initial}

    def dispatch(self, packet):
        result = super().dispatch(packet)
        if packet['op'] == 'selected' and self._topic:
            return dict(result, topic=self._topic)
        return result
