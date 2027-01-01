"""Bounded progress candidate. A selection is not a grant or an owner identity."""
import secrets
from weakref import WeakKeyDictionary

from .task_broker import TaskClient, call


class ProgressClient(TaskClient):
    def __init__(self):
        super().__init__()
        self.rehearsal = False
        self._selections = WeakKeyDictionary()

    def selection(self, member):
        # Called from the explicit binding route on the app thread. Even selecting
        # the same session twice creates a new checkpoint, hence a different key.
        ref = self.focus.get(member)
        if ref is None:
            return None
        return self._selections.setdefault(ref, secrets.token_hex(32))

    def focus_info(self, ref):
        result = call(self.path, 'progress', sid=ref.sid, selection=self._selections.get(ref))
        states = ('idle', 'running', 'unknown')
        if ref.sid.startswith('codex-'):
            states = ('idle', 'running', 'approval', 'input', 'waiting_both', 'unloaded', 'error')
        if (not isinstance(result, dict) or set(result) != {'activity', 'updated'}
                or result['activity'] not in states
                or type(result['updated']) is not int or result['updated'] < 0):
            raise ValueError('invalid progress')
        return result
