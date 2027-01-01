"""P4-B3: one explicit, ephemeral Freehand reference per member, never a grant."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass


@dataclass(frozen=True, eq=False)
class Checkpoint:
    sid: str
    updated: int
    expires: float


class TaskFocus:
    ttl = 30 * 60
    now = staticmethod(time.monotonic)

    def __init__(self):
        self._entries: dict[str, Checkpoint] = {}

    def set(self, member: str, info: dict) -> None:
        self._entries[member] = Checkpoint(info['id'], info['updated'], self.now() + self.ttl)

    def get(self, member: str) -> Checkpoint | None:
        current = self._entries.get(member)
        if current and self.now() >= current.expires:
            self.clear(member)
            return None
        return current

    def clear(self, member: str) -> None:
        self._entries.pop(member, None)

    def reset(self) -> None:
        self._entries.clear()


@dataclass(frozen=True)
class LastAnswer:
    # Local to one conversation. A new selection is a different object, even for the same SID.
    focus: Checkpoint
    updated: int
    at: float


def _compact(text: str) -> str:
    return re.sub(r'[\s，。？！,.?!、]', '', text)


_COMPLETION = r'(?:完成|做好|做完|跑完|结束|好)了(?:吗|没|没有)'
_PROGRESS = (r'怎么样了?|什么情况|有(?:新)?(?:进展|更新|消息|变化|结果)吗|做到哪(?:一步|儿)?了|'
             rf'到哪一步了|{_COMPLETION}|还有?在(?:运行|跑|做)吗|'
             r'(?:进展|进度|状态)(?:如何)?')


def is_followup(text: str) -> bool:
    if re.fullmatch(r'(?:小舒|小树)?那?我关注的任务呢', _compact(text)):
        return True
    match = re.fullmatch(
        r'(?:小舒|小树)?(?:请)?(?:帮我)?(?P<check>看看|查一下|检查一下|再查一下)?'
        r'(?:(?:刚才|刚刚|之前|上次|方才)(?:的)?(?:那[个项])?|(?:我)?(?:关注|跨端关注)的)'
        r'(?:Freehand|弗里汉德)?(?:任务|会话)(?:现在|目前|最新|的|现在的|的最新)?'
        rf'(?P<question>{_PROGRESS})?(?:呢|啊|呀)?', _compact(text), re.I)
    return bool(match and (match['check'] or match['question']))


def continues_answer(text: str, last: LastAnswer | None) -> bool:
    compact = _compact(text)
    # The card action must never fall through to an ordinary model or pick a new task.
    if compact == '再查这项任务的进度':
        return True
    return bool(last and time.monotonic() - last.at < 120 and re.fullmatch(
        rf'(?:小舒|小树)?(?:那|它)?(?:现在呢|再查一下|再看看|(?:现在)?(?:{_PROGRESS})(?:呢|啊|呀)?)', compact))


def answer(question: str, checkpoint: Checkpoint, info: dict, last: LastAnswer | None) -> tuple[str, dict]:
    state = {'running': '会话运行中', 'idle': '会话空闲', 'unknown': '运行状态未确认'}[info['activity']]
    updated = time.strftime('%m月%d日 %H:%M', time.localtime(info['updated']))
    baseline = last.updated if last else checkpoint.updated
    since = '上次查询后' if last else '自关注后'
    change = since + ('有新记录' if info['updated'] > baseline else '未见新记录')
    if info['updated'] < baseline:
        change = '记录时间比之前早，无法判断是否有更新'
    if re.search(_COMPLETION, _compact(question)):
        text = f'还不能确认是否做完了。{change}。'
    elif info['activity'] == 'idle':
        text = f'{change}。会话现在空闲，但不一定已经做完了。'
    else:
        text = f'{change}。{state}。'
    card = {'kind': 'task_focus', 'title': '我关注的任务',
            'points': [state, f'最近记录 · {updated}', '最终结果 · 尚未确认']}
    return text, card
