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


def is_followup(text: str) -> bool:
    compact = re.sub(r'[\s，。？！,.?!、]', '', text)
    return bool(re.fullmatch(
        r'(?:小舒|小树)?(?:请)?(?:帮我)?(?:看看|查一下|检查一下|再查一下)?'
        r'(?:(?:刚才|之前|上次|方才)(?:的|那个|的那个)?|(?:我)?(?:关注|跨端关注)的)'
        r'(?:Freehand|弗里汉德)?(?:任务|会话)(?:现在|目前|最新|的|现在的|的最新)?'
        r'(?:怎么样了?|有进展吗|做到哪了|完成了吗|好了吗|进展如何|进度如何|状态如何|进度|状态|进展)(?:呢|啊|呀)?',
        compact, re.I))


def describe(checkpoint: Checkpoint, info: dict) -> str:
    state = {'running':'运行中', 'idle':'空闲，不能据此判断任务已完成', 'unknown':'状态未确认'}[info['activity']]
    updated = time.strftime('%m月%d日 %H:%M', time.localtime(info['updated']))
    change = '有新记录' if info['updated'] > checkpoint.updated else '未见新记录'
    if info['updated'] < checkpoint.updated:
        change = '记录时间有所回退，请核对历史'
    return f'关注的 Freehand 会话{state}。上次更新于 {updated}，自关注后{change}。'
