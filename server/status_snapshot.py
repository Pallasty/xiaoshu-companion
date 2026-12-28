"""Bounded status summaries. Never quote arbitrary adapter or terminal strings."""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

from .device_directory import ROOMS, directory

# Match whole requests, not a keyword inside a diagnosis, command or specific device question.
_PREFIX = re.compile(
    r'^(?:你好)?(?:小舒|小树)?(?:我们|咱们)?(?:现在|先|当前)?(?:来)?(?:请)?(?:你能)?(?:帮我)?'
    r'(?:检查|查看|看看|看一下|查询|查查|查|列出|确认)?(?:一下)?(?:当前|现在)?(?:你能看见)?'
)
_HOME = re.compile(
    r'(?:家里|家中|我家|家庭)(?:的)?(?:现在)?(?:有哪些|有什么|有多少|有几台)?(?:你可见的|你能看到的|在线的|智能)?'
    r'设备(?:的)?(?:状态|清单|列表|目录|情况)?(?:怎么样|如何)?'
)
_ROUTER = re.compile(r'(?:家里|家庭|我家)?(?:的)?(?:Internet|互联网|上网|主)?路由器(?:的)?(?:状态|运行情况|在线吗|运行多久了|正常吗)?(?:怎么样|如何)?', re.I)


_AVR = re.compile(
    r'(?:家里|家庭|我家|客厅)?的?(?:安桥|Onkyo)?功放(?:现在|目前|当前)?的?'
    r'(?:状态|运行情况|在线吗|可达吗|是什么状态|开机了吗|开着吗|待机吗)?(?:怎么样|如何)?', re.I)
_ROOM = re.compile('(' + '|'.join(ROOMS.values()) + r')的?(?:现在)?(?:有哪些|有什么|有几台)?设备的?(?:列表|目录|清单|状态)?')


def _subjects(text: str) -> list[str]:
    clean = re.sub(r'[\s，,。？?！!]', '', text)
    return [clause if _SELF.fullmatch(clause) else _PREFIX.sub('', clause, count=1)
            for clause in re.split(r'以及|还有|另外|和|与|、', clean)]


_SELF = re.compile(
    r'(?:你|小舒|小树|助手)(?:自己)?(?:现在|当前|目前)?(?:的)?(?:最新的)?'
    r'(?:运行状态|状态|运行情况|正常吗|在线吗|运行得怎么样|工作正常吗)(?:怎么样|如何)?'
)


def requested_status(text: str) -> tuple[str, ...]:
    """Return at most two explicit checks. Unknown clauses stay on the existing path."""
    if len(text) > 80:
        return ()
    clauses = _subjects(text)
    if len(clauses) > 2:
        return ()
    requests = []
    for subject in clauses:
        if any(pattern.fullmatch(subject) for pattern in (_HOME, _ROUTER, _AVR, _ROOM)):
            requests.append('home_status')
        elif _SELF.fullmatch(subject):
            requests.append('assistant_status')
        else:
            return ()
    return tuple(dict.fromkeys(requests))


def _state(value: Any, yes: str, no: str) -> str:
    if value is True:
        return yes
    if value is False:
        return no
    return '未确认'


def _inventory(data: dict[str, Any], query: str) -> str:
    devices = data.get('devices')
    terminals = data.get('terminals')
    entries = directory(devices if isinstance(devices, dict) else {},
                        terminals if isinstance(terminals, list) else [])
    parts = []
    targets = set()
    subjects = _subjects(query)
    for subject in subjects:
        room = _ROOM.fullmatch(subject)
        if room:
            label = room[1]
            matches = [f"{r['count']} 台{r['name']}{r['status']}" for r in entries if label in r['rooms']]
            parts.append(label + ('：' + '、'.join(matches) if matches else '未查到已登记的设备'))
        elif _ROUTER.fullmatch(subject):
            targets.add('internet_router')
        elif _AVR.fullmatch(subject):
            targets.add('onkyo')
    overview = (not targets and not parts) or any(_HOME.fullmatch(s) for s in subjects)
    counts = Counter()
    for entry in entries:
        key = entry['key']
        if key in targets or (overview and key in {'internet_router', 'onkyo', 'home_assistant'}):
            if key not in targets and entry['status'] == '未接入':
                continue
            parts.append(entry['name'] + entry['status'])
        if overview and entry['kind'] == 'terminal':
            counts[entry['name']] += entry['count']
    if not parts:
        parts.append('暂时无法确认已接入的家电')
    if overview and isinstance(terminals, list):
        parts.append('小舒在线终端：' + '、'.join(f'{n} 台{label}' for label, n in counts.items())
                     if counts else '未确认有在线终端')
    return '；'.join(parts) + '。'


def summarize(name: str, data: dict[str, Any], *, query: str = '') -> str:
    if data.get('ok') is not True:
        subject = '家庭设备' if name == 'home_status' else '小舒运行'
        return f'暂时无法确认{subject}状态。'
    if name == 'home_status':
        return _inventory(data, query)
    return '，'.join((
        '本地模型' + _state(data.get('local_model_ok'), '正常', '暂不可用'),
        '记忆桥' + _state(data.get('agent_bridge_connected'), '已连接', '未连接'),
        '家庭记忆' + _state(data.get('family_memory_ready'), '就绪', '未就绪'),
    )) + '。'
