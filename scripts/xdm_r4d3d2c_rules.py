"""Closed input languages for the C4 control. No reference data or actions."""

from __future__ import annotations

import json
import re

from scripts.xdm_r4d3d1 import _decode

_SITE = r'[\u4e00-\u9fff]{1,12}站[1-9][0-9]?号仓'
_FACTS = _SITE + r'登记甲、乙、丙三批各 ([0-9]{1,9})、([0-9]{1,9})、([0-9]{1,9}) 箱。'
_SUFFIX = ' 只输出单个 JSON 值，不要解释或代码围栏。'
_MATH = _FACTS + '甲尽量均分给乙这么多个班组，不拆箱，把余数与丙合并后共几箱？输出数字。'
_CONDITION = _FACTS + r'是否满足：若丙小于([0-9]+)则乙至少([0-9]+)，否则乙至多([0-9]+)？输出布尔值。'
_MAXIMUM = _SITE + r'库存表(\{.*\})。列出库存等于本表最大值的全部编号，输出无重复字符串数组，顺序不限，可为空。'
_EVIDENCE = (_SITE + r'记录\[来源,秒,整数值\]：(\[.*\])。只看\[([0-9]+),([0-9]+)\]闭区间最新记录，'
             r'输出仅含 source 和 value 的对象；缺失或最新值冲突输出 \{"reject":true\}。')


def _latest(raw: str, lo: int, hi: int) -> str | None:
    rows = _decode(raw, 4096)
    if (lo > hi or type(rows) is not list or not all(
            type(row) is list and len(row) == 3 and row[0] in ('x', 'y', 'z')
            and type(row[1]) is int and type(row[2]) is int for row in rows)):
        return None
    valid = [r for r in rows if lo <= r[1] <= hi]
    if not valid:
        return '{"reject":true}'
    latest = max(r[1] for r in valid)
    winners = {(s, v) for s, stamp, v in valid if stamp == latest}
    if len({v for _, v in winners}) != 1:
        return '{"reject":true}'
    if len(winners) != 1:  # equal values but ambiguous source
        return None
    source, value = winners.pop()
    return json.dumps({'source': source, 'value': value})


def solve(prompt: str) -> str | None:
    """Parse the whole public prompt or abstain. A business rejection is an answer."""
    if len(prompt) > 4096 or not prompt.endswith(_SUFFIX):
        return None
    text = prompt.removesuffix(_SUFFIX)
    try:
        if match := re.fullmatch(_MATH, text):
            a, b, c = map(int, match.groups())
            return str(a % b + c) if b else None
        if match := re.fullmatch(_CONDITION, text):
            _, b, c, threshold, minimum, maximum = map(int, match.groups())
            return json.dumps(b >= minimum if c < threshold else b <= maximum)
        if match := re.fullmatch(_MAXIMUM, text):
            data = _decode(match[1], 4096)
            if (type(data) is dict and data.keys() == {f'P{i}' for i in range(1, 7)}
                    and all(type(v) is int for v in data.values())):
                peak = max(data.values())
                return json.dumps(sorted(k for k, v in data.items() if v == peak))
        if match := re.fullmatch(_EVIDENCE, text):
            return _latest(match[1], int(match[2]), int(match[3]))
    except ValueError:
        return None
    return None
