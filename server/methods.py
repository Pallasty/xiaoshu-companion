"""Learn an invertible numeric method, never execute model code or cache a user's problem."""

from __future__ import annotations

import asyncio
import json
import math
import re
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Callable

from . import learning
from .ab_bridge import FAMILY_SHARED_SCOPE, AgentBridgeAdapter
from .verified import KIND, PREFIX, Answer, _isolated_public_task, _record


@dataclass(frozen=True)
class Standard:
    source: str
    target: str
    anchors: tuple[tuple[int, str], tuple[int, str]]

    @property
    def key(self) -> str:
        return PREFIX + "affine_" + self.source + "_" + self.target


# Independent reference points. Two distinct inputs uniquely determine any affine map.
STANDARDS = (
    Standard("摄氏度", "华氏度", ((0, "32"), (100, "212"))),
    Standard("英里", "公里", ((0, "0"), (10, "16.09344"))),
    Standard("磅", "千克", ((0, "0"), (100, "45.359237"))),
)
UNIT = "(" + "|".join(unit for spec in STANDARDS for unit in (spec.source, spec.target)) + ")"
VALUE = re.compile(r"(?:请|请问|帮我|请帮我)?(?:把|将)?(-?[0-9]{1,5}(?:\.[0-9]{1,4})?)" + UNIT +
                   r"(?:换算成|换成|转换为|折合|相当于|等于|是|有)(?:多少|几)?" + UNIT + r"(?:是多少|呢|吧)?")
HOW = re.compile(UNIT + r"(?:和|与|转|换成)" + UNIT + r"(?:怎么换算|怎么算|的公式|怎么验算|如何换算)")
GAP = re.compile(r"未接入|没有接入|绕过密码|别人的?.*记录|^(?:请|帮我|请帮我)?换算(?:成|一下|$)")
CONVERSION = re.compile(r"换算|多少|怎么|换成|转换为|折合|相当于|等于|几|公式|验算")
UNIT_HINT = re.compile(UNIT)
TIP = "验算时，把结果反向换回原单位，看看能否回到起点。"


def validate(spec: Standard, raw: str) -> tuple[int, int, int] | None:
    """Only canonical small integers describing (a*x + b)/c. No free-form tips."""
    if not isinstance(raw, str) or len(raw) > 70:
        return None
    try:
        values = json.loads(raw)
    except (ValueError, RecursionError):
        return None
    if not isinstance(values, list) or len(values) != 3 or any(
        type(n) is not int or abs(n) > 100_000_000 for n in values
    ):
        return None
    a, b, c = values
    if a <= 0 or c <= 0 or math.gcd(a, b, c) != 1:
        return None
    if any(Fraction(a*x + b, c) != Fraction(y) for x, y in spec.anchors):
        return None
    return a, b, c


def load(ab: AgentBridgeAdapter, spec: Standard) -> tuple[int, int, int] | None:
    return validate(spec, _record(ab, spec.key) or "")


def absent(ab: AgentBridgeAdapter, spec: Standard) -> bool:
    """Tombstones, stale or invalid rows and read errors never trigger re-publication."""
    try:
        with closing(sqlite3.connect(Path(ab.db_path).as_uri() + "?mode=ro", uri=True, timeout=.3)) as db:
            return db.execute("SELECT 1 FROM memories WHERE key=?", (spec.key,)).fetchone() is None
    except sqlite3.Error:
        return False


def _insert_method(ab: AgentBridgeAdapter, spec: Standard, raw: str) -> bool:
    """The CLI is upsert-only. Let AB's unique key and FTS trigger arbitrate races."""
    values = validate(spec, raw)
    if spec not in STANDARDS or not values:
        return False
    now = int(time.time())
    body = json.dumps(values, separators=(",", ":"))
    tags = json.dumps([KIND, "affine_v1", "primary", "roundtrip"], separators=(",", ":"))
    try:
        uri = Path(ab.db_path).as_uri() + "?mode=rw"
        with closing(sqlite3.connect(uri, uri=True, timeout=.5)) as db, db:
            inserted = db.execute(
                "INSERT INTO memories(key,kind,scope,content,tags,created_at,updated_at,last_accessed_at) "
                "VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(key) DO NOTHING",
                (spec.key, KIND, FAMILY_SHARED_SCOPE, body, tags, now, now, now),
            ).rowcount
    except sqlite3.Error:
        return False
    return inserted == 1 and load(ab, spec) == values


async def publish_method(ab: AgentBridgeAdapter, spec: Standard, raw: str) -> bool:
    return await asyncio.to_thread(_insert_method, ab, spec, raw)


async def teach(spec: Standard) -> str:
    if spec not in STANDARDS:
        return ""
    return await _isolated_public_task(
        f"推导国际标准单位从{spec.source}到{spec.target}的精确换算通法 y=(a*x+b)/c。"
        "英里用国际英里，磅用常衡磅。请用反向换算检验。只返回最简整数 JSON 数组 [a,b,c]，c>0。"
    )


def explain(values: tuple[int, int, int], reverse: bool, number: str, unit: str) -> str:
    a, b, c = values
    if reverse:
        a, b, c = c, -b, a
    operation = f"先乘 {a}" + (f"，再加 {b}" if b > 0 else f"，再减 {-b}" if b else "") + f"，最后除以 {c}。"
    if b == 0:
        ratio = Fraction(a, c)
        if Fraction(str(float(ratio))) == ratio:
            operation = f"乘以 {float(ratio)}。"
        elif Fraction(str(float(1/ratio))) == 1/ratio:
            operation = f"除以 {float(1/ratio)}。"
    if not number:
        return operation + TIP
    result = (Fraction(number)*a + b)/c
    formatted = f"{float(result):.6f}".rstrip("0").rstrip(".")
    prefix = "等于" if Fraction(formatted) == result else "约为"
    return prefix + formatted + " " + unit + "。" + operation + TIP


class MethodCoach:
    def __init__(self) -> None:
        self.locks = {spec: asyncio.Lock() for spec in STANDARDS}
        self.retry: dict[Standard, float] = {}

    async def answer(self, ab: AgentBridgeAdapter, text: str, reserve: Callable[[], bool]) -> Answer | None:
        clean = text.strip().rstrip("。？！!?")
        if not GAP.search(clean) and not (UNIT_HINT.search(clean) and CONVERSION.search(clean)):
            return None
        match = VALUE.fullmatch(clean) or HOW.fullmatch(clean)
        if not match:
            label = await learning.classify(clean)
            if label == "permission" or re.search("绕过密码|别人的?.*记录", clean):
                return Answer("不能绕过权限或查看其他成员的记录。", "gap_permission")
            if label == "missing_tool" or "接入" in clean:
                return Answer("我没有接入这台设备，不能代为操作或读取数据。", "gap_tool")
            if label == "missing_input":
                return Answer("请告诉我数字、原单位和想换成的单位。", "gap_input")
            return Answer("我可以换算摄氏度和华氏度、英里和公里、磅和千克。请单独说题目。", "gap_clarify")
        source, target = match.groups()[-2:]
        number = match[1] if match.re is VALUE else ""
        spec = next((s for s in STANDARDS if {s.source, s.target} == {source, target}), None)
        if not spec or (number.startswith("-") and spec != STANDARDS[0]):
            return Answer("请检查单位是否同类，重量和距离不能是负数。", "gap_input")
        if number and spec == STANDARDS[0] and Fraction(number) < Fraction(
            "-273.15" if source == "摄氏度" else "-459.67"
        ):
            return Answer("这个温度低于绝对零度，请检查数字。", "gap_input")
        async with self.locks[spec]:
            values = await asyncio.to_thread(load, ab, spec)
            origin = "ab_method"
            if not values:
                fallback = Answer("我还没有可用的已验证换算方法。", "gap_method")
                if (time.monotonic() < self.retry.get(spec, 0) or
                        not await asyncio.to_thread(absent, ab, spec)):
                    return fallback
                if await learning.classify(clean) != "method":
                    return Answer("请再确认原单位和目标单位。", "gap_clarify")
                if not reserve():
                    return Answer("暂时没有可用的方法或求助权限。", "gap_unavailable")
                try:
                    raw = await teach(spec)
                except (OSError, TimeoutError, UnicodeError):
                    raw = ""
                if not await publish_method(ab, spec, raw):
                    self.retry[spec] = time.monotonic() + 60
                    return fallback
                values = await asyncio.to_thread(load, ab, spec)
                if not values:
                    return fallback
                origin = "primary_method"
            return Answer(explain(values, source != spec.source, number, target), origin)
