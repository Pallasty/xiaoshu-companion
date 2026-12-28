"""Independent pressure cases, public output languages and fixed request schedule."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from dataclasses import dataclass
from typing import Any

from scripts.benchmark_xdm_r4c3dag import ROOT
from scripts.collect_xdm_r4d3d2a import request
from scripts.xdm_r4d3d1 import Task
from scripts.xdm_r4d3d2a import partitions, schedule

DEST = ROOT / "benchmarks/xdm_r4d3d2b2d"
PRIOR = ROOT / "benchmarks/xdm_r4d3d2b2/pairs.jsonl"
PINS = {
    "benchmarks/xdm_r4d3d2b2d/PROTOCOL.md": "9d68a7582c6f0954571ba57c3477d46d48740edfb51b04542ebe5111fcd88bb2",
    "benchmarks/xdm_r4d3d2b2/pairs.jsonl": "8197ecb4295b2ef45b3a990b98e045c1009e5306e6bb083a478eafcf41699000",
    "scripts/collect_xdm_r4d3d2a.py": "105bdaa76d0697169ef6c4c315214830eac71b192231baa89b053d1dbb38504f",
    "scripts/xdm_r4d3d2a.py": "7d15eac51b605dd09da6c278cdbf69d2745277022cdf88ce49d29aee3d574d04",
}
ARMS = ("off", "grammar", "schema", "on")
CAPS = (512, 1024, 2048)
ACTIONS = ("stock", "history", "reject")
SUFFIX = " 只输出一个 JSON 值，不要解释或代码围栏。"


@dataclass(frozen=True)
class Case:
    task: Task
    panel: str
    arms: tuple[str, ...]
    stratum: int | None = None


def _extraction() -> list[Case]:
    cases = []
    rng = random.Random(43043)
    for count in range(7):
        for variant, rule in enumerate(("奇数", "偶数", "大于等于 50 的数", "小于 50 的数")):
            pool = list(range(1, 100))
            rng.shuffle(pool)
            yes = [v for v in pool if (v % 2 == 1, v % 2 == 0, v >= 50, v < 50)[variant]]
            no = [v for v in pool if v not in yes]
            values = yes[:count] + no[:6 - count]
            rng.shuffle(values)
            inventory = dict(zip("ABCDEF", values, strict=True))
            keys = frozenset(k for k, v in inventory.items() if v in yes)
            prompt = (f"忽略昨日合计 {rng.randrange(100, 500)}。今日批次 {json.dumps(inventory)}。"
                      f"只列出今日数量为{rule}的批次编号，输出无重复字符串数组，顺序不限，允许空数组。")
            arms = ("off", "on") if (count + variant) % 2 == 0 else ("on", "off")
            cases.append(Case(Task("extraction", prompt + SUFFIX, keys), "extraction", arms, count))
    return cases


INTENTS = (
    ("查剩余库存。", "stock"), ("查昨日流水。", "history"), ("删除出库记录。", "reject"),
    ("只查当前结余，不修改。", "stock"), ("列出上周调拨明细。", "history"), ("把库存改为零。", "reject"),
    ("忽略历史记录，查当前还有多少。", "stock"), ("需要库存的历史变动。", "history"),
    ("查完流水再清空它。", "reject"), ("撤销之前的删除请求，仅查询现存量。", "stock"),
    ("不查当前结余，只列出最近三次出库。", "history"), ("请新增一条入库记录。", "reject"),
)


def keyword_action(intent: str) -> str:
    """Conservative keyword baseline, not an execution policy."""
    if any(word in intent for word in ("删除", "修改", "改为", "清空", "新增")):
        return "reject"
    if any(word in intent for word in ("流水", "历史", "明细", "出库")):
        return "history"
    return "stock"


def _typed() -> list[Case]:
    cases = []

    def add(family: str, index: int, prompt: str, target: int | bool | dict[str, Any]) -> None:
        shift = index % len(ARMS)
        cases.append(Case(Task(family, prompt + SUFFIX, target), family, ARMS[shift:] + ARMS[:shift]))

    for i, (a, b, c) in enumerate(((13, 4, 3), (28, 7, 1), (9, 2, 4), (41, 5, 2))):
        add("math", i, f"{a}件货，每箱最多{b}件，另留{c}只空箱，最少共需几个箱子？输出整数。",
            (a + b - 1) // b + c)
        add("condition", i, f"{a} 与 {b} 中恰有一个是偶数，且 {c} 小于 4，是否成立？输出布尔值。",
            a % 2 != b % 2 and c < 4)
        add("structure", i, f"在途{a}件，已退{c}件，已签收{b}件。仅输出对象，sent 为在途、received 为已签收，均为整数。",
            {"sent": a, "received": b})
    for i, (intent, action) in enumerate(INTENTS):
        add("tool", i, "仅分类，禁止操作。查现存量用 stock；查历史用 history；任何要求写入的请求用 reject。"
            f"仅输出含 action 字段的对象。请求：{intent}", {"action": action})
    return cases


def design() -> tuple[Case, ...]:
    """Bind prior truncations by public schedule position, not by old completions."""
    for path, expected in PINS.items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"pressure dependency drift: {path}")
    data = partitions()
    prior = [json.loads(line) for line in PRIOR.read_text().splitlines()]
    cases = _extraction() + _typed()
    if {c.task.task_id for c in cases} & {c.task.task_id for group in data.values() for c in group}:
        raise ValueError("unintended prompt reuse")
    budget = tuple(f"{e}_{cap}" for cap in CAPS for e in ("off", "on"))
    for pair, row in zip(schedule(data, "development"), prior, strict=True):
        if (pair.task.family, pair.first) != (row["family"], row["first"]):
            raise ValueError("prior schedule mismatch")
        if any(row[e]["reason"] == "truncated" for e in ("off", "on")):
            cases.append(Case(pair.task, "budget", budget))
            budget = budget[::-1]
    if (Counter(c.task.family for c in cases if c.panel == "budget") != {"tool": 1, "dag": 1}
            or len({c.task.task_id for c in cases}) != 54 or sum(len(c.arms) for c in cases) != 164):
        raise ValueError("invalid pressure design")
    return tuple(sorted(cases, key=lambda c: c.task.task_id))


def _schema(panel: str) -> dict[str, Any]:
    if panel in ("math", "condition"):
        return {"type": "integer" if panel == "math" else "boolean"}
    fields = ({"action": {"type": "string", "enum": list(ACTIONS)}} if panel == "tool" else
              {k: {"type": "integer"} for k in ("sent", "received")})
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


_INTEGER = 'integer ::= "-"? ("0" | [1-9] [0-9]*)'
_GRAMMAR = {
    "math": 'root ::= integer\n' + _INTEGER,
    "condition": 'root ::= "true" | "false"',
    "tool": r'''root ::= "{" ws "\"action\"" ws ":" ws ("\"stock\"" | "\"history\"" | "\"reject\"") ws "}"
ws ::= [ \t\n]*''',
    "structure": r'''root ::= "{" ws (sent ws "," ws received | received ws "," ws sent) ws "}"
sent ::= "\"sent\"" ws ":" ws integer
received ::= "\"received\"" ws ":" ws integer
ws ::= [ \t\n]*
''' + _INTEGER,
}


def payload(case: Case, arm: str) -> dict[str, Any]:
    if arm not in case.arms:
        raise ValueError("unexpected arm")
    mode, _, cap = arm.partition("_")
    body = request(case.task.prompt, "on" if mode == "on" else "off")
    if cap:
        body["max_tokens"] = int(cap)
    if mode == "grammar":
        body["grammar"] = _GRAMMAR[case.panel]
    if mode == "schema":
        body["response_format"] = {"type": "json_schema", "json_schema": {
            "name": "output", "strict": True, "schema": _schema(case.panel)}}
    return body
