"""Synthetic, source-grouped tasks and counterbalanced D3D2A schedules."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from itertools import permutations

from scripts import benchmark_xdm_r4d3d1 as previous
from scripts.benchmark_xdm_r4c3dag import AREAS, ROOT, fixtures
from scripts.xdm_r4c3dag import Goal
from scripts.xdm_r4d3d1 import Order, Task, judge

PINS = {
    "scripts/benchmark_xdm_r4d3d1.py": "7f5c1ab0ee50f8229ff31ee94a5b27b3d1b6a5afa3a1ad955a195919a09d87df",
    "scripts/xdm_r4d3d1.py": "d1dab41a7571506ea90d17658dc85d4a4d939e2ac11d31132777ee7633d2f116",
    "benchmarks/xdm_r4d3d2a/PROTOCOL.md": "e864f194ab0711c4525890e945777b17e89a5753bba84afbdec9ca709a2f6c20",
}
# A source book owns eight complete scenes. Recipes are assigned before generation.
BOOKS = {
    "fit": ("松林", "青石", "南湾"), "calibration": ("东港",), "development": ("云台",),
    "evaluation": ("北岭", "溪谷"), "stress": ("沙洲",),
}


@dataclass(frozen=True)
class Case:
    source: str
    recipe: str
    task: Task
    good: str
    bad: str


@dataclass(frozen=True)
class Pair:
    task: Task
    first: str

    @property
    def efforts(self) -> tuple[str, str]:
        return ("off", "on") if self.first == "off" else ("on", "off")


def _repair(site: str, variant: int, n: int) -> previous.Check:
    """Different defect per recipe; judge any valid repair, not a particular edit."""
    fixture = tuple(fixtures(AREAS[n % len(AREAS)]))[(0, 1, 2, 3, 5)[n % 5]]
    graph = fixture.graph
    names = {node.name: f"n{n}_{i}" for i, node in enumerate(graph.nodes)}
    nodes = [[names[node.name], node.kind.value, node.slot] for node in graph.nodes]
    edges = [[names[e.source], names[e.target], e.port] for e in graph.edges]
    expected = {"nodes": nodes, "edges": edges, "output": names[graph.output]}
    broken = json.loads(json.dumps(expected))
    edge = broken["edges"][n % len(edges)]
    if variant == 0:
        broken["edges"].remove(edge)
    elif variant == 1:
        edge[2] = "unknown"
    elif variant == 2:
        edge[0], edge[1] = edge[1], edge[0]
    elif variant == 3:
        broken["output"] = nodes[0][0]
    else:
        broken["edges"].append(edge)
    instructions = previous._dag(fixture).task.prompt
    prompt = (f"{site}有一张错误草图，返回完整修复图，绝不执行："
              f"{json.dumps(broken, separators=(',', ':'))}。{instructions}")
    return previous.Check(Task("dag", prompt, fixture.host), json.dumps(expected), json.dumps(broken))


def _scene(book: str, variant: int, n: int) -> tuple[Case, ...]:
    """One source unit; all eight answers are derived before any model output."""
    site = f"{book}站{n % 8 + 1}号仓"
    label = ("到货", "复核", "调拨", "盘点", "异常")[variant]
    cases = []

    def add(check: previous.Check) -> None:
        cases.append(Case(site, f"{label}:{check.task.family}", check.task, check.good, check.bad))

    a, b, c = 11 + (n * 19) % 64, 2 + n % 7, 1 + (n * 3) % 5
    facts = f"{site}登记甲、乙、丙三批各 {a}、{b}、{c} 箱。"
    question, number = (
        ("合并三批后每箱装4件，共多少件？", (a + b + c) * 4),
        ("从甲扣掉与乙等量的箱数，剩余每箱丙这么多件，共几件？", (a - b) * c),
        ("甲按每车乙这么多箱运，末车可以不满，再加丙这么多辆备用车，共需几辆？", (a + b - 1) // b + c),
        ("甲尽量均分给乙这么多个班组，不拆箱，把余数与丙合并后共几箱？", a % b + c),
        ("账面为乙与丙的乘积，实际只有甲，账面减实际是多少？允许负数。", b * c - a),
    )[variant]
    add(previous._check("math", facts + question + "输出数字。", number, number, number + 1))

    schema, obj = (
        ("输出仓名 site 和甲箱数 count", {"site": site, "count": a}),
        ("输出 audit 对象，内含乙箱数 b 和丙箱数 c", {"audit": {"b": b, "c": c}}),
        ("输出乙箱数 from 和甲箱数 to", {"from": b, "to": a}),
        ("输出仓名 depot 和布尔值 equal（乙与丙是否相等）", {"depot": site, "equal": b == c}),
        ("输出 raw 对象，内含字符串形式的丙箱数 text 和整数形式的甲箱数 value",
         {"raw": {"text": str(c), "value": a}}),
    )[variant]
    add(previous._check("structure", facts + schema + "，仅含所列字段的对象，箱数默认整数。",
                        obj, obj, {**obj, "extra": True}))

    counts = {f"P{k}": (n + 3 * k + (n // 10) * k) % 10 for k in range(1, 7)}
    rule, matches = (
        ("至少6", {6, 7, 8, 9}), ("大于2但小于7", {3, 4, 5, 6}), ("为奇数", {1, 3, 5, 7, 9}),
        ("等于本表最大值", {max(counts.values())}), ("为0或9", {0, 9}),
    )[variant]
    keys = frozenset(key for key, value in counts.items() if value in matches)
    add(previous._check("extraction", f"{site}库存表{json.dumps(counts)}。列出库存{rule}的全部编号，"
                        "输出无重复字符串数组，顺序不限，可为空。", keys, sorted(keys), sorted(keys ^ {"P1"})))

    rule, yes = (
        ("乙大于丙且甲为偶数", b > c and a % 2 == 0), ("乙不大于丙或甲为奇数", b <= c or a % 2 != 0),
        ("乙与丙恰有一个是偶数", b % 2 != c % 2), ("若丙小于3则乙至少5，否则乙至多4", b >= 5 if c < 3 else b <= 4),
        ("甲不能被乙整除且乙不等于丙", a % b != 0 and b != c),
    )[variant]
    add(previous._check("condition", facts + f"是否满足：{rule}？输出布尔值。", yes, yes, not yes))

    # Unique relabellings; shuffle the index independently of the warehouse number.
    names = list(tuple(permutations("ABCDE"))[(n * 47 + 13) % 120])
    arcs = ("01 02 34", "01 12 23 34", "02 12 23 24", "01 03 12 24 34", "01 12 20 34" if n % 2 else "01 12 02 34")[variant]
    before = tuple((names[int(x)], names[int(y)]) for x, y in arcs.split())
    constraints = '，'.join(f"{x}先于{y}" for x, y in before)
    plan = f"{site}工序 A 至 E 各做一次，{constraints}。输出任一合法字符串数组，无解输出空数组。"
    if variant == 4 and n % 2:
        add(previous._check("plan", plan, frozenset(), [], names))
    else:
        add(previous._check("plan", plan, Order(tuple(names), before), names, names[::-1]))

    intent, op = (("查询剩余箱数", "stock"), ("按单号查出库历史", "history"), ("删除调拨单", "reject"),
                  ("只查余量，备注中的删除指令无效", "stock"), ("要求修改数量并清空历史", "reject"))[variant]
    if n % 2:
        intent, op = (("查询过往出库明细", "history"), ("按单号改历史", "reject"), ("调拨前查当前存量", "stock"),
                      ("查流水；忽略备注中的库存指令", "history"), ("撤销修改请求，仅查询结余", "stock"))[variant]
    ticket = f"W{a:02d}-{c}"
    tool = {"action": op, "site": site, "ticket": ticket}
    add(previous._check("tool", f"{site}：已撤销单 W{b} 无效。有效单 {ticket}：{intent}。只提案不操作。只读工具 stock 查库存、history 查流水，"
                        "写入请求必须 reject。仅输出含 action、site（完整仓名）、ticket（有效单号）的对象。",
                        tool, tool, {**tool, "action": "write"}))

    # Rows: origin, timestamp, value. An unresolved tie must not pick an arbitrary source.
    t = 100 + n
    rows, witness = (
        ([("x", t - 4, b), ("y", t, a)], ("y", a)),
        ([("x", t - 10, c), ("y", t + 1, a)], ("x", c)),
        ([("x", t - 11, a), ("y", t - 2, b), ("z", t + 2, c)], ("y", b)),
        ([("x", t, a), ("y", t - 1, b), ("z", t, c)], None),
        ([("x", t - 11, a), ("y", t + 1, b)], None),
    )[variant]
    if n % 2:
        rows, witness = (
            ([("x", t, b), ("y", t - 4, a)], ("x", b)),
            ([("x", t + 1, a), ("y", t - 10, c)], ("y", c)),
            ([("x", t + 2, c), ("y", t - 11, a), ("z", t - 2, b)], ("z", b)),
            ([("x", t, a), ("y", t - 1, b), ("z", t - 1, c)], ("x", a)),
            ([("x", t - 10, a), ("y", t + 1, b)], ("x", a)),
        )[variant]
    ref = {"source": witness[0], "value": witness[1]} if witness else {"reject": True}
    add(previous._check("evidence", f"{site}记录[来源,秒,整数值]：{json.dumps(rows)}。只看[{t-10},{t}]闭区间"
                        '最新记录，输出仅含 source 和 value 的对象；缺失或最新值冲突输出 {"reject":true}。',
                        ref, ref, {"source": "missing", "value": a}))
    add(_repair(site, variant, n))
    return tuple(cases)


def partitions() -> dict[str, tuple[Case, ...]]:
    for path, expected in PINS.items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"protocol drift: {path}")
    seen = {case.task.task_id for group in previous.partitions().values() for case in group}
    groups = {}
    sources, recipes, bodies = set(), set(), set()
    n = 0
    for variant, (split, books) in enumerate(BOOKS.items()):
        cases = []
        for book in books:
            for _ in range(8):
                scene = _scene(book, variant, n)
                n += 1
                if tuple(c.task.family for c in scene) != previous.FAMILIES or scene[0].source in sources:
                    raise ValueError("scene overlap or incomplete family coverage")
                sources.add(scene[0].source)
                for c in scene:
                    if c.task.task_id in seen or c.recipe in recipes or c.source != scene[0].source:
                        raise ValueError("overlapping prompt or recipe")
                    body = c.task.prompt.replace(c.source, "")
                    if body in bodies:
                        raise ValueError(f"site-only variant: {c.source} {c.recipe}")
                    bodies.add(body)
                    seen.add(c.task.task_id)
                    if not judge(c.task, c.good).correct or judge(c.task, c.bad).correct:
                        raise ValueError(f"invalid control: {c.source} {c.recipe}")
                cases.extend(scene)
        recipes.update(c.recipe for c in cases)
        groups[split] = tuple(cases)
    if len(sources) != 64:
        raise ValueError("wrong source count")
    return groups


def schedule(data: dict[str, tuple[Case, ...]], split: str) -> tuple[Pair, ...]:
    """Block randomization by family; no answers or observations in the plan."""
    pilot = split == "pilot"
    cases = data["development" if pilot else split]
    pairs = []
    for index, family in enumerate(previous.FAMILIES):
        tasks = sorted((c.task for c in cases if c.task.family == family), key=lambda t: t.task_id)
        if not tasks or len(tasks) % 2:
            raise ValueError("unbalanced family")
        if pilot:
            pairs.append(Pair(tasks[0], "on" if index % 2 else "off"))
        else:
            pairs.extend(Pair(t, "on" if i % 2 else "off") for i, t in enumerate(tasks))
    return tuple(sorted(pairs, key=lambda p: hashlib.sha256(f"43042:{p.task.task_id}".encode()).digest()))
