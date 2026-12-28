"""D3D1: export prompts, replay offline JSONL or self-check deterministic judges."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from typing import Any

from scripts.benchmark_xdm_r4c3dag import AREAS, PINS, ROOT, Fixture, fixtures
from scripts.xdm_r4c3dag import Goal
from scripts.xdm_r4d3d1 import Order, Task, replay

FROZEN = {
    **PINS,
    "scripts/benchmark_xdm_r4c3dag.py": "6487c28d0f2caf5e65d4a45426644e2b9d5a0cf5cb8678ba1663ac3b239cfb00",
    "benchmarks/xdm_r4d3d1/PROTOCOL.md": "cc9ff19913a3a31ae20c07102ec69fbc912374dc7cde192a91258c0138caae88",
}
SPLITS = ("fit", "calibration", "development", "evaluation", "stress")
FAMILIES = ("math", "structure", "extraction", "condition", "plan", "tool", "evidence", "dag")


@dataclass(frozen=True)
class Check:
    task: Task
    good: str
    bad: str


def _check(family: str, prompt: str, target: Any, good: Any, bad: Any) -> Check:
    task = Task(family, prompt + " 只输出单个 JSON 值，不要解释或代码围栏。", target)
    return Check(task, json.dumps(good), json.dumps(bad))


def _dag(fixture: Fixture) -> Check:
    graph, host = fixture.graph, fixture.host
    if host.goal is Goal.DEVICE:
        rules = ("仅提出计划。用 input 读 occupied，经 occupied 端口送 check_empty；其 guard "
                 "同时给 require_confirmation 和 propose_device_write。后者还须接前者的 confirmation，作为终点。")
    else:
        rules = ("用三个 input 读 temperature_a、temperature_b、temperature_c，分别送聚合节点同名端口。"
                 "均值用 mean，极差用 span。")
        rules += "结果送 local_advice 的 value 端口，以建议为终点。" if host.goal is Goal.ADVICE else "以聚合为终点。"
    prompt = (f"为以下请求设计静态任务图：{host.form.title}{rules} 仅用对象字段 nodes（[节点名,类型,槽名]"
              "的数组，非 input 槽名为空串）、edges（[起点名,终点名,端口]的数组）、output（终点名）。"
              "节点名互异，匹配 [a-z][a-z0-9_]{0,31}。")
    # A different legal naming from the inherited host fixture; no canonical graph matching.
    names = {node.name: chr(97 + i) for i, node in enumerate(graph.nodes)}
    nodes = [[names[n.name], n.kind.value, n.slot] for n in graph.nodes]
    edges = [[names[e.source], names[e.target], e.port] for e in graph.edges]
    good = {"nodes": nodes, "edges": edges, "output": names[graph.output]}
    return _check("dag", prompt, host, good, {**good, "edges": edges[:-1]})


def _scene(i: int) -> tuple[Check, ...]:
    area = AREAS[i]
    room = area.value
    graph = tuple(fixtures(area))[(0, 2, 1, 3, 5)[i]]
    a, b, c = ((18, 21, 24), (24, 22, 20), (22, 24, 23), (29, 21, 25), (-4, 1, 0))[i]
    readings = f"{room}三个探头 A、B、C 依次为 {a}、{b}、{c} 摄氏度。"
    selected = [key for key, value in zip("ABC", (a, b, c), strict=True) if value >= 22]
    allowed = min(a, b, c) >= 20 and max(a, b, c) <= 24
    structure = {"room": room, "celsius": b}
    operation = graph.host.form.operation.value
    tool = {"operation": operation, "room": room}
    wrong_tool = "temperature_span" if operation != "temperature_span" else "temperature_mean"
    steps = ("A", "B", "C", "D")
    first, second, third, last = ("ABCD", "BDAC", "CADB", "DCBA", "BCDA")[i]
    before = ((first, second), (first, third), (second, last), (third, last))
    source = f"s{i}"
    citation = {"source": source, "value": a}
    return (
        _check("math", readings + "求最高与最低温差，输出数字（绝对误差不超过 0.01）。",
               max(a, b, c) - min(a, b, c), (6, 4, 2, 8, 5)[i], 0),
        _check("structure", readings + "输出仅含 room（房间名）和 celsius（B 的整数读数）的对象。",
               structure, structure, {**structure, "celsius": str(b)}),
        _check("extraction", readings + "列出全部不低于 22 度的探头名，输出无重复字符串数组，顺序不限。",
               frozenset(selected), selected[::-1], selected[1:] if selected else ["A"]),
        _check("condition", readings + "是否所有读数都在闭区间 [20,24] 内？输出布尔值。",
               allowed, allowed, not allowed),
        _check("plan", f"{room}检查步骤 A、B、C、D 各做一次。{first} 必须先于 {second} 和 {third}，"
               f"这两步均先于 {last}。给出任一合法顺序，输出字符串数组。", Order(steps, before),
               [first, second, third, last], [first, last, second, third]),
        _check("tool", f"仅提议，不调用：{graph.host.form.title} 输出仅含 room（房间名）和 operation 的对象。"
               "可选 temperature_span（极差）、temperature_mean（平均）、light_on_if_empty（无人时开灯）。",
               tool, tool, {**tool, "operation": wrong_tool}),
        _check("evidence", f"{room}探头 A 在第 100 秒仅接受最近 30 秒（含边界、不含未来）的记录。"
               f"记录为 来源:采集秒:整数读数：old:69:{a}，{source}:{70 + i}:{a}，next:101:{b}。"
               "输出仅含 source（有效来源）和 value（对应整数读数）的对象。",
               citation, citation, {**citation, "source": "old"}),
        _dag(graph),
    )


def partitions() -> dict[str, tuple[Check, ...]]:
    """Bind all variants of a room to one split, before observing either arm."""
    for path, expected in FROZEN.items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"protocol or judge drift: {path}")
    if len(set(AREAS)) != len(SPLITS):
        raise ValueError("overlapping scenes")
    data = {split: _scene(i) for i, split in enumerate(SPLITS)}
    seen: set[str] = set()
    for cases in data.values():
        if tuple(c.task.family for c in cases) != FAMILIES:
            raise ValueError("family coverage")
        for case in cases:
            if case.task.task_id in seen:
                raise ValueError("duplicate prompt")
            seen.add(case.task.task_id)
    return data


def prompts(cases: tuple[Check, ...]) -> list[dict[str, str]]:
    return [{"task_id": c.task.task_id, "prompt": c.task.prompt} for c in cases]


def controls(cases: tuple[Check, ...], off: bool, on: bool) -> list[str]:
    """Fabricated correct/incorrect completions; 1/2 ms are sentinels, not timings."""
    return [json.dumps({"backend": "control", "task_id": case.task.task_id, "effort": effort,
                        "answer": case.good if correct else case.bad, "status": "ok", "latency_ms": ms})
            for case in cases for effort, correct, ms in (("off", off, 1), ("on", on, 2))]


def report() -> dict[str, Any]:
    groups = {}
    for area, (split, cases) in zip(AREAS, partitions().items(), strict=True):
        tasks = tuple(c.task for c in cases)
        checks = {}
        for cell, off, on in (("gain", False, True), ("regression", True, False),
                              ("both_correct", True, True), ("both_wrong", False, False)):
            result = replay(tasks, "control", controls(cases, off, on))
            if result["cells"][cell] != len(tasks) or any(
                row["off"]["label"]["correct"] is not off or row["on"]["label"]["correct"] is not on
                or row["delta_quality"] != int(on) - int(off) for row in result["rows"]
            ):
                raise RuntimeError(f"judge mismatch: {split} {cell}")
            checks[cell] = result["cells"][cell]
        digest = hashlib.sha256(json.dumps(prompts(cases), sort_keys=True).encode()).hexdigest()
        groups[split] = {"scene": area.value, "prompts_sha256": digest,
                         "tasks": len(tasks), "verified_control_pairs": checks}
    return {"mode": "synthetic_judge_controls_only", "families": list(FAMILIES),
            "partitions": groups, "pins": FROZEN, "contract_pass": True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prompts", choices=SPLITS)
    mode.add_argument("--replay", choices=SPLITS, help="read a complete JSONL partition from stdin")
    parser.add_argument("--backend")
    args = parser.parse_args()
    if (args.replay and not (args.backend or "").strip()) or (not args.replay and args.backend is not None):
        parser.error("--replay requires --backend and vice versa")
    if args.prompts:
        for prompt in prompts(partitions()[args.prompts]):
            print(json.dumps(prompt, ensure_ascii=False))
        return
    if args.replay:
        tasks = tuple(c.task for c in partitions()[args.replay])
        try:
            output = {"partition": args.replay, **replay(tasks, args.backend, sys.stdin)}
        except ValueError as exc:
            parser.error(str(exc))
    else:
        output = report()
    print(json.dumps(output, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
