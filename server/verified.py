"""Reviewed AB public resources and strictly typed requests for independent exercises."""

from __future__ import annotations

import asyncio
import json
import os
import re
import signal
import sqlite3
import tempfile
import time
from contextlib import closing
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Callable

from .ab_bridge import FAMILY_SHARED_SCOPE, AgentBridgeAdapter
from .config import SETTINGS
from .router import prepare_isolated_codex_home

KIND = "xiaoshu_verified"
PREFIX = "xs_verified_v1_"
TTL = 30 * 86400


@dataclass(frozen=True)
class Lesson:
    name: str
    rule: str
    strategy: str
    task: str


LESSONS = {
    "fraction": Lesson("分数比大小", "分母相同时，分子大的分数更大。分母不同时，可以先通分。",
                       "先把两个分数画在同样长的纸条上，再用交叉相乘检查。",
                       "两个正真分数 a/b 和 c/d，答案为左边与右边的比较结果 -1 或 1。"
                       "返回 [[a,b,c,d,答案],[a,b,c,d,答案]]，第一题同分母，第二题异分母。"),
    "area": Lesson("长方形面积", "长方形面积等于长乘宽。长和宽都用厘米时，面积用平方厘米。",
                   "把长方形分成边长一厘米的小方格，数一数每行几格、共有几行。",
                   "长方形长宽 a,b 的面积。返回 [[a,b,乘积],[a,b,乘积]]，第二题面积更大。"),
    "minutes": Lesson("时间换算", "一小时有六十分钟。小时数乘六十，再加上剩余的分钟数。",
                      "先拆出整小时。检查时，把总分钟数除以六十，看商和余数能否还原。",
                      "a小时b分钟合计多少分钟。返回 [[a,b,总分钟],[a,b,总分钟]]，第二题总分钟更多。"),
}
GUIDES = {
    "remember": (
        ("怎么让你记住", "怎么保存偏好", "怎么用个人记忆", "你会记住什么"),
        "请家长点成员旁的锁开启个人对话。可以说“记住我喜欢科学”。如果选了只留历史，就不会自动保存。",
    ),
    "forget": (
        ("怎么取消偏好", "怎么让你忘记", "怎么改掉喜好"),
        "开启个人对话后，说“我不再喜欢科学了”可以取消对应的自动喜好。手动记录请家长在面板管理。",
    ),
    "help": (
        ("怎么求助主助手", "你能帮我学什么", "怎么练习", "小舒能做什么", "你能做什么"),
        "可以问我分数比大小、长方形面积或时间换算。试试说“长方形面积怎么检查”。有权限时，我能请主助手出公开练习题。",
    ),
}

TOPICS = {"分数比大小": "fraction", "比较分数": "fraction", "分数比较": "fraction",
          "长方形面积": "area", "长方形的面积": "area", "时间换算": "minutes",
          "小时和分钟换算": "minutes"}
SUBJECT = "(" + "|".join(TOPICS) + ")"
HELP = re.compile(r"(?:请|请你|帮我)?(?:问问主助手|让主助手|我还是不懂|我没学会|给我出|分步教我|带我练习|我想练习)"
                  + SUBJECT + r"(?:的)?(?:两道题|练习题|怎么做|怎么学|吧)?")
RULE = re.compile(r"(?:什么是|怎么|如何|讲讲|解释一下)?" + SUBJECT + r"(?:怎么算|怎么比|是什么|的公式|怎么做|怎么算的)?")
TIP = re.compile(SUBJECT + r"(?:怎么检查|有什么技巧|怎么验算|怎么记|总是算错怎么办)")
FRAC = re.compile(r"([0-9]{1,3})/([0-9]{1,3})(?:和|与)([0-9]{1,3})/([0-9]{1,3})(?:哪个大|谁大|比大小)")
AREA = re.compile(r"长方形长([0-9]{1,3})厘米[，,]?宽([0-9]{1,3})厘米[，,]?面积(?:是)?多少(?:平方厘米)?")
TIME = re.compile(r"([0-9]{1,2})小时([0-9]{1,2})分(?:钟)?(?:等于|是|有)多少分钟")


@dataclass(frozen=True)
class Resource:
    topic: str
    kind: str
    args: tuple[int, ...] = ()

    @property
    def key(self) -> str:
        return PREFIX + self.topic + "_" + self.kind

    def reviewed(self) -> str:
        if self.kind == "guide":
            return GUIDES[self.topic][1]
        lesson = LESSONS[self.topic]
        return {"knowledge": lesson.rule, "experience": lesson.strategy,
                "capability": lesson.name + " · 本机精确计算 v1",
                "practice": lesson.task}[self.kind]


def mixed_help(text: str) -> bool:
    """An embedded practice request is not permission to transfer the surrounding turn."""
    return bool(HELP.search(text) or re.search(r"主助手|主代理|主 *agent", text, re.I))


def identify(text: str) -> Resource | None:
    """Full utterance matching prevents names, additional clauses and prompts from reaching help."""
    clean = text.strip().rstrip("。！？?!")
    for topic, (questions, _) in GUIDES.items():
        if clean in questions:
            return Resource(topic, "guide")
    for pattern, kind in [(HELP, "practice"), (TIP, "experience"), (RULE, "knowledge")]:
        if match := pattern.fullmatch(clean):
            return Resource(TOPICS[match[1]], kind)
    for pattern, topic in [(FRAC, "fraction"), (AREA, "area"), (TIME, "minutes")]:
        if match := pattern.fullmatch(clean):
            args = tuple(map(int, match.groups()))
            if (topic == "fraction" and (not args[1] or not args[3])) or (
                topic == "area" and min(args) == 0
            ) or (topic == "minutes" and args[1] >= 60):
                return None
            return Resource(topic, "capability", args)
    return None


def calculate(topic: str, args: tuple[int, ...]) -> tuple[int, str]:
    a, b = args[:2]
    if topic == "fraction":
        c, d = args[2:]
        left, right = Fraction(a, b), Fraction(c, d)
        result = int(left > right) - int(left < right)
        relation = {-1: "小于", 0: "等于", 1: "大于"}[result]
        return result, f"{a}/{b} {relation} {c}/{d}。交叉相乘，左边是 {a*d}，右边是 {c*b}。"
    if topic == "area":
        return a*b, f"长 {a} 厘米，宽 {b} 厘米，面积是 {a} 乘 {b}，等于 {a*b} 平方厘米。"
    return a*60+b, f"{a} 小时 {b} 分钟是 {a*60} 加 {b}，一共 {a*60+b} 分钟。"


def verified_examples(topic: str, raw: str) -> str | None:
    """Only bounded integers survive. Recompute all answers before publishing and on every read."""
    if len(raw) > 180:
        return None
    try:
        rows = json.loads(raw)
    except (ValueError, RecursionError):
        return None
    if not isinstance(rows, list) or len(rows) != 2 or topic not in LESSONS:
        return None
    answers = []
    for idx, row in enumerate(rows):
        if not isinstance(row, list) or len(row) != (5 if topic == "fraction" else 3):
            return None
        if any(type(n) is not int for n in row) or not all(1 <= n <= 20 for n in row[:-1]):
            return None
        if topic == "fraction":
            a, b, c, d, value = row
            if a >= b or c >= d or value == 0 or (b == d) != (idx == 0):
                return None
        elif idx and row[-1] <= rows[0][-1]:
            return None
        result, sentence = calculate(topic, tuple(row[:-1]))
        if result != row[-1]:
            return None
        answers.append(sentence)
    return "第一题，" + answers[0] + " 第二题，" + answers[1]


def _record(ab: AgentBridgeAdapter, key: str) -> str | None:
    try:
        uri = Path(ab.db_path).as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=0.3)) as db:
            row = db.execute(
                "SELECT content FROM memories WHERE key=? AND kind=? AND scope=? AND status='active' "
                "AND updated_at BETWEEN ? AND ?", (key, KIND, FAMILY_SHARED_SCOPE, int(time.time())-TTL,
                                                    int(time.time())+5)
            ).fetchone()
        return row[0] if row and isinstance(row[0], str) else None
    except sqlite3.Error:
        return None


def catalog() -> list[Resource]:
    return [Resource(topic, kind) for topic in LESSONS
            for kind in ("knowledge", "experience", "capability", "practice")] + [
                Resource(topic, "guide") for topic in GUIDES
            ]


async def publish(ab: AgentBridgeAdapter, key: str, body: str) -> bool:
    """Publish only a reviewed definition or verified numeric exercise."""
    allowed = {r.key: r.reviewed() for r in catalog()}
    if key not in allowed:
        if not any(key == Resource(t, "practice").key + "_examples" and verified_examples(t, body)
                   for t in LESSONS):
            return False
    elif body != allowed[key]:
        return False
    rc, _, _ = await ab._run_cli(["save", key, "--kind", KIND, "--scope", FAMILY_SHARED_SCOPE,
                                  "--tags", KIND + ",v1", "--content", body])
    return rc == 0 and await asyncio.to_thread(_record, ab, key) == body


async def publish_catalog(ab: AgentBridgeAdapter) -> int:
    """Explicit operator action, never triggered by a conversation."""
    for entry in catalog():
        if not await publish(ab, entry.key, entry.reviewed()):
            raise RuntimeError(f"AB rejected {entry.key}")
    return len(catalog())


async def ask_primary(topic: str) -> str:
    """A fresh, tool-free Codex execution receives only a fixed public exercise specification."""
    prompt = ("请设计两道从易到难的数学题。只返回指定 JSON 数组。输入参数均为1到20的整数。"
              + LESSONS[topic].task)
    return await _isolated_public_task(prompt)


async def _isolated_public_task(prompt: str) -> str:
    """Internal transport for developer-defined public tasks only."""
    with tempfile.TemporaryDirectory(prefix="xs_public_") as tmp:
        home = prepare_isolated_codex_home(isolated_home=Path(tmp) / "codex")
        target = Path(tmp) / "result"
        env = {k: os.environ[k] for k in ("PATH", "LANG", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY")
               if k in os.environ}
        env.update(HOME=tmp, CODEX_HOME=str(home))
        cmd = [SETTINGS.codex_bin, "exec", "--ephemeral", "--skip-git-repo-check", "--sandbox",
               "read-only", "-c", 'approval_policy="never"', "-c", 'web_search="disabled"',
               "-c", 'model_reasoning_effort="low"', "-o", str(target)]
        for feature in ("shell_tool", "apps", "plugins", "multi_agent", "hooks"):
            cmd.extend(["--disable", feature])
        proc = await asyncio.create_subprocess_exec(
            *cmd, "-", cwd=tmp, env=env, start_new_session=True, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
        try:
            await asyncio.wait_for(proc.communicate(prompt.encode()), timeout=SETTINGS.codex_timeout_s)
            if proc.returncode or not target.exists() or target.stat().st_size > 256:
                return ""
            return target.read_text().strip()
        finally:
            if proc.returncode is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                await proc.wait()


@dataclass(frozen=True)
class Answer:
    text: str
    source: str


class PublicCoach:
    def __init__(self) -> None:
        self.locks = {topic: asyncio.Lock() for topic in LESSONS}
        self.retry_after: dict[str, float] = {}

    async def answer(self, ab: AgentBridgeAdapter, request: Resource,
                     reserve: Callable[[], bool]) -> Answer | None:
        topic = request.topic
        if await asyncio.to_thread(_record, ab, request.key) != request.reviewed():
            return None
        if request.kind == "capability":
            return Answer(calculate(topic, request.args)[1], "ab_capability")
        if request.kind != "practice":
            return Answer(request.reviewed(), "ab_" + request.kind)
        key = request.key + "_examples"
        async with self.locks[topic]:
            if await asyncio.to_thread(_record, ab, request.key) != request.reviewed():
                return None
            cached = await asyncio.to_thread(_record, ab, key)
            if cached and (reply := verified_examples(topic, cached)):
                return Answer(reply, "ab_practice")
            lesson = LESSONS[topic]
            fallback = Answer(lesson.rule + lesson.strategy, "local_guidance")
            if time.monotonic() < self.retry_after.get(topic, 0) or not reserve():
                return fallback
            try:
                raw = await ask_primary(topic)
            except (OSError, TimeoutError, UnicodeError):
                raw = ""
            if not (reply := verified_examples(topic, raw)):
                # Queued requests must not all spend budget on the same failed task.
                self.retry_after[topic] = time.monotonic() + 60
                return fallback
            if await asyncio.to_thread(_record, ab, request.key) != request.reviewed():
                return fallback
            body = json.dumps(json.loads(raw), separators=(",", ":"))
            shared = await publish(ab, key, body)
            if not shared:
                self.retry_after[topic] = time.monotonic() + 60
            return Answer(reply, "primary_verified" if shared else "primary_unshared")
