"""Bounded, public teaching tasks. Never send a member's input to the teacher."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import secrets
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .ab_bridge import FAMILY_SHARED_SCOPE, AgentBridgeAdapter
from .household_store import HouseholdStore
from .methods import STANDARDS, load
from .verified import KIND, LESSONS, PREFIX, TTL, Answer, _isolated_public_task, _record, catalog

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Skill:
    kind: str
    name: str
    example: str
    task: str
    version: int = 1


SKILLS = {
    "terms": Skill("knowledge", "节气顺序", "立春的下一个节气是什么",
                   "按传统顺序从立春开始列出二十四节气。只返回带双引号的 JSON 数组，24 个简体中文名称。"),
    "mic": Skill("experience", "麦克风排查", "麦克风没声音怎么办",
                 "帮小朋友设计麦克风故障排查步骤。只返回三行组成的 JSON 二维整数数组。"
                 "可选动作 1 检查输入设备和静音，2 请家长核对麦克风权限，3 本机试录回放，"
                 "4 在应用中重试，5 请家长排查设备，6 核对站点权限，7 关闭占用麦克风的程序。"
                 "首行未知原因时先查设备再核权限再试录，第二行系统录音正常但网页没声音时检查站点和占用后重试，"
                 "第三行已确认设备和权限但系统录音仍无声，直接交家长排查。各行不要重复已完成动作。"),
    "list": Skill("tool", "清单去重", "清单去重：苹果、梨、苹果",
                  "编排清单工具，处理逗号、顿号、分号或换行分隔的项目，去两侧空格，去空项，"
                  "保留第一次出现的顺序去重，再用顿号连接。可选指令 1=连接，2=去空项，3=切分，"
                  "4=去两侧空格，5=按首次出现去重，6=排序。只返回 JSON 整数数组。"),
}
TERMS = "立春 雨水 惊蛰 春分 清明 谷雨 立夏 小满 芒种 夏至 小暑 大暑 立秋 处暑 白露 秋分 寒露 霜降 立冬 小雪 大雪 冬至 小寒 大寒".split()
STEPS = {
    1: "先看看有没有静音，选中的输入设备是不是正在用的麦克风",
    2: "请家长检查应用的麦克风权限",
    3: "用本机录音机试录一句再回放，不用发给我",
    4: "回到原来的网页再试一次",
    5: "请家长帮忙检查麦克风或换一个输入设备测试",
    6: "请家长检查当前网页的麦克风权限",
    7: "关闭可能占用麦克风的其他应用",
}
_TERM = re.compile(r"(?:请问|你知道)?(" + "|".join(TERMS) +
                   r")(?:的)?(上一|下一|前一|后一|前面|后面|之前|之后|前|后)(?:个)?(?:节气)?(?:是|为)?(?:什么|哪个|啥)(?:节气)?(?:吗|呢)?")
_MIC = tuple(map(re.compile, (
    r"(?:我的|小舒)?(?:麦克风|话筒|录音)(?:没声音|没有声音|没声|录不到声音|没反应)(?:了)?(?:怎么办|怎么排查|怎么检查)?",
    r"(?:本机|系统|手机|平板)?录音(?:机)?(?:正常|有声音|有声)[，,]?(?:但|可是|但是)?(?:网页|浏览器)(?:上|里)?(?:(?:麦克风|录音|话筒)(?:没声音|没有声音|没声)|录不到声音|录不到我的声音)(?:怎么办)?",
    r"(?:设备和权限|权限和设备)(?:都)?(?:正常|没问题|检查过了)[，,]?(?:系统|本机)?录音(?:机)?(?:还是|仍然|仍)(?:没声音|没有声音|没声)(?:怎么办)?",
)))
_AMBIGUOUS = re.compile(r"(?:本机|系统|手机|平板)?录音(?:机)?(?:正常|有声音|有声)[，,]?(?:但|可是|但是)?"
                        r"(?:网页|浏览器)(?:上|里)?(?:没声音|没有声音|没声)(?:怎么办)?")
_LIST = re.compile(r"(?:请|帮我|请帮我)?(?:清单去重|列表去重|去掉重复项|给清单去重)[：:]([\s\S]*)")
_SEP = re.compile(r"[,，、;；\n]")


@dataclass(frozen=True)
class Request:
    skill: str
    index: int = 0
    argument: str = ""


def identify_skill(text: str) -> Request | None:
    clean = text.strip()
    if match := _LIST.fullmatch(clean):
        return Request("list", argument=match[1])
    clean = clean.rstrip("。？！?!")
    if match := _TERM.fullmatch(clean):
        return Request("terms", -1 if match[2].startswith(("上", "前", "之前")) else 1, match[1])
    for index, pattern in enumerate(_MIC):
        if pattern.fullmatch(clean):
            return Request("mic", index)
    return None


def valid_list(text: str) -> bool:
    """Accept short labels, not free-form clauses. Unknown input gets a clarification."""
    if len(text) > 120:
        return False
    items = [s.strip() for s in _SEP.split(text)]
    if len(items) > 24 or not any(items):
        return False
    for item in filter(None, items):
        if not re.fullmatch(r"[\u4e00-\u9fff]{1,4}|(?=[A-Za-z0-9_-]*[A-Za-z0-9])[A-Za-z0-9_-]{1,24}", item):
            return False
        if re.match(r"请你|请帮|帮我|给我|顺便|另外|还要|然后|再帮", item):
            return False
    return True


def run_list(steps: list[int], text: str) -> str:
    items: list[str] = []
    for step in steps:
        if step == 3:
            items = _SEP.split(text)
        elif step == 4:
            items = [item.strip() for item in items]
        elif step == 2:
            items = [item for item in items if item]
        elif step == 5:
            items = list(dict.fromkeys(items))
        elif step == 1:
            return "、".join(items)
    return ""


def validated(skill: str, raw: str) -> list | None:
    """Reject arbitrary text, foreign opcodes and structurally ambiguous plans."""
    if not isinstance(raw, str) or len(raw) > 480:
        return None
    try:
        plan = json.loads(raw)
    except (ValueError, RecursionError):
        return None
    if not isinstance(plan, list):
        return None
    if skill == "terms" and plan == TERMS:
        return plan
    if skill == "mic" and len(plan) == 3 and all(
        isinstance(row, list) and all(type(i) is int for i in row) for row in plan
    ):
        if plan[0] == [1, 2, 3] and plan[1] in ([6, 7, 4], [7, 6, 4]) and plan[2] == [5]:
            return plan
    if skill == "list" and all(type(i) is int for i in plan) and sorted(plan) == [1, 2, 3, 4, 5]:
        if plan[:2] == [3, 4] and plan[-1] == 1 and run_list(plan, " b, ,a、b；a\nc") == "b、a、c":
            return plan
    return None


def execute(req: Request, plan: list) -> str:
    if req.skill == "terms":
        label = "上一" if req.index < 0 else "下一"
        name = plan[(plan.index(req.argument) + req.index) % len(plan)]
        return f"{req.argument}的{label}个节气是{name}。"
    if req.skill == "mic":
        return "。".join(STEPS[i] for i in plan[req.index]) + "。"
    return run_list(plan, req.argument)


def key_for(skill: str) -> str:
    return PREFIX + f"skill_{skill}_v{SKILLS[skill].version}"


async def teach(skill: str) -> str:
    return await _isolated_public_task(SKILLS[skill].task)


def inspect_skill(ab: AgentBridgeAdapter, skill: str) -> tuple[str, list | None]:
    """Distinguish a real miss from an inaccessible, stale or revoked entry."""
    now = int(time.time())
    try:
        with closing(sqlite3.connect(Path(ab.db_path).as_uri() + "?mode=ro", uri=True, timeout=.4)) as db:
            row = db.execute("SELECT kind,scope,status,updated_at,content FROM memories WHERE key=?",
                             (key_for(skill),)).fetchone()
    except sqlite3.Error:
        return "unavailable", None
    if not row:
        return "missing", None
    kind, scope, status, updated, raw = row
    if kind != KIND or scope != FAMILY_SHARED_SCOPE or status != "active":
        return "blocked", None
    if type(updated) is not int or not now-TTL <= updated <= now+5:
        return "expired", None
    plan = validated(skill, raw)
    return ("ready", plan) if plan else ("invalid", None)


def publish_skill(ab: AgentBridgeAdapter, skill: str, raw: str) -> bool:
    """Atomic insert only. AB's FTS trigger also indexes the new shared record."""
    plan = validated(skill, raw)
    if not plan:
        return False
    now = int(time.time())
    body = json.dumps(plan, ensure_ascii=False, separators=(",", ":"))
    tags = json.dumps([KIND, "skill", SKILLS[skill].kind, "primary", skill, "v1"])
    try:
        uri = Path(ab.db_path).as_uri() + "?mode=rw"
        with closing(sqlite3.connect(uri, uri=True, timeout=.5)) as db, db:
            inserted = db.execute(
                "INSERT INTO memories(key,kind,scope,content,tags,created_at,updated_at,last_accessed_at) "
                "VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(key) DO NOTHING",
                (key_for(skill), KIND, FAMILY_SHARED_SCOPE, body, tags, now, now, now),
            ).rowcount
    except sqlite3.Error:
        return False
    return inserted == 1 and inspect_skill(ab, skill) == ("ready", plan)


def directory(ab: AgentBridgeAdapter) -> list[dict[str, object]]:
    """Project only reviewed public resources. Never enumerate member records."""
    entries = [
        dict(key=key_for(name), name=s.name, kind=s.kind, version=s.version, example=s.example,
             state=inspect_skill(ab, name)[0], source="primary", measured=True)
        for name, s in SKILLS.items()
    ]
    for spec in STANDARDS:
        entries.append(dict(key=spec.key, name=f"{spec.source}与{spec.target}", kind="conversion",
                            state="ready" if load(ab, spec) else "unavailable", version=1,
                            source="primary", measured=False))
    for spec in catalog():
        entries.append(dict(key=spec.key, name=LESSONS[spec.topic].name if spec.topic in LESSONS else {"remember": "记忆设置", "forget": "撤回偏好", "help": "使用帮助"}[spec.topic],
                            kind=spec.kind, version=1, measured=False, source="reviewed",
                            state="ready" if _record(ab, spec.key) == spec.reviewed() else "unavailable"))
    return entries


class SkillCoach:
    def __init__(self) -> None:
        self.locks = {skill: asyncio.Lock() for skill in SKILLS}

    async def answer(self, ab: AgentBridgeAdapter, store: HouseholdStore, text: str,
                     reserve: Callable[[], bool], *, public: bool = False,
                     anti_patterns: Any | None = None) -> Answer | None:
        clean = text.strip().rstrip("。！？?!")
        if clean in {"你学会了什么", "你有哪些共享技能", "共享技能目录", "你学会了什么新本领"}:
            examples = [item.example for name, item in SKILLS.items()
                        if (await asyncio.to_thread(inspect_skill, ab, name))[0] == "ready"]
            return Answer("可以试着问我，“" + "”、“".join(examples) + "”。" if examples else
                          "暂时没有可用的新技能。", "skill_catalog")
        if _AMBIGUOUS.fullmatch(clean):
            return Answer("是网页播放时听不到声音，还是网页录不到你的声音？", "skill_clarify")
        req = identify_skill(text)
        if not req:
            return None
        if req.skill == "list" and not valid_list(req.argument):
            return Answer("请只发清单，用逗号或顿号分隔。每项用一到四个汉字或英文数字标签，最多 24 项、共 120 字。", "skill_input")
        name = req.skill
        asked = False
        source = "skill_unavailable"
        try:
            async with self.locks[name]:
                status, plan = await asyncio.to_thread(inspect_skill, ab, name)
                if status == "missing" and not public:
                    key = key_for(name)
                    owner = secrets.token_hex(12)
                    if not await asyncio.to_thread(store.claim_skill, key, owner):
                        return Answer("这项技能正在学习或等待重试。", source)
                    try:
                        # Another process may have finished or revoked the skill before the claim.
                        status, plan = await asyncio.to_thread(inspect_skill, ab, name)
                        if status == "missing":
                            if not reserve():
                                return Answer("还没有这项已核验的技能，当前不能求助。", source)
                            asked = True
                            try:
                                raw = await teach(name)
                            except (OSError, TimeoutError, UnicodeError):
                                raw = ""
                            vetoed = (
                                bool(raw)
                                and anti_patterns is not None
                                and await asyncio.to_thread(anti_patterns.check_veto, name, raw) is not None
                            )
                            published = False if vetoed else await asyncio.to_thread(publish_skill, ab, name, raw)
                            if raw and not vetoed and not published and anti_patterns is not None and not validated(name, raw):
                                try:
                                    from .skill_contracts import AntiPattern

                                    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
                                    await asyncio.to_thread(
                                        anti_patterns.record,
                                        AntiPattern(
                                            pattern_id=f"ap_{name}_{digest[:12]}",
                                            skill_id=name,
                                            failure_signature="teacher_validation_failed",
                                            attribution="teacher_output_rejected_by_rubric",
                                            remedy="reject_invalid_plan_and_keep_verified_only",
                                            payload_sha256=digest,
                                        ),
                                    )
                                except Exception:
                                    pass
                            _, plan = await asyncio.to_thread(inspect_skill, ab, name)
                    finally:
                        await asyncio.to_thread(store.finish_skill, key, owner, asked and not plan)
                if not plan:
                    return Answer("这项技能暂时无法通过检查，我不会用未经核实的步骤。", source)
                reply = execute(req, plan)
                source = "primary_skill" if asked else "ab_skill"
                return Answer(reply, source)
        except sqlite3.Error:
            return Answer("本机暂时无法核对学习状态，请稍后再试。", source)
        finally:
            try:
                await asyncio.to_thread(store.record_skill, key_for(name), source == "ab_skill",
                                        asked, source == "primary_skill", "public" if public else "member")
            except sqlite3.Error:
                logger.warning("Skill counters unavailable")
