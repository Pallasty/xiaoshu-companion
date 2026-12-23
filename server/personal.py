"""Decide whether a turn warrants member-local recall, correction or storage."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from .ab_bridge import FAMILY_MEMORY_KIND, AgentBridgeAdapter, is_valid_family_scope
from .memory_policy import durable_fact, preference_id, recall_subject, withdrawal

_LOCK = asyncio.Lock()


def _active(path: str, scope: str) -> list[tuple[str, str, tuple[str, str]]]:
    if not Path(path).is_file():
        return []
    result = []
    with closing(sqlite3.connect(Path(path).as_uri() + "?mode=ro", uri=True, timeout=0.5)) as db:
        for key, body, tags in db.execute(
            "SELECT key,content,tags FROM memories WHERE scope=? AND kind=? AND status='active' "
            "ORDER BY updated_at DESC,key", (scope, FAMILY_MEMORY_KIND)
        ):
            identity = preference_id(body)
            if identity and "local_preference" in json.loads(tags):
                result.append((key, body, identity))
    return result


async def personal_answer(ab: AgentBridgeAdapter, text: str, member: str,
                          role: str, mode: object,
                          bitemporal: object | None = None) -> tuple[str, str] | None:
    """Automatic memory never edits a manual note, a sibling or a shared record."""
    scope = f"family:member:{member}"
    fact = durable_fact(text, role, mode)
    remove = withdrawal(text)
    subject = recall_subject(text)
    if not (fact or remove or subject):
        if text.startswith(("记住", "请记住", "帮我记住", "请帮我记住")):
            return "这句话没有存入长期记忆。只会按你的设置保存简短的兴趣、学习方向或交流偏好。", "history_only"
        return None
    if role not in {"child", "parent"} or not is_valid_family_scope(scope):
        return "请先选择自己的成员身份。", "unavailable"
    async with _LOCK:
        try:
            records = await asyncio.to_thread(_active, ab.db_path, scope)
        except (sqlite3.Error, TypeError, ValueError):
            return "暂时读不到个人偏好，请稍后再试。", "unavailable"
        if subject:
            found = [body for _, body, identity in records if identity[0] == subject]
            if not found:
                return "我还没有记下这类偏好。", "recall_miss"
            return "你之前告诉我，" + "、".join(body.replace("我", "你", 1) for body in found[:3]) + "。", "recall"
        target = remove or preference_id(fact)
        matches = [key for key, _, identity in records if identity == target]
        if remove:
            for key in matches:
                ok, _ = await ab.delete_family_memory(key, allowed_scopes=[scope])
                if not ok:
                    return "没能完整更新这条偏好。", "unavailable"
            if matches:
                if bitemporal is not None and target:
                    try:
                        await asyncio.to_thread(
                            bitemporal.withdraw_fact,
                            scope=scope,
                            category=target[0],
                            topic=target[1],
                        )
                    except Exception:
                        pass
                return "好的，已取消这条自动保存的喜好。", "withdrawn"
            return "没有找到这条自动保存的喜好。", "recall_miss"
        if matches:
            return "这条偏好已经记下了。", "duplicate"
        # An incompatible speaking pace replaces only the same member's auto preference.
        prior = next((key for key, _, identity in records if target and
                      target[0] == identity[0] == "speech"), None)
        ok, _ = await ab.save_family_memory(scope=scope, key=prior, content=fact,
                                             tags=["local_preference"])
        if not ok:
            return "这次没能存入长期记忆。", "unavailable"
        if bitemporal is not None and target:
            try:
                await asyncio.to_thread(
                    bitemporal.record_fact,
                    scope=scope,
                    category=target[0],
                    topic=target[1],
                    content=fact,
                )
            except Exception:
                pass
        return "记好了，" + fact.replace("我", "你", 1) + "。", "updated" if prior else "saved"
