"""Local, deterministic promotion of durable preferences. Never persist a model paraphrase."""

from __future__ import annotations

import re

MEMORY_MODES = ("history_only", "explicit", "stable")

# Only closed-vocabulary facts can bypass manual review. Unknown topics stay in history.
_TOPIC = r"(?:恐龙|三角龙|太空|天文|数学|科学|围棋|编程|英语|绘画|钢琴|睡前故事|科幻故事|动物故事)"
RECALL_TOPIC = re.compile(_TOPIC + r"|说慢一点|说快一点|回答短一点|用中文回答")
_FACT = re.compile(
    rf"我(?:一直|平时|最|特别)?(?:喜欢|爱)(?:听|学|看)?{_TOPIC}"
    rf"|我(?:最近)?在(?:学习|练习){_TOPIC}"
    r"|我希望你以后(?:说慢一点|说快一点|回答短一点|用中文回答)"
)
_REQUEST = re.compile(r"^(?:请|帮我|请帮我)?记住[，,:： ]*")


def memory_mode(value: object, role: str) -> str:
    """Guests never auto-save. Children default to an explicit request."""
    if role not in {"parent", "child"}:
        return "history_only"
    if value is None:
        return "explicit" if role == "child" else "stable"
    return str(value) if value in MEMORY_MODES else "history_only"


def durable_fact(text: str, role: str, mode: object) -> str:
    """Extract a single complete first-person statement or decline promotion."""
    policy = memory_mode(mode, role)
    if policy == "history_only":
        return ""
    body, explicit = _REQUEST.subn("", text.strip().rstrip("。！!"))
    if policy == "explicit" and not explicit:
        return ""
    return body if _FACT.fullmatch(body) else ""


def preference_id(fact: str) -> tuple[str, str] | None:
    """Normalize variants without collapsing hobbies into learning progress."""
    if not _FACT.fullmatch(fact) or not (topic := RECALL_TOPIC.search(fact)):
        return None
    if fact.startswith("我希望"):
        return ("speech" if "一点" in fact and "说" in fact else "format", topic[0])
    return ("learning" if "学习" in fact or "练习" in fact else "interest", topic[0])


def withdrawal(text: str) -> tuple[str, str] | None:
    match = re.fullmatch(rf"我(?:不再|已经不|现在不)喜欢({_TOPIC})了?", text.strip().rstrip("。！!"))
    return ("interest", match[1]) if match else None


def recall_subject(text: str) -> str:
    clean = text.strip().rstrip("？?。")
    if re.fullmatch(r"(?:你还记得|还记得|你知道)?我(?:最)?喜欢什么(?:吗)?", clean):
        return "interest"
    if re.fullmatch(r"(?:你还记得|还记得)?我(?:最近)?在(?:学习|练习|学)什么(?:吗)?", clean):
        return "learning"
    return ""


def needs_context(text: str) -> bool:
    """Skip generic chat and unrelated questions. Public lessons bypass personal retrieval."""
    return bool(RECALL_TOPIC.search(text) or re.search(
        r"我(?:的|家|之前|上次|平时|喜欢|在学)|还记得|上次|之前说|家里|客厅|厨房|偏好|按我的", text
    ))
