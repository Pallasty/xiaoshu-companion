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
