"""Deterministic intent rules that force tool-needing turns to the cloud Agent.

The local MI50 fast model does not know what tools exist, so it must never answer
questions that need live data or household memory on its own. These rules are
intentionally conservative keyword matches; anything they miss still goes through
the normal fast-path decision.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

INTENT_WEATHER = "weather"
INTENT_MEMORY = "memory"
INTENT_HOME = "home"
INTENT_STORY = "story"

_WEATHER_RE = re.compile(r"天气|下雨|下雪|会不会下|气温|温度|冷不冷|热不热|带伞|晴天|阴天|刮风|台风")
_MEMORY_RE = re.compile(
    r"还记得|记不记得|我喜欢什么|我之前说|我们之前聊|之前聊过|上次我们|之前有没有聊|我的喜好|我之前喜欢"
)
_HOME_RE = re.compile(r"功放状态|设备状态|家里.{0,4}(设备|状态)|客厅.{0,4}(状态|怎么样)|现在.{0,4}功放")
_STORY_RE = re.compile(r"接着.{0,4}故事|上次.{0,4}故事|故事书签|继续讲.{0,4}故事")


@dataclass(frozen=True)
class IntentRoute:
    intent: str
    bridge_reply: str


_BRIDGE_REPLIES = {
    INTENT_WEATHER: "好的，小树帮你看看天气，稍等一下哦！",
    INTENT_MEMORY: "我想想你之前告诉过小树什么，稍等一下哦！",
    INTENT_HOME: "我来看看家里的设备情况，稍等一下哦！",
    INTENT_STORY: "我翻翻上次的故事书签，马上接着讲哦！",
}


def classify_tool_intent(text: str) -> str | None:
    """Return the first matching tool-needing intent, or None for ordinary chat."""
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    if _WEATHER_RE.search(cleaned):
        return INTENT_WEATHER
    if _STORY_RE.search(cleaned):
        return INTENT_STORY
    if _MEMORY_RE.search(cleaned):
        return INTENT_MEMORY
    if _HOME_RE.search(cleaned):
        return INTENT_HOME
    return None


def intent_bridge_reply(intent: str) -> str:
    return _BRIDGE_REPLIES.get(intent, "稍等一下哦，小树想想看！")
