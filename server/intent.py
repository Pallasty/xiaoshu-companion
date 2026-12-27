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

_SELF_STATUS_RE = re.compile(
    r"(?:你|小舒|小树|助手)(?:自己|现在|当前|最新|最近|的|本身|目前|运行|系统)*"
    r"(?:状态|运行情况|运行正常|工作正常|还正常|正常吗|在线吗)"
    r"|(?:你的|小舒的|小树的|本地)(?:模型|系统)(?:是否|现在|当前|还|是不是)?(?:工作正常|正常|在线|可用|状态)"
    r"|(?:家庭系统|家庭服务)(?:的)?(?:状态|运行|正常)",
    re.I,
)
_HOME_OBJECT_RE = re.compile(
    r"设备|家电|功放|终端|平板|传感器|智能灯|空调|电视|"
    r"(?<![a-z])(?:ha|home\s*assistant|mqtt)(?![a-z])", re.I,
)
_HOME_QUERY_RE = re.compile(
    r"哪些|哪个|多少|列出|列表|清单|查看|检查|查一下|查查|看看|看一下|看下|状态|在线|离线|"
    r"连接|连上|接入|访问|可见|看见|看到|发现|正常|怎么样|如何|开着|关着|有没有|有什么",
    re.I,
)
_CONTROL_RE = re.compile(
    r"打开|关闭|开启|关掉|开灯|关灯|调高|调低|调大|调小|静音|切换|删除|添加|绑定|重启|控制|设置",
)
_GENERAL_KNOWLEDGE_RE = re.compile(r"是什么|什么是|原理|故事|视频|百科|推荐买|怎么选购")


def local_status_query(text: str) -> str | None:
    """Recognize read-only questions about the assistant or household devices."""
    cleaned = (text or "").strip()
    if not cleaned or _GENERAL_KNOWLEDGE_RE.search(cleaned):
        return None
    if _SELF_STATUS_RE.search(cleaned) and not _CONTROL_RE.search(cleaned):
        return "assistant_status"
    if _CONTROL_RE.search(cleaned) or not _HOME_OBJECT_RE.search(cleaned):
        return None
    if not _HOME_QUERY_RE.search(cleaned):
        return None
    # Avoid treating unrelated computer/code questions as household inventory.
    household = re.search(
        r"家里|家中|家庭|我家|客厅|厨房|卧室|书房|功放|家电|"
        r"(?<![a-z])(?:ha|home\s*assistant|mqtt)(?![a-z])", cleaned, re.I,
    )
    if not household and re.search(r"代码|脚本|目录|文件夹|电脑|仓库|git|docker|进程", cleaned, re.I):
        return None
    if household or re.search(r"设备|终端|平板|传感器|空调|电视", cleaned):
        return "home_status"
    return None
