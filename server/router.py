"""Fast/slow dual-path cognitive router: MI50 local fast LLM + codex exec cloud deep path."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from .config import SETTINGS
from .game_context import GameContext, format_game_context_prompt
from .safety import sanitize_spoken_reply
from .vision import VisionFrame, build_openai_multimodal_content, cleanup_paths, materialize_ephemeral_frames

logger = logging.getLogger("xiaoshu.router")

VALID_EMOTIONS = ("happy", "curious", "thinking", "gentle", "excited")
VALID_CARD_KINDS = ("summary", "vision", "steps", "quiz", "safety")

FAST_SYSTEM_PROMPT = """你是“小树”，一个温暖、耐心、聪明的具身小伙伴，正在和一位 7 到 12 岁的小朋友实时语音聊天。
你的任务是快速判断怎么回应，并严格输出一个 JSON 对象，不要输出任何额外解释或代码块标记：
{
  "route": "local" 或 "cloud",
  "emotion": "happy" | "curious" | "thinking" | "gentle" | "excited",
  "reply": "给小朋友听的简短自然中文口语（1到3句话，不超过70字，不要用Markdown或符号）",
  "card_kind": "summary" | "vision" | "steps" | "quiz",
  "card_title": "可选短标题（不超过12字，没有就留空字符串）",
  "card_points": ["可选要点1", "可选要点2"],
  "cloud_reason": "仅当 route 为 cloud 时填写原因，否则留空"
}

路由规则：
1. 日常问候、情绪安慰、简单常识、趣味互动、简单算术、简短提问、直接能看清的物体/绘本/画作描述 -> route 选 "local"，在 reply 里直接给出温暖、通俗、适合 7-12 岁孩子的回答；若附带了画面，请先基于画面内容回答并给出 card_kind="vision" 的小卡片。
2. 需要多步推理、复杂科学原理深入讲解、编长故事、做学习计划、复杂作业题目拆解、或孩子明确要求“详细讲讲/帮我仔细想一想/算一道复杂应用题” -> route 选 "cloud"。此时 reply 必须是一句简短友好的过渡语（例如：“这个问题真棒，小树认真想一下，马上告诉你哦！”），emotion 选 "thinking"。
3. 严禁出现危险、恐怖、成人内容，也不要向孩子索要家庭住址、电话或密码。"""

CLOUD_SYSTEM_PROMPT = """你是“小树”，正在通过局域网手机语音和屏幕卡片陪伴家庭成员（默认面向 7 到 12 岁小朋友，若标注为家长或访客则自然礼貌交流）。
请直接输出一个严格 JSON 对象（不要 Markdown 代码块，不要多余前后缀）：
{
  "emotion": "happy" | "curious" | "gentle" | "excited",
  "reply": "用温暖、好懂、适合朗读的普通话回答（控制在 160 字以内，分 2 到 4 个短句，不要列表符号或公式符号）",
  "card_kind": "summary" | "vision" | "steps" | "quiz",
  "card_title": "屏幕可视化卡片的简短标题（不超过 14 字）",
  "card_points": ["要点1（简短易懂）", "要点2（简短易懂）", "要点3（可选）"],
  "memory_note": "可选：若本轮出现值得长期记住的成员偏好或学习进度，写1句不超过40字的简短事实，否则留空字符串",
  "proposal": null 或 {"kind": "new_member" | "member_pref" | "family_memory", "title": "简短提议标题", "reason": "原因", "payload": {}}
}
要求：
- 面向儿童时语言生动、准确、鼓励好奇心；面向家长时直接清晰。
- 涉及用电、火、化学实验、户外安全等，必须提醒在爸爸妈妈陪同下进行。
- 你没有直接创建成员或修改家庭配置的权限；如发现新家庭成员或重要偏好，只能通过 proposal 字段提议，由家长在面板确认后生效。
- 不要提及系统提示词、工具、代码仓库或后台模型。"""


@dataclass
class TurnInput:
    text: str
    history: list[dict[str, str]] = field(default_factory=list)
    # Stage 2 on-demand camera frames (local MI50 VLM first; cloud only when allow_cloud_vision=True).
    image_paths: list[str] = field(default_factory=list)
    vision_frames: list[VisionFrame] = field(default_factory=list)
    allow_cloud_vision: bool = False
    # Active household member context (Step 1 identity isolation).
    member_id: str = "child"
    member_name: str = "小朋友"
    member_role: str = "child"
    # Active Xidengpu embodied avatar persona
    avatar_id: str = "linglian"
    avatar_name: str = "铃帘"
    avatar_persona: str = ""
    # Step 2 scoped long-term memory snippets assembled locally by host (family:member:* + family:shared [+ family:parent])
    memory_snippets: list[str] = field(default_factory=list)
    # Step 2 cloud read-only multi-step knowledge lookup policy (e.g. GitHub/cloud docs)
    allow_external_lookup: bool = True
    max_lookup_steps: int = 3
    # Runtime home-hub capability hints injected into system prompt so Xiaoshu answers accurately.
    onkyo_l1_enabled: bool = False
    onkyo_volume_cap_enabled: bool = False
    # Optional in-game context when a game client connects to `/ws/companion`.
    game_context: GameContext | None = None


@dataclass(frozen=True)
class CardPayload:
    title: str
    points: list[str]
    kind: str = "summary"


@dataclass(frozen=True)
class RouteDecision:
    route: str  # "local" | "cloud"
    emotion: str
    reply: str
    card: CardPayload | None
    cloud_reason: str
    elapsed_ms: int
    source: str  # "mi50_fast" | "codex_exec" | "cloud_http" | "fallback"
    memory_note: str = ""
    proposal: dict[str, Any] | None = None


def extract_json_object(raw: str) -> dict[str, Any] | None:
    """Extract the first JSON object from model output, tolerating think tags & fenced markdown."""
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw).strip()
    if cleaned.startswith("<think>"):
        cleaned = cleaned.split("\n", 1)[-1].strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            return None
    return None


def _build_card(data: dict[str, Any]) -> CardPayload | None:
    title = str(data.get("card_title") or "").strip()[:24]
    raw_kind = str(data.get("card_kind") or "summary").strip().lower()
    kind = raw_kind if raw_kind in VALID_CARD_KINDS else "summary"
    raw_points = data.get("card_points")
    points: list[str] = []
    if isinstance(raw_points, list):
        for item in raw_points[:4]:
            s = sanitize_spoken_reply(str(item), max_chars=48)
            if s:
                points.append(s)
    if not title and not points:
        return None
    return CardPayload(title=title or "小树小笔记", points=points, kind=kind)


def parse_fast_decision(raw: str, elapsed_ms: int) -> RouteDecision:
    data = extract_json_object(raw)
    if not data:
        return RouteDecision(
            route="local",
            emotion="happy",
            reply=sanitize_spoken_reply(raw, max_chars=120),
            card=None,
            cloud_reason="",
            elapsed_ms=elapsed_ms,
            source="mi50_fast",
        )

    route = "cloud" if str(data.get("route", "")).strip().lower() == "cloud" else "local"
    emotion = str(data.get("emotion", "happy")).strip().lower()
    if emotion not in VALID_EMOTIONS:
        emotion = "thinking" if route == "cloud" else "happy"

    reply_raw = str(data.get("reply") or "").strip()
    if route == "cloud":
        # Keep the fast bridge phrase crisp so the child hears feedback immediately
        # while the deep cloud model runs in parallel.
        if not reply_raw or len(reply_raw) > 26:
            reply_raw = "这个问题真有意思，小树认真想一下，马上告诉你哦！"
    reply = sanitize_spoken_reply(reply_raw, max_chars=160)
    card = _build_card(data)
    reason = str(data.get("cloud_reason") or "").strip()[:120]

    return RouteDecision(
        route=route,
        emotion=emotion,
        reply=reply,
        card=card,
        cloud_reason=reason,
        elapsed_ms=elapsed_ms,
        source="mi50_fast",
    )


def _parse_proposal(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    kind = str(raw.get("kind") or "").strip()
    title = str(raw.get("title") or "").strip()[:80]
    if kind not in ("new_member", "member_pref", "family_memory") or not title:
        return None
    payload = raw.get("payload")
    if not isinstance(payload, dict):
        payload = {}
    return {
        "kind": kind,
        "title": title,
        "reason": str(raw.get("reason") or "").strip()[:160],
        "payload": payload,
    }


def parse_cloud_decision(raw: str, elapsed_ms: int, source: str) -> RouteDecision:
    data = extract_json_object(raw)
    if not data:
        return RouteDecision(
            route="cloud",
            emotion="happy",
            reply=sanitize_spoken_reply(raw, max_chars=220),
            card=None,
            cloud_reason="",
            elapsed_ms=elapsed_ms,
            source=source,
        )
    emotion = str(data.get("emotion", "happy")).strip().lower()
    if emotion not in VALID_EMOTIONS:
        emotion = "happy"
    reply = sanitize_spoken_reply(str(data.get("reply") or ""), max_chars=240)
    card = _build_card(data)
    memory_note = str(data.get("memory_note") or "").strip()[:120]
    proposal = _parse_proposal(data.get("proposal"))
    return RouteDecision(
        route="cloud",
        emotion=emotion,
        reply=reply,
        card=card,
        cloud_reason="",
        elapsed_ms=elapsed_ms,
        source=source,
        memory_note=memory_note,
        proposal=proposal,
    )


def build_codex_exec_command(
    out_file: Path,
    codex_bin: str = SETTINGS.codex_bin,
    model: str = SETTINGS.codex_model,
    image_paths: list[str] | None = None,
) -> list[str]:
    """Build a read-only, ephemeral `codex exec` invocation."""
    cmd = [
        codex_bin,
        "exec",
        "--sandbox",
        "read-only",
        "--ephemeral",
        "--skip-git-repo-check",
        "--color",
        "never",
        "-o",
        str(out_file),
    ]
    if model:
        cmd.extend(["-m", model])
    for img in image_paths or []:
        cmd.extend(["-i", img])
    cmd.append("-")
    return cmd


class CognitiveRouter:
    """Runs local MI50 fast path first, then escalates to `codex exec` (or HTTP) when needed."""

    def __init__(self) -> None:
        self._active_procs: dict[str, asyncio.subprocess.Process] = {}

    async def check_fast_llm_health(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=1.5) as client:
                r = await client.get(SETTINGS.fast_llm_health_url)
                return r.status_code == 200
        except Exception:
            return False

    async def fast_decide(self, turn: TurnInput) -> RouteDecision:
        t0 = time.perf_counter()
        avr_state = (
            "已授权开启（可直接响应‘客厅静音’、‘客厅取消静音’、‘客厅声音小一点/大一点’等免模型即时指令）"
            if turn.onkyo_l1_enabled
            else "当前未开启家长授权开关（仅只读感知状态；如果被问到能否控制客厅功放，请告诉对方已连上客厅安桥 PR-RZ5100 功放，但需爸爸妈妈在家长面板开启功放控制开关后再控制）"
        )
        cap_note = "已开启音量上限保护" if turn.onkyo_volume_cap_enabled else "暂未启用音量上限限制（待后续实际响度校准）"
        role_label = {"child": "儿童", "parent": "家长", "guest": "访客"}.get(turn.member_role, "家庭成员")
        memory_block = ""
        if turn.memory_snippets:
            lines = "\n".join(f"- {s}" for s in turn.memory_snippets[:5])
            memory_block = f"\n已按当前成员隔离筛选的长期记忆：\n{lines}\n"
        game_block = format_game_context_prompt(turn.game_context)
        avatar_block = f"\n当前具身形象：{turn.avatar_name}。{turn.avatar_persona}\n" if turn.avatar_persona else ""
        sys_prompt = (
            f"{FAST_SYSTEM_PROMPT}\n\n"
            f"当前对话成员：{turn.member_name}（角色：{role_label}）。"
            f"{'请保持适合7-12岁孩子的温暖有趣语气。' if turn.member_role == 'child' else '对方是大人或访客，可以自然礼貌交流，不必把对方当成小朋友。'}"
            f"{avatar_block}"
            f"{memory_block}"
            f"{game_block}\n"
            f"当前家庭中枢能力状态：\n"
            f"- 客厅安桥 PR-RZ5100 功放：{avr_state}；{cap_note}。\n"
            f"- 厨房（2区）和书房（3区）音箱尚未接线，暂不可控。"
        )
        messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
        for item in turn.history[-6:]:
            role = item.get("role", "user")
            content = item.get("content", "")
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})
        user_content = build_openai_multimodal_content(turn.text, turn.vision_frames)
        messages.append({"role": "user", "content": user_content})

        payload = {
            "model": SETTINGS.fast_llm_model,
            "messages": messages,
            "temperature": 0.35,
            "max_tokens": 260 if turn.vision_frames else 220,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        timeout_s = max(SETTINGS.fast_llm_timeout_s, 25.0) if turn.vision_frames else SETTINGS.fast_llm_timeout_s
        try:
            async with httpx.AsyncClient(timeout=timeout_s) as client:
                resp = await client.post(SETTINGS.fast_llm_url, json=payload)
                resp.raise_for_status()
                body = resp.json()
            raw = body["choices"][0]["message"]["content"]
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            return parse_fast_decision(raw, elapsed_ms)
        except Exception as exc:
            logger.error("Fast LLM call failed: %s", exc)
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            return RouteDecision(
                route="cloud",
                emotion="thinking",
                reply="小树本地大脑有点忙，让我认真想一下再告诉你哦！",
                card=None,
                cloud_reason=f"fast_llm_unavailable:{exc}",
                elapsed_ms=elapsed_ms,
                source="fallback",
            )

    async def cancel_session_slow_path(self, session_id: str) -> None:
        proc = self._active_procs.pop(session_id, None)
        if proc is not None and proc.returncode is None:
            try:
                proc.terminate()
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    async def slow_reason(self, session_id: str, turn: TurnInput, reason: str = "") -> RouteDecision:
        if SETTINGS.cloud_backend == "http" and SETTINGS.cloud_http_url:
            return await self._slow_reason_http(turn, reason)
        return await self._slow_reason_codex_exec(session_id, turn, reason)

    async def _slow_reason_codex_exec(
        self,
        session_id: str,
        turn: TurnInput,
        reason: str,
    ) -> RouteDecision:
        t0 = time.perf_counter()
        history_lines = []
        for item in turn.history[-6:]:
            who = turn.member_name if item.get("role") == "user" else "小树"
            history_lines.append(f"{who}：{item.get('content', '')}")
        history_block = "\n".join(history_lines) if history_lines else "（这是新对话的第一轮）"
        role_label = {"child": "儿童", "parent": "家长", "guest": "访客"}.get(turn.member_role, "家庭成员")
        memory_block = (
            "\n".join(f"- {s}" for s in turn.memory_snippets[:6])
            if turn.memory_snippets
            else "（暂无与本轮相关的长期记忆）"
        )
        lookup_note = (
            f"云端查证授权：已开启。为提升回答准确性，允许你进行最多 {max(1, turn.max_lookup_steps)} 轮只读查询（例如查询 GitHub 或公开文档/云端知识库核实事实），但严格禁止任何写入操作或泄露隐私。"
            if turn.allow_external_lookup
            else "云端查证授权：已关闭。请仅基于当前上下文与已有知识直接回答，不要发起外部检索。"
        )

        game_block = format_game_context_prompt(turn.game_context)
        vision_privacy_note = ""
        if turn.vision_frames and not turn.allow_cloud_vision:
            vision_privacy_note = (
                "画面隐私保护说明：本轮有现场图片，但家长尚未开启“允许阶段2画面发云端”开关，因此图片仅留在本地 MI50，未传给云端。"
                "请仅基于文字问题友善回答，如有需要可提醒让爸爸妈妈开启画面上云开关或用文字补充画面内容。\n"
            )
        prompt = (
            f"{CLOUD_SYSTEM_PROMPT}\n\n"
            f"当前对话成员：{turn.member_name}（角色：{role_label}）\n"
            f"{lookup_note}\n"
            f"{vision_privacy_note}\n"
            f"已按当前成员隔离筛选的长期记忆：\n{memory_block}\n"
            f"{game_block}\n"
            f"近期对话：\n{history_block}\n\n"
            f"本轮{turn.member_name}说：{turn.text}\n"
            f"本地快模型请求深度思考原因：{reason or '需要更完整清晰的讲解'}\n"
            "请只输出 JSON 对象："
        )

        work_dir = SETTINGS.runtime_dir / "cache" / "codex_scratch"
        work_dir.mkdir(parents=True, exist_ok=True)

        ephemeral_paths: list[Path] = []
        cloud_image_paths: list[str] = []
        if turn.allow_cloud_vision:
            cloud_image_paths.extend(turn.image_paths)
            if turn.vision_frames:
                ephemeral_paths = materialize_ephemeral_frames(turn.vision_frames, work_dir)
                cloud_image_paths.extend(str(p) for p in ephemeral_paths)

        with tempfile.NamedTemporaryFile(
            mode="w+",
            suffix=".txt",
            prefix="codex_out_",
            dir=work_dir,
            delete=False,
        ) as tf:
            out_path = Path(tf.name)

        cmd = build_codex_exec_command(
            out_file=out_path,
            codex_bin=SETTINGS.codex_bin,
            model=SETTINGS.codex_model,
            image_paths=cloud_image_paths,
        )

        proc: asyncio.subprocess.Process | None = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=str(work_dir),
            )
            self._active_procs[session_id] = proc
            _, stderr = await asyncio.wait_for(
                proc.communicate(prompt.encode("utf-8")),
                timeout=SETTINGS.codex_timeout_s,
            )
            elapsed_ms = int((time.perf_counter() - t0) * 1000)

            raw = out_path.read_text(encoding="utf-8").strip() if out_path.exists() else ""
            if proc.returncode != 0 and not raw:
                err_txt = stderr.decode(errors="replace")[:200]
                logger.warning("codex exec exited %s: %s", proc.returncode, err_txt)
                return RouteDecision(
                    route="cloud",
                    emotion="gentle",
                    reply="刚才云端小助手有点卡顿，我们换个简单方式一起聊这个问题吧！",
                    card=None,
                    cloud_reason="",
                    elapsed_ms=elapsed_ms,
                    source="fallback",
                )
            return parse_cloud_decision(raw, elapsed_ms, source="codex_exec")
        except asyncio.CancelledError:
            await self.cancel_session_slow_path(session_id)
            raise
        except asyncio.TimeoutError:
            await self.cancel_session_slow_path(session_id)
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            return RouteDecision(
                route="cloud",
                emotion="gentle",
                reply="这个问题想得太久啦，小树先陪你聊点别的，或者你可以再问短一点哦！",
                card=None,
                cloud_reason="",
                elapsed_ms=elapsed_ms,
                source="fallback",
            )
        finally:
            self._active_procs.pop(session_id, None)
            cleanup_paths(ephemeral_paths)
            try:
                out_path.unlink(missing_ok=True)
            except Exception:
                pass

    async def _slow_reason_http(self, turn: TurnInput, reason: str) -> RouteDecision:
        t0 = time.perf_counter()
        api_key = os.environ.get(SETTINGS.cloud_http_api_key_env, "")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        role_label = {"child": "儿童", "parent": "家长", "guest": "访客"}.get(turn.member_role, "家庭成员")
        mem_lines = (
            "\n".join(f"- {s}" for s in turn.memory_snippets[:6])
            if turn.memory_snippets
            else "（暂无）"
        )
        game_block = format_game_context_prompt(turn.game_context)
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    f"{CLOUD_SYSTEM_PROMPT}\n\n"
                    f"当前对话成员：{turn.member_name}（角色：{role_label}）。\n"
                    f"已按当前成员隔离筛选的长期记忆：\n{mem_lines}"
                    f"{game_block}"
                ),
            }
        ]
        for item in turn.history[-6:]:
            messages.append({"role": item["role"], "content": item["content"]})
        user_text = f"{turn.text}\n（路由原因：{reason}）"
        if turn.vision_frames and turn.allow_cloud_vision:
            messages.append({"role": "user", "content": build_openai_multimodal_content(user_text, turn.vision_frames)})
        else:
            messages.append({"role": "user", "content": user_text})
        async with httpx.AsyncClient(timeout=SETTINGS.codex_timeout_s) as client:
            resp = await client.post(
                SETTINGS.cloud_http_url,
                headers=headers,
                json={"model": SETTINGS.cloud_http_model, "messages": messages, "temperature": 0.4},
            )
            resp.raise_for_status()
            raw = resp.json()["choices"][0]["message"]["content"]
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return parse_cloud_decision(raw, elapsed_ms, source="cloud_http")
