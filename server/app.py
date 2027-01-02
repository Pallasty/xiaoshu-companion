"""FastAPI + WebSocket real-time server for Xiaoshu Companion (Stage 1)."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import re
import secrets
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .ab_bridge import (
    FAMILY_PARENT_SCOPE,
    FAMILY_SHARED_SCOPE,
    AgentBridgeAdapter,
    allowed_scopes_for,
    is_valid_family_scope,
)
from . import status_relay, xacr
from .asr import LocalAsrEngine, correct_household_terms
from .avatars import AVATARS_BY_ID, AVATAR_CATALOG
from .cloud_agent import (
    DESKTOP_CLI_BACKENDS,
    VALID_CLOUD_BACKENDS,
    HostToolExecutor,
    describe_cloud_backends,
    freehand_params,
    normalize_freehand_params,
    list_available_codex_models,
    normalize_cloud_backend,
    normalize_codex_model,
    record_and_sync_op_logs,
)
from .cn_search import filter_card_links, search_cn_knowledge_and_videos
from .memory_policy import durable_fact, needs_context, recall_subject, withdrawal
from .learning import nominate, private_cue, suggest
from .evidence_bridge import observe_preference_evidence, skill_is_applicable
from .skill_catalog import SkillCoach, directory, identify_skill
from .duflex_policy import choose_output_mode, should_auto_speak
from .bitemporal_memory import BitemporalFamilyMemory, EvidenceAccumulator
from .methods import MethodCoach
from .personal import personal_answer
from .identity import MAX_AGE, VAULT_ERRORS, Decision, FaceVault, Observation, decide
from .portrait import Portrait, extract_vectors
from .verified import LESSONS, Answer, PublicCoach, Resource, identify, mixed_help
from .config import SETTINGS
from .game_context import GameContext, normalize_game_context
from .ha_readonly import ReadonlyHA
from .home_gateway import HomeControlGateway
from .household_store import VALID_UI_PROFILES, HouseholdStore, MemberProfile
from .intent import INTENT_MEMORY, classify_tool_intent, incomplete_utterance, intent_bridge_reply, local_status_query
from . import device_directory, media_registry, node_directory, role_workflows, status_snapshot
from . import turn_diagnostics
from .onkyo_eiscp import OnkyoEiscpClient
from .parent_workspace import query_node_tasks
from .freehand_sessions import FreehandSessions
from .task_broker import HeartbeatClient, TaskClient, member_call
from . import compute_center, task_focus
from .broadcast_receipts import BroadcastReceipts
from .parent_operations import build_operations
from .router import CardPayload, CognitiveRouter, DispatchPlan, RouteDecision, TurnInput, resolve_dispatch_target
from .safety import check_child_input, match_instant_command, split_sentences_for_tts
from .session_kernel import TurnScope
from .skill_contracts import AntiPatternRegistry, SkillContractStore
from .skill_distill import DSkillDistiller, LocalSkillStudent
from threading import get_ident
from .pedagogy_guard import PedagogyGuardState, evaluate_child_turn, filter_child_reply
from .active_speaker import LivingRoomSpeakerResolver
from .proactive_silence import ProactiveCandidate, ProactiveSilenceGovernor
from .nightly_consolidator import NightlyFamilyMemoryConsolidator, enqueue_nightly_proposals
from .north_star_metrics import compute_north_star_snapshot
from .playback import TurnPlayback
from .satellite_hub import SatelliteHub, SatelliteRecord, VALID_SATELLITE_KINDS, VALID_TRUST_TIERS
from .speech_handoff import SpeechHandoff
from .turn_calibration import read_calibration_status
from .turn_detector import build_turn_detector
from .story_director_bridge import FamilyCastRegistry, StoryDirectorBridge
from .creative_studio_bridge import CreativeStudioBridge
from .speaker_id import LocalSpeakerIdEngine
from .tts import AVAILABLE_VOICES, TTS_ENGINE_MODES, LocalMandarinTtsEngine
from .embodied_verify import verify_before_after_frames
from .game_api import build_game_companion_router
from .openai_compat import router as OPENAI_COMPAT_ROUTER
from .rust_media import RUST_MEDIA
from .vision import VisionFrame, parse_ws_images
from .vision_lenses import (
    ALL_VISION_SCENES,
    choose_lenses_with_rsi,
    classify_vision_scene,
    format_lens_badge,
    lens_combo_key,
    warmup_vision_lenses_sync,
)
from .weather import geocode_city, home_location_configured

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("xiaoshu.app")


ADMIN_MEMBER_IDS = frozenset({"dad", "m_170ab32"})
ADMIN_MEMBER_NAMES = frozenset({"cedric", "爸爸"})
DEFAULT_AGENT_WORKSPACE_DIR = "/Data/CascadeProjects/xiaoshu-companion"
ALLOWED_WORKSPACE_PRESETS = (
    "/Data/CascadeProjects/xiaoshu-companion",
    "/Data/CascadeProjects/agent-bridge",
    "/Data/CascadeProjects",
)
ADVANCED_TOKEN_TTL_S = 900.0


def _is_admin_member(member_id: str, member_name: str = "", member_role: str = "") -> bool:
    """Only Cedric / 爸爸 (parent role) may access Advanced Config & desktop agent execution."""
    role = str(member_role or "").strip().lower()
    if role and role != "parent":
        return False
    mid = str(member_id or "").strip().lower()
    mname = str(member_name or "").strip().lower()
    return (mid in ADMIN_MEMBER_IDS) or (mname in ADMIN_MEMBER_NAMES)


def _is_valid_six_digit_passcode(code: str) -> bool:
    return bool(re.fullmatch(r"\d{6}", str(code or "").strip()))


def _hash_advanced_passcode(code: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", code.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return f"pbkdf2_sha256${salt}${dk.hex()}"


def _verify_advanced_passcode(code: str, stored_hash: str) -> bool:
    raw = str(stored_hash or "").strip()
    parts = raw.split("$")
    if len(parts) != 3 or parts[0] != "pbkdf2_sha256":
        return False
    _, salt, expected_hex = parts
    dk = hashlib.pbkdf2_hmac("sha256", str(code or "").encode("utf-8"), salt.encode("utf-8"), 120_000)
    return hmac.compare_digest(dk.hex(), expected_hex)


@dataclass
class ParentControls:
    """Parent-configurable runtime policy (inspired by opensky + freefall consent)."""

    cloud_mode: str = "hybrid"  # "hybrid" (MI50 + cloud) | "offline" (local MI50 only)
    cloud_backend: str = normalize_cloud_backend(SETTINGS.cloud_backend)
    codex_model: str = normalize_codex_model(SETTINGS.codex_model)  # e.g. "gpt-6.3-astra" | "gpt-6.2-sol"
    vision_cloud_consent: bool = False  # Must be explicitly opted in before Stage 2 sends frames to cloud
    onkyo_l1_enabled: bool = False  # Must be explicitly opted in before sending L1 AVR commands
    onkyo_ducking_enabled: bool = True  # Auto lower Living Room AVR while Xiaoshu speaks (requires L1)
    home_l1_enabled: bool = False  # Stage B: Parent gate for non-AVR L1 home devices (HA/MQTT lights/scenes)
    cloud_lookup_enabled: bool = SETTINGS.cloud_allow_external_lookup  # Allow cloud agent multi-step read-only lookups (GitHub/docs)
    voiceprint_enabled: bool = False  # Parent-gated local-only speaker recognition (off by default)
    family_daily_mode: bool = True  # Daily chat only; raw history, L2 and CLI retain separate grants.
    tts_engine_mode: str = "kokoro"  # "kokoro" | "dual_story" | "omnivoice"
    cloud_turn_budget: int = SETTINGS.cloud_turn_budget
    # CLI runtime parameters (human-friendly parent controls)
    codex_reasoning_effort: str = SETTINGS.codex_reasoning_effort  # "low" | "medium" | "high"
    codex_timeout_s: int = int(SETTINGS.codex_timeout_s)  # 30..180s
    codex_ephemeral: bool = True  # isolated ephemeral session per turn
    freehand: dict[str, Any] = field(default_factory=freehand_params)
    cursor_cli_model: str = SETTINGS.cursor_cli_model or "auto"
    cursor_cli_timeout_s: int = int(SETTINGS.cursor_cli_timeout_s)  # 30..180s
    cursor_cli_mode: str = "ask"  # "ask" | "plan"
    # Advanced-gated desktop agent execution & MCP permissions (Cedric / 爸爸 only)
    codex_sandbox_mode: str = "read-only"  # "read-only" | "workspace-write" | "danger-full-access"
    codex_trust_mcp: bool = False
    cursor_exec_mode: str = "ask"  # "ask" | "plan" | "agent_safe" | "agent_force"
    cursor_approve_mcps: bool = False
    agent_workspace_dir: str = DEFAULT_AGENT_WORKSPACE_DIR

    def cli_params_dict(self) -> dict[str, Any]:
        return {
            "codex_reasoning_effort": self.codex_reasoning_effort,
            "codex_timeout_s": self.codex_timeout_s,
            "codex_ephemeral": self.codex_ephemeral,
            **self.freehand,
            "cursor_cli_model": self.cursor_cli_model,
            "cursor_cli_timeout_s": self.cursor_cli_timeout_s,
            "cursor_cli_mode": self.cursor_cli_mode,
            "codex_sandbox_mode": self.codex_sandbox_mode,
            "codex_trust_mcp": self.codex_trust_mcp,
            "cursor_exec_mode": self.cursor_exec_mode,
            "cursor_approve_mcps": self.cursor_approve_mcps,
            "agent_workspace_dir": self.agent_workspace_dir,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "cloud_mode": self.cloud_mode,
            "cloud_backend": self.cloud_backend,
            "codex_model": self.codex_model,
            "vision_cloud_consent": self.vision_cloud_consent,
            "onkyo_l1_enabled": self.onkyo_l1_enabled,
            "onkyo_ducking_enabled": self.onkyo_ducking_enabled,
            "home_l1_enabled": self.home_l1_enabled,
            "cloud_lookup_enabled": self.cloud_lookup_enabled,
            "voiceprint_enabled": self.voiceprint_enabled,
            "family_daily_mode": self.family_daily_mode,
            "tts_engine_mode": self.tts_engine_mode,
            "cloud_turn_budget": self.cloud_turn_budget,
            **self.cli_params_dict(),
        }


@dataclass
class RuntimeMeter:
    """Lightweight time/context/budget meter (inspired by FreeHand)."""

    asr_samples_ms: deque[int] = field(default_factory=lambda: deque(maxlen=30))
    fast_llm_samples_ms: deque[int] = field(default_factory=lambda: deque(maxlen=30))
    cloud_llm_samples_ms: deque[int] = field(default_factory=lambda: deque(maxlen=30))
    tts_samples_ms: deque[int] = field(default_factory=lambda: deque(maxlen=30))
    cloud_calls_used: int = 0
    instant_commands: int = 0

    @staticmethod
    def _avg(samples: deque[int]) -> int:
        return int(sum(samples) / len(samples)) if samples else 0

    def snapshot(self, budget: int, context_turns: int = 0) -> dict[str, Any]:
        return {
            "asr_avg_ms": self._avg(self.asr_samples_ms),
            "fast_llm_avg_ms": self._avg(self.fast_llm_samples_ms),
            "cloud_llm_avg_ms": self._avg(self.cloud_llm_samples_ms),
            "tts_avg_ms": self._avg(self.tts_samples_ms),
            "cloud_calls_used": self.cloud_calls_used,
            "cloud_turn_budget": budget,
            "instant_commands": self.instant_commands,
            "context_turns": context_turns,
        }


@dataclass(frozen=True)
class PreferenceDraft:
    """One closed-vocabulary explicit request; not a grant, transcript or saved fact."""
    fact: str = field(repr=False)
    observation: Observation = field(repr=False)
    deadline: float


@dataclass
class SessionRecord:
    session_id: str
    device_name: str = "mobile-node"
    member_id: str = SETTINGS.default_member_id
    member_name: str = "小朋友"
    member_role: str = "child"
    voice: str = SETTINGS.tts_voice
    tts_speed: float = SETTINGS.tts_speed
    created_at: float = field(default_factory=time.time)
    last_active_at: float = field(default_factory=time.time)
    turn_seq: int = 0
    state: str = "idle"
    history: list[dict[str, str]] = field(default_factory=list)
    last_reply: str = ""
    last_emotion: str = "happy"
    game_context: GameContext | None = None
    homework_look: bool = False
    avatar_id: str = "xiaoshu"
    active_task: asyncio.Task[None] | None = None
    last_routing_log_id: int = 0
    last_focus_answer: task_focus.LastAnswer | None = field(default=None, repr=False)
    last_public_topic: str = ""
    public_lesson: str = ""
    public_lesson_until: float = 0.0
    draft: PreferenceDraft | None = field(default=None, repr=False)
    draft_timer: asyncio.TimerHandle | None = field(default=None, repr=False)
    expiry: asyncio.TimerHandle | None = field(default=None, repr=False)
    observation: Observation | None = field(default=None, repr=False)
    portrait: Portrait = field(default_factory=Portrait, repr=False)
    privacy_locked: bool = False
    socket: WebSocket | None = field(default=None, repr=False, compare=False)
    private_member: str = ""
    private_until: float = 0.0
    history_token: str = field(default="", repr=False)
    admin_header: str = field(default="", repr=False)
    body_id: str = ""
    satellite_kind: str = "pad"
    satellite_room: str = ""
    satellite_public_only: bool = False
    terminal_registered: bool = False
    terminal_browser_key: str = field(default="", repr=False)
    shared_terminal_seen: bool = False
    satellite_dnd: bool = False
    satellite_idle_screensaver: bool = False
    satellite: SatelliteRecord | None = field(default=None, repr=False, compare=False)
    relay: status_relay.Relay | None = field(default=None, repr=False, compare=False)
    playback_receipts: bool = False
    playback: TurnPlayback | None = field(default=None, repr=False, compare=False)
    turn: TurnScope = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.turn = TurnScope(self.session_id, self.member_id, self.turn_seq)

    def abort_playback(self) -> str | None:
        pb = self.playback
        if pb is None:
            return None
        was_dispatched = pb.state.value == "dispatched"
        pid = pb.playback_id
        pb.abort()
        return pid if (was_dispatched and pb.receipts) else None

    def owns(self, turn: TurnScope) -> bool:
        """Check the exact binding, irrevocably closing it on observed grant expiry."""
        if not (turn is self.turn and turn.active and turn.turn_id == self.turn_seq
                and turn.member_id == self.member_id and turn.session_id == self.session_id):
            return False
        # An in-flight private turn can outlive its grant without any new WS input.
        if self.private_grant_expired():
            self.abort_playback()
            turn.close()
            return False
        return True

    def private_grant_expired(self) -> bool:
        return bool(self.private_member or self.admin_header) and not self.authorized()

    def advance_turn(self) -> None:
        """Revoke synchronously, before waiting for any cancellation callbacks."""
        self.abort_playback()
        self.turn.close()
        self.turn_seq += 1
        self.turn = TurnScope(self.session_id, self.member_id, self.turn_seq)

    def keep_draft(self, draft: PreferenceDraft) -> None:
        self.clear_draft()
        self.draft = draft
        self.draft_timer = asyncio.get_running_loop().call_later(
            max(0, draft.deadline - time.monotonic()), self.clear_draft)

    def clear_draft(self) -> None:
        self.draft = None
        if self.draft_timer:
            self.draft_timer.cancel()
            self.draft_timer = None

    def set_observation(self, observed: Observation | None) -> None:
        if self.expiry:
            self.expiry.cancel()
            self.expiry = None
        self.observation = observed
        if observed and observed.matches:
            def expire() -> None:
                if self.observation is observed:
                    self.observation = Observation({}, self.member_id)
                self.expiry = None
            self.expiry = asyncio.get_running_loop().call_later(MAX_AGE, expire)

    def authorized(self) -> bool:
        if self.satellite_public_only:
            return False
        return bool((self.private_member == self.member_id and self.private_until > time.monotonic())
                    or RUNTIME.verify_advanced_token(self.admin_header))

    def daily_access(self, *, family_daily_mode: bool = False) -> bool:
        """L0 everyday companion access (turns/tone/own-memory) without elevating L2/CLI privileges."""
        if self.satellite_public_only:
            return False
        if self.authorized():
            return True
        return bool(family_daily_mode and not self.privacy_locked and self.member_role in {"child", "parent"})



class CompanionRuntime:
    """Holds shared Stage 1.5 engines, household store, parent controls, and runtime telemetry."""

    def __init__(self) -> None:
        self.asr = LocalAsrEngine()
        self.tts = LocalMandarinTtsEngine()
        self.speaker_id = LocalSpeakerIdEngine()
        self.router = CognitiveRouter()
        self.ab = AgentBridgeAdapter()
        self.coach = PublicCoach()
        self.methods = MethodCoach()
        self.skills = SkillCoach()
        self.pedagogy_state = PedagogyGuardState()
        self.onkyo = OnkyoEiscpClient()
        self.freehand_sessions = FreehandSessions.configured()
        self.heartbeat_client: HeartbeatClient | None = None
        self.ha_readonly = ReadonlyHA.configured()
        self.home_gateway = HomeControlGateway(
            onkyo=self.onkyo,
            ha_url=SETTINGS.home_assistant_url,
            ha_token_env=SETTINGS.home_assistant_token_env,
            mqtt_broker=SETTINGS.mqtt_broker,
        )
        self.satellite_hub = SatelliteHub(lease_clock=time.monotonic)
        self.playback_timeout_s: float = 90.0
        self._speech_handoff: SpeechHandoff | None = None
        self._speech_hub: SatelliteHub | None = None
        self._speech_thread: int = 0
        self.satellite_sockets: dict[str, WebSocket] = {}
        self.broadcast_receipts = BroadcastReceipts()
        self.store = HouseholdStore(
            SETTINGS.household_db_path,
            retention_days=SETTINGS.raw_history_retention_days,
        )
        self.skill_contracts = SkillContractStore(self.store.db_path)
        self.skill_anti_patterns = AntiPatternRegistry(self.store.db_path)
        self.skill_distiller = DSkillDistiller(self.skill_contracts, self.skill_anti_patterns)
        self.skill_student = LocalSkillStudent(self.skill_contracts)
        self.router._distilled_student = self.skill_student
        self.bitemporal = BitemporalFamilyMemory(self.store.db_path)
        self.evidence = EvidenceAccumulator(self.store.db_path)
        self.turn_detector_model, self.turn_detector_status = build_turn_detector()
        self.active_speaker = LivingRoomSpeakerResolver()
        self.proactive_silence = ProactiveSilenceGovernor()
        self.nightly_consolidator = NightlyFamilyMemoryConsolidator(self.store.db_path)
        self.story_director = StoryDirectorBridge(
            family_cast=FamilyCastRegistry(SETTINGS.runtime_dir / "story_cast.json"),
        )
        self.creative_studio = CreativeStudioBridge(SETTINGS.runtime_dir / "creative_workspace")
        self.controls = ParentControls()
        vp_saved = self.store.get_setting("voiceprint_enabled", "").strip().lower()
        if vp_saved in ("1", "true", "yes"):
            self.controls.voiceprint_enabled = True
        elif vp_saved in ("0", "false", "no"):
            self.controls.voiceprint_enabled = False
        elif self.store.voiceprint_counts():
            # Restore enabled state automatically if parent already enrolled local voiceprints
            self.controls.voiceprint_enabled = True
        fdm_saved = self.store.get_setting("family_daily_mode", "").strip().lower()
        if fdm_saved in ("1", "true", "yes"):
            self.controls.family_daily_mode = True
        elif fdm_saved in ("0", "false", "no"):
            self.controls.family_daily_mode = False
        tts_mode_saved = self.store.get_setting("tts_engine_mode", "").strip().lower()
        if tts_mode_saved in TTS_ENGINE_MODES:
            self.controls.tts_engine_mode = tts_mode_saved
        # Restore persisted CLI runtime parameters if present
        raw_cli = self.store.get_setting("cli_params_json", "").strip()
        if raw_cli:
            try:
                cp = json.loads(raw_cli)
                if isinstance(cp, dict):
                    self.controls.freehand.update(normalize_freehand_params(cp))
                    if cp.get("codex_reasoning_effort") in ("low", "medium", "high"):
                        self.controls.codex_reasoning_effort = cp["codex_reasoning_effort"]
                    if "codex_timeout_s" in cp:
                        self.controls.codex_timeout_s = max(15, min(180, int(cp["codex_timeout_s"])))
                    if "codex_ephemeral" in cp:
                        self.controls.codex_ephemeral = bool(cp["codex_ephemeral"])
                    if isinstance(cp.get("cursor_cli_model"), str) and cp["cursor_cli_model"].strip():
                        self.controls.cursor_cli_model = cp["cursor_cli_model"].strip()[:64]
                    if "cursor_cli_timeout_s" in cp:
                        self.controls.cursor_cli_timeout_s = max(15, min(180, int(cp["cursor_cli_timeout_s"])))
                    if cp.get("cursor_cli_mode") in ("ask", "plan"):
                        self.controls.cursor_cli_mode = cp["cursor_cli_mode"]
                    if cp.get("codex_sandbox_mode") in ("read-only", "workspace-write", "danger-full-access"):
                        self.controls.codex_sandbox_mode = cp["codex_sandbox_mode"]
                    if "codex_trust_mcp" in cp:
                        self.controls.codex_trust_mcp = bool(cp["codex_trust_mcp"])
                    if cp.get("cursor_exec_mode") in ("ask", "plan", "agent_safe", "agent_force"):
                        self.controls.cursor_exec_mode = cp["cursor_exec_mode"]
                    if "cursor_approve_mcps" in cp:
                        self.controls.cursor_approve_mcps = bool(cp["cursor_approve_mcps"])
                    if isinstance(cp.get("agent_workspace_dir"), str) and cp["agent_workspace_dir"].strip():
                        self.controls.agent_workspace_dir = cp["agent_workspace_dir"].strip()[:240]
            except Exception:
                pass
        self.advanced_tokens: dict[str, tuple[str, float]] = {}
        self.member_attempts: deque[float] = deque()
        self.meter = RuntimeMeter()
        self.sessions: dict[str, SessionRecord] = {}
        self.recent_turns: deque[dict[str, Any]] = deque(maxlen=30)
        self.stats = {
            "total_turns": 0,
            "local_routes": 0,
            "cloud_routes": 0,
            "instant_commands": 0,
            "vision_turns": 0,
            "safety_stops": 0,
            "safety_blocks": 0,
        }
        self.started_at = time.time()

    def speech(self) -> SpeechHandoff:
        """Single household SpeechHandoff bound to the active event-loop thread and hub."""
        tid = get_ident()
        if (self._speech_handoff is None
                or self._speech_hub is not self.satellite_hub
                or self._speech_thread != tid):
            self._speech_handoff = SpeechHandoff(
                ttl_s=max(1.0, float(self.playback_timeout_s)),
                hub=self.satellite_hub,
            )
            self._speech_hub = self.satellite_hub
            self._speech_thread = tid
        return self._speech_handoff

    def issue_advanced_token(self, member_id: str) -> tuple[str, int]:
        now = time.time()
        for expired, (_, until) in list(self.advanced_tokens.items()):
            if until <= now:
                self.revoke_advanced_token(expired)
        tok = secrets.token_urlsafe(24)
        self.advanced_tokens[tok] = (member_id, now + ADVANCED_TOKEN_TTL_S)
        return tok, int(ADVANCED_TOKEN_TTL_S)

    def verify_advanced_token(self, token: str | None) -> str | None:
        tok = str(token or "").strip()
        if not tok:
            return None
        entry = self.advanced_tokens.get(tok)
        if not entry:
            return None
        member_id, expires_at = entry
        now = time.time()
        if expires_at <= now:
            self.revoke_advanced_token(tok)
            return None
        return member_id

    def revoke_advanced_token(self, token: str | None):
        """Remove the local token synchronously; notify the broker without blocking the event loop."""
        tok = str(token or "").strip()
        entry = self.advanced_tokens.pop(tok, None)
        if entry and isinstance(self.freehand_sessions, TaskClient):
            clients = [self.freehand_sessions]
            if self.heartbeat_client is not None:
                clients.append(self.heartbeat_client)
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                for client in clients:
                    client.revoke(entry[0], tok)
            else:
                # Schedule both before awaiting either. A missing ack is not a confirmed revocation.
                jobs = [loop.run_in_executor(None, c.revoke, entry[0], tok) for c in clients]

                async def acknowledged():
                    results = await asyncio.gather(*jobs, return_exceptions=True)
                    return all(result is True for result in results)

                return loop.create_task(acknowledged())
        return None

    async def warmup(self) -> None:
        logger.info("Warming up local ASR, speaker ID, Kokoro Mandarin TTS, and CPU vision lenses...")
        await asyncio.gather(
            self.asr.warmup(),
            self.tts.warmup(),
            self.speaker_id.warmup(),
            asyncio.to_thread(warmup_vision_lenses_sync),
        )
        ab_status = await self.ab.get_status()
        fast_ok = await self.router.check_fast_llm_health()
        logger.info(
            "Stage 1 runtime ready (fast_llm=%s, ab=%s, cloud=%s)",
            fast_ok,
            ab_status.reachable,
            SETTINGS.cloud_backend,
        )


node_directory.check_windows_boundary()
RUNTIME = CompanionRuntime()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    node_directory.check_windows_boundary()
    if SETTINGS.web_dir.exists():
        logger.info("Serving mobile PWA from %s", SETTINGS.web_dir)
    # Optional eager warmup (skip in unit tests via env var).
    import os

    if os.environ.get("XIAOSHU_SKIP_WARMUP", "0") != "1":
        asyncio.create_task(RUNTIME.warmup())
    async def expire_history() -> None:
        while True:
            await asyncio.sleep(3600)
            try:
                await asyncio.to_thread(RUNTIME.store.purge_expired_turns)
                await asyncio.to_thread(turn_diagnostics.purge, RUNTIME.store)
            except Exception as exc:
                logger.error("History expiration failed (%s)", type(exc).__name__)

    cleanup = asyncio.create_task(expire_history())
    try:
        yield
    finally:
        cleanup.cancel()
        await asyncio.gather(cleanup, return_exceptions=True)


app = FastAPI(title="Xiaoshu Companion Stage 1", lifespan=lifespan)


_LAN_CORS_ORIGIN_RE = re.compile(
    r"^(?:null|https?://(?:localhost|127\.0\.0\.1|\[::1\]|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
    r"192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3}|"
    r"100\.\d{1,3}\.\d{1,3}\.\d{1,3}|[a-zA-Z0-9-]+\.local)(?::\d{1,5})?)$"
)


def _is_allowed_game_cors_origin(origin: str) -> bool:
    if not origin:
        return False
    return bool(_LAN_CORS_ORIGIN_RE.fullmatch(origin.strip()))


@app.middleware("http")
async def _no_stale_static_cache(request: Request, call_next):
    path = request.url.path.rstrip("/")
    is_game_api_or_sdk = path.startswith("/api/v1/companion") or path.startswith("/sdk")
    origin = request.headers.get("Origin", "")
    cors_allowed = is_game_api_or_sdk and _is_allowed_game_cors_origin(origin)
    if cors_allowed and request.method == "OPTIONS":
        return Response(
            status_code=204,
            headers={
                "Access-Control-Allow-Origin": origin,
                "Access-Control-Allow-Methods": "GET, POST, DELETE, OPTIONS",
                "Access-Control-Allow-Headers": "Content-Type, Authorization, X-Companion-Token",
                "Access-Control-Max-Age": "600",
                "Vary": "Origin",
            },
        )
    protected = (path.startswith(("/api/household/", "/api/parent/freehand/", "/api/parent/router/")) or path in {
        "/api/home/action", "/api/home/onkyo/control", "/api/parent/location",
        "/api/parent/status", "/api/parent/node_tasks", "/api/parent/advanced/member_policies",
        "/api/parent/memory/nightly_consolidate", "/api/parent/proactive/evaluate",
        "/api/parent/north_star", "/api/parent/skills/distillation",
    })
    history_grant = request.headers.get("X-Member-Token", "")
    req_mid = request.query_params.get("member_id", "")
    own_history = (path == "/api/household/history" and request.method == "GET"
                   and bool(history_grant) and history_grant.isascii() and any(
                       entry.private_member == req_mid == entry.member_id
                       and entry.private_until > time.monotonic()
                       and secrets.compare_digest(entry.history_token, history_grant)
                       for entry in RUNTIME.sessions.values()
                   ))
    # Selecting a member is not proof of permission to export their raw history.
    daily_self_prefs = False
    if RUNTIME.controls.family_daily_mode and request.method == "POST" and path.startswith("/api/household/members/") and path.endswith("/ai_prefs"):
        mid_seg = path[len("/api/household/members/"):-len("/ai_prefs")].strip("/")
        m_obj = RUNTIME.store.get_member(mid_seg)
        if m_obj is not None and m_obj.role in {"child", "parent"} and not _privacy_locked(mid_seg):
            daily_self_prefs = True
    if protected and not own_history and not daily_self_prefs and not RUNTIME.verify_advanced_token(request.headers.get("X-Advanced-Token")):
        if path == "/api/household/members" and request.method == "GET":
            return JSONResponse({"members": _members_payload()}, headers={"Cache-Control": "no-store"})
        return JSONResponse({"ok": False, "error": "advanced_unlock_required"}, status_code=403)
    request.state.member_history = own_history
    resp = await call_next(request)
    if cors_allowed:
        resp.headers["Access-Control-Allow-Origin"] = origin
        resp.headers["Vary"] = "Origin"
    if protected:
        resp.headers["Cache-Control"] = "no-store"
    if path == "/" or path.endswith((".js", ".css")):
        resp.headers["Cache-Control"] = "no-cache, must-revalidate"
    return resp


GAME_COMPANION_ROUTER, GAME_SESSION_REGISTRY = build_game_companion_router(RUNTIME)
app.include_router(GAME_COMPANION_ROUTER)
app.include_router(OPENAI_COMPAT_ROUTER)

if SETTINGS.web_dir.exists():
    app.mount("/static", StaticFiles(directory=str(SETTINGS.web_dir)), name="static")
    _sdk_dir = SETTINGS.web_dir / "sdk"
    if _sdk_dir.exists():
        app.mount("/sdk", StaticFiles(directory=str(_sdk_dir), html=True), name="sdk")


def _asset_version(filename: str) -> str:
    p = SETTINGS.web_dir / filename
    try:
        return str(int(p.stat().st_mtime))
    except OSError:
        return "1"


def _card_to_dict(
    card: CardPayload | None,
    *,
    allow_cn: bool = True,
    allow_overseas: bool = False,
    child_safe_only: bool = False,
    allowed_sites: list[str] | None = None,
) -> dict[str, Any] | None:
    if card is None:
        return None
    return {
        "title": card.title,
        "points": card.points,
        "kind": card.kind,
        "links": filter_card_links(
            card.links,
            max_items=6,
            allow_cn=allow_cn,
            allow_overseas=allow_overseas,
            child_safe_only=child_safe_only,
            allowed_sites=allowed_sites,
        ),
    }


def _merge_card_with_cn_links(
    card: CardPayload | None,
    cn_links: list[dict[str, str]],
    *,
    fallback_title: str = "延伸阅读与推荐视频",
    allow_cn: bool = True,
    allow_overseas: bool = False,
    child_safe_only: bool = False,
    allowed_sites: list[str] | None = None,
) -> CardPayload | None:
    """Attach verified resource links onto a reply card respecting domestic/overseas/child-safe policy."""
    clean_extra = filter_card_links(
        cn_links,
        max_items=6,
        allow_cn=allow_cn,
        allow_overseas=allow_overseas,
        child_safe_only=child_safe_only,
        allowed_sites=allowed_sites,
    )
    if not clean_extra:
        return card
    existing = list(card.links) if card is not None else []
    merged_links = filter_card_links(
        existing + clean_extra,
        max_items=6,
        allow_cn=allow_cn,
        allow_overseas=allow_overseas,
        child_safe_only=child_safe_only,
        allowed_sites=allowed_sites,
    )
    if card is None:
        return CardPayload(title=fallback_title, points=[], kind="summary", links=merged_links)
    return CardPayload(title=card.title, points=card.points, kind=card.kind, links=merged_links)


_TERMINAL_COOKIE = "xiaoshu_terminal"
_SHARED_TERMINALS_SETTING = "shared_terminal_restrictions_json"


def _terminal_browser_key(cookie: str | None) -> str:
    value = str(cookie or "")
    if not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", value):
        return ""
    return "browser:" + hashlib.sha256(value.encode("ascii")).hexdigest()


def _load_shared_terminals() -> set[str] | None:
    raw = RUNTIME.store.get_setting(_SHARED_TERMINALS_SETTING, "")
    if not raw:
        return set()
    try:
        data = json.loads(raw)
        if not isinstance(data, list) or any(not isinstance(x, str) for x in data):
            return None
        return set(data)
    except ValueError:
        return None


@app.get("/")
async def serve_index(request: Request):
    html = (SETTINGS.web_dir / "index.html").read_text(encoding="utf-8")
    if HeartbeatClient.enabled(RUNTIME.freehand_sessions):
        html = html.replace('id="hbOpen" hidden', 'id="hbOpen"')
    css_v = _asset_version("styles.css")
    js_v = _asset_version("app.js")
    html = html.replace('href="/static/styles.css"', f'href="/static/styles.css?v={css_v}"')
    html = html.replace('src="/static/app.js"', f'src="/static/app.js?v={js_v}"')
    exp_css_v = _asset_version("experience-ui.css")
    exp_js_v = _asset_version("experience-ui.js")
    html = html.replace('href="/static/experience-ui.css"', f'href="/static/experience-ui.css?v={exp_css_v}"')
    html = html.replace('src="/static/experience-ui.js"', f'src="/static/experience-ui.js?v={exp_js_v}"')
    for asset in ("home-operations.js", "home-operations.css", "broadcast.js", "status-relay.js"):
        html = html.replace(f'"/static/{asset}"', f'"/static/{asset}?v={_asset_version(asset)}"')
    role_js_v = _asset_version("role-workflows.js")
    html = html.replace('src="/static/role-workflows.js"', f'src="/static/role-workflows.js?v={role_js_v}"')
    response = HTMLResponse(
        content=html,
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )
    cookie = request.cookies.get(_TERMINAL_COOKIE, "")
    if not _terminal_browser_key(cookie):
        cookie = secrets.token_urlsafe(32)
    response.set_cookie(
        _TERMINAL_COOKIE, cookie, max_age=365 * 24 * 3600,
        httponly=True, samesite="strict", secure=request.url.scheme == "https", path="/",
    )
    return response


@app.get("/manifest.json")
async def serve_manifest():
    return FileResponse(SETTINGS.web_dir / "manifest.json", media_type="application/manifest+json")


@app.get("/healthz")
async def healthz():
    fast_ok = await RUNTIME.router.check_fast_llm_health()
    ab = await RUNTIME.ab.get_status()
    return JSONResponse(
        {
            "ok": True,
            "fast_llm_ok": fast_ok,
            "cloud_backend": RUNTIME.controls.cloud_backend,
            "cloud_backends": describe_cloud_backends(RUNTIME.controls.codex_model, RUNTIME.controls.freehand, public=True),
            "ab_connected": ab.reachable,
            "resident_name": ab.resident_name,
            "family_memory_ready": await asyncio.to_thread(RUNTIME.ab.memory_ready),
            "local_model": SETTINGS.fast_llm_model if SETTINGS.fast_2b_enabled else SETTINGS.local_qwen4_model,
            "active_sessions": len(RUNTIME.sessions),
        }
    )


@app.get("/api/home/onkyo")
async def home_onkyo_status(refresh: bool = False):
    """L0 read-only status for Onkyo PR-RZ5100 multi-zone AVR (Living Room / Kitchen / Study)."""
    snap = await RUNTIME.onkyo.get_status(force=refresh, l1_enabled=RUNTIME.controls.onkyo_l1_enabled)
    return JSONResponse(snap.to_dict())


@app.post("/api/home/onkyo/control")
async def home_onkyo_control(payload: dict[str, Any] = Body(...)):
    """Parent-gated L1 reversible control for Onkyo PR-RZ5100 (hard volume cap enforced)."""
    action = str(payload.get("action") or "").strip()
    zone_id = str(payload.get("zone_id") or "main").strip()
    value = payload.get("value")
    res = await RUNTIME.onkyo.execute_l1(
        action,
        zone_id=zone_id,
        value=value,
        l1_enabled=RUNTIME.controls.onkyo_l1_enabled,
    )
    status_code = 200 if res.ok else 403 if not RUNTIME.controls.onkyo_l1_enabled else 400
    return JSONResponse(res.to_dict(), status_code=status_code)


@app.get("/api/avatars")
async def get_avatars_catalog():
    """List all embodied avatars (classic presets + all 9 Xidengpu Lotus Friends)."""
    return JSONResponse({"ok": True, "avatars": [dict(p) for p in AVATAR_PRESETS]})


@app.get("/api/home/devices")
async def home_gateway_devices():
    """Stage B unified L0 read-only inventory across local home adapters (Onkyo, HA, MQTT)."""
    inv = await RUNTIME.home_gateway.list_devices_l0(
        onkyo_l1_enabled=RUNTIME.controls.onkyo_l1_enabled,
        home_l1_enabled=RUNTIME.controls.home_l1_enabled,
    )
    return JSONResponse({"ok": True, **inv})


@app.get("/api/parent/device-directory")
async def parent_device_directory(request: Request):
    grant = request.headers.get("X-Advanced-Token")

    def authorized_member():
        member = _resolve_admin_member(RUNTIME.verify_advanced_token(grant))
        if (member and not _privacy_locked(member.member_id)
                and "home_status" in role_workflows.effective_tools(load_role_workflow(member.role))):
            return member
        return None

    member = authorized_member()
    if not member:
        return JSONResponse({"ok": False}, status_code=403)
    scope = request.query_params.get('scope', 'all')
    if scope not in ('all', 'nodes'):
        return JSONResponse({"ok": False}, status_code=400)
    allow_presence = _can_access_freehand(member)
    extra = {}
    if scope == 'nodes':
        entries, registry = await node_directory.snapshot(RUNTIME, allow_presence=allow_presence)
    else:
        inventory, mapped, (nodes, registry) = await asyncio.gather(
            RUNTIME.home_gateway.list_devices_l0(
                onkyo_l1_enabled=RUNTIME.controls.onkyo_l1_enabled,
                home_l1_enabled=RUNTIME.controls.home_l1_enabled,
            ),
            RUNTIME.ha_readonly.directory(),
            node_directory.snapshot(RUNTIME, allow_presence=allow_presence),
        )
        entries = device_directory.directory(inventory, _local_terminal_inventory())
        extra = {"ha_readonly": RUNTIME.ha_readonly.status, "media_snapshot": media_registry.enrich(entries)}
        entries.extend(mapped)
        entries.extend(nodes)
    if allow_presence:
        await node_directory.recheck_windows(entries if scope == 'nodes' else nodes)
    current = authorized_member()
    if (not current or current.member_id != member.member_id
            or (allow_presence and not _can_access_freehand(current))):
        return JSONResponse({"ok": False}, status_code=403)
    return JSONResponse({"entries": entries, "scope": scope, "node_registry": registry,
                         "generated_at": int(time.time()), **extra}, headers={"Cache-Control": "no-store"})


@app.post("/api/home/action")
async def home_gateway_action(payload: dict[str, Any] = Body(...)):
    """Stage B unified L0/L1/L2 permission gateway dispatch.

    - L0: read-only status (always allowed)
    - L1: reversible controls (requires parent L1 toggle)
    - L2: high-risk/irreversible actions (hard-blocked with 403 + queues parent confirmation proposal)
    """
    adapter = str(payload.get("adapter") or "").strip()
    target = str(payload.get("target") or "").strip()
    action = str(payload.get("action") or "").strip()
    actor = str(payload.get("actor") or "parent_api").strip()[:32]
    value = payload.get("value")
    res = await RUNTIME.home_gateway.dispatch(
        adapter=adapter,
        target=target,
        action=action,
        value=value,
        actor=actor,
        onkyo_l1_enabled=RUNTIME.controls.onkyo_l1_enabled,
        home_l1_enabled=RUNTIME.controls.home_l1_enabled,
    )
    body = res.to_dict()
    if res.requires_parent_proposal:
        try:
            prop = RUNTIME.store.create_proposal(
                member_id=actor,
                kind="family_memory",
                title=f"L2 高危设备操作申请：{adapter}/{target} -> {action}",
                payload={"adapter": adapter, "target": target, "action": action, "value": value, "tier": "L2"},
                reason="由家庭设备安全网关自动拦截，需家长人工确认",
            )
            body["proposal_id"] = prop.id
        except Exception:
            pass
    status_code = 200 if res.ok else 403 if res.tier == "L2" or "未开启" in res.detail or "家长" in res.detail else 400
    return JSONResponse(body, status_code=status_code)


@app.get("/api/household/skills")
def household_skills() -> dict[str, Any]:
    return {"catalog": directory(RUNTIME.ab), "member": RUNTIME.store.skill_summary(),
            "public": RUNTIME.store.skill_summary("public"),
            "pedagogy": RUNTIME.store.pedagogy_summary(),
            "turn_detector": RUNTIME.turn_detector_status,
            "turn_calibration": read_calibration_status(),
            "satellites": RUNTIME.satellite_hub.snapshot(),
            "active_speaker": RUNTIME.active_speaker.status(),
            "proactive_silence": RUNTIME.proactive_silence.status(),
            "nightly_consolidation": RUNTIME.nightly_consolidator.status(),
            "skill_distillation": {
                "enabled": True,
                "active_skills": list(getattr(RUNTIME.skill_student, "list_active_skill_ids", lambda: ())()),
                "student": RUNTIME.skill_student.stats.snapshot(),
                "distiller": RUNTIME.skill_distiller.stats.snapshot(),
            },
            "liveness": {"enabled": True, "fail_closed": True, "grants_personal_memory": False}}


@app.get("/api/household/broadcast/{broadcast_id}")
async def broadcast_report(broadcast_id: str) -> JSONResponse:
    receipts = RUNTIME.broadcast_receipts.report(broadcast_id)
    if receipts is None:
        return JSONResponse({"error": "receipt_unavailable"}, status_code=404)
    return JSONResponse({"broadcast_id": broadcast_id, "receipts": receipts})


@app.post("/api/household/broadcast")
async def household_broadcast(payload: dict[str, Any] = Body(...)) -> JSONResponse:
    """Parent-controlled household satellite broadcast (protected by /api/household/ auth middleware)."""
    category = str(payload.get("category") or "family_notice").strip()
    message = str(payload.get("message") or "").strip()
    actor = str(payload.get("actor") or "parent").strip()[:40] or "parent"
    target_rooms = payload.get("target_rooms")
    target_body_ids = payload.get("target_body_ids")
    quiet_rooms = payload.get("quiet_rooms")
    for field in ("target_rooms", "target_body_ids", "quiet_rooms"):
        values = payload.get(field)
        if values is None and field not in payload:
            continue
        if (not isinstance(values, list) or (field != "quiet_rooms" and not values)
                or any(not isinstance(v, str) or not v.strip() for v in values)):
            return JSONResponse({"error": "invalid_" + field}, status_code=400)
    if not isinstance(payload.get("message"), str) or len(message) > 240:
        return JSONResponse({"error": "invalid_message"}, status_code=400)
    override_dnd = payload.get("override_dnd") is True and category.lower() == "emergency_alert"
    contains_personal_memory = bool(payload.get("contains_personal_memory", False))
    respect_silence = bool(payload.get("respect_silence_governor", False))

    silence_verdict: dict[str, Any] | None = None
    if respect_silence:
        cat_map = {
            "emergency_alert": "emergency_alert",
            "parent_reminder": "parent_reminder",
            "timer_reminder": "timer_reminder",
            "idle_chatter": "idle_chatter",
        }
        sil_cat = cat_map.get(category, "parent_reminder")
        sil_dec = RUNTIME.proactive_silence.evaluate(
            ProactiveCandidate(
                category=sil_cat,
                scene=str(payload.get("scene") or "public_chat"),
                role=str(payload.get("role") or "parent"),
                utility_score=float(payload.get("utility_score", 0.80)),
                interruption_cost=float(payload.get("interruption_cost", 0.20)),
                want_speech=bool(payload.get("want_speech", True)),
                user_speaking=bool(payload.get("user_speaking", False)),
                game_context=bool(payload.get("game_context", False)),
                homework=bool(payload.get("homework", False)),
                parent_authorized=bool(override_dnd or sil_cat == "emergency_alert"),
                local_minute_of_day=(
                    int(payload["local_minute_of_day"])
                    if payload.get("local_minute_of_day") is not None
                    else None
                ),
            ),
            commit_on_allow=True,
        )
        silence_verdict = sil_dec.to_dict()
        if not sil_dec.allowed:
            return JSONResponse(
                {
                    "ok": False,
                    "reason": f"silence_governor_blocked:{sil_dec.reason}",
                    "silence_decision": silence_verdict,
                    "delivered_ws_body_ids": [],
                },
                status_code=200,
            )

    # Snapshot connections before the first await: never redirect to a replacement socket.
    sockets = RUNTIME.satellite_sockets.copy()
    bcast = RUNTIME.satellite_hub.broadcast(
        muted_body_ids=frozenset(body for body, sock in sockets.items() if sock.state.broadcast_muted),
        category=category,
        message=message,
        actor=actor,
        parent_authorized=True,
        target_rooms=target_rooms if isinstance(target_rooms, list) else None,
        target_body_ids=target_body_ids if isinstance(target_body_ids, list) else None,
        quiet_rooms=quiet_rooms if isinstance(quiet_rooms, list) else None,
        override_dnd=override_dnd,
        contains_personal_memory=contains_personal_memory,
    )
    delivered_ws: list[str] = []
    if bcast.ok:
        ledger = RUNTIME.broadcast_receipts
        ledger.start(bcast.broadcast_id, {
            d.body_id: sockets[d.body_id].state.broadcast_key if d.body_id in sockets else None
            for d in bcast.deliveries
        })
        for delivery in bcast.deliveries:
            sock = sockets.get(delivery.body_id)
            if sock is None:
                continue
            key = sock.state.broadcast_key
            if RUNTIME.satellite_sockets.get(delivery.body_id) is not sock:
                ledger.finish(bcast.broadcast_id, delivery.body_id, key, "unknown")
                continue
            if sock.state.broadcast_muted and not override_dnd:
                ledger.finish(bcast.broadcast_id, delivery.body_id, key, "muted")
                continue
            try:
                await _send_json(
                    sock,
                    {
                        "type": "household_broadcast",
                        "broadcast_id": bcast.broadcast_id,
                        "override_dnd": override_dnd,
                        "category": bcast.category,
                        "message": bcast.message,
                        "room": delivery.room,
                        "wake_screensaver": delivery.wake_screensaver,
                    },
                )
                delivered_ws.append(delivery.body_id)
            except Exception:
                ledger.finish(bcast.broadcast_id, delivery.body_id, key, "unknown")
    status_code = 200 if bcast.ok else (403 if "personal" in bcast.reason or "parent" in bcast.reason else 400)
    return JSONResponse(
        {
            "ok": bcast.ok,
            **bcast.to_dict(),
            "delivered_ws_body_ids": delivered_ws,
        },
        status_code=status_code,
    )


@app.post("/api/household/story/direct")
async def direct_household_story(payload: dict[str, Any] = Body(...)) -> JSONResponse:
    """Read-only multi-character picture-book story director (graceful fallback when story-reader is absent)."""
    text = str(payload.get("text") or "").strip()
    if not text:
        return JSONResponse({"ok": False, "error": "text is required"}, status_code=400)
    title = str(payload.get("title") or "").strip()
    book_id = str(payload.get("book_id") or "").strip()
    plan = await asyncio.to_thread(
        RUNTIME.story_director.direct_story,
        text,
        title=title or "家庭绘本",
        book_id=book_id,
    )
    return JSONResponse({
        "ok": True,
        "title": plan.title,
        "degraded": plan.degraded,
        "note": plan.degrade_reason,
        "degrade_reason": plan.degrade_reason,
        "segments": [
            {
                "index": seg.index,
                "kind": seg.kind,
                "speaker": seg.speaker,
                "text": seg.text,
                "voice_id": seg.voice_id,
                "voice_source": seg.voice_source,
                "speed": seg.speed,
                "pause_ms": seg.pause_ms,
            }
            for seg in plan.segments
        ],
    })


@app.post("/api/household/creative/execute")
async def execute_household_creative(payload: dict[str, Any] = Body(...)) -> JSONResponse:
    """Whitelisted offline child creative studio action (PhotoCraft loopback or Pillow fallback)."""
    action = str(payload.get("action") or "").strip()
    if not action:
        return JSONResponse({"ok": False, "error": "action is required"}, status_code=400)
    kwargs = {k: v for k, v in payload.items() if k != "action"}
    try:
        res = await asyncio.to_thread(RUNTIME.creative_studio.execute, action, **kwargs)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    return JSONResponse(
        {
            "ok": res.ok,
            "action": res.action,
            "backend": res.backend,
            "degraded": res.degraded,
            "output_path": res.output_path,
            "detail": res.detail,
        },
        status_code=200 if res.ok else 400,
    )


@app.get("/api/household/members/{member_id}/growth_timeline")
def member_growth_timeline(member_id: str, limit: int = 50) -> JSONResponse:
    """Read-only bi-temporal growth timeline for one household member (never touches dev DB)."""
    mid = (member_id or "").strip().lower()
    scope = f"family:member:{mid}"
    if not is_valid_family_scope(scope):
        return JSONResponse({"ok": False, "error": "invalid member_id"}, status_code=400)
    capped = max(1, min(200, int(limit)))
    timeline = RUNTIME.bitemporal.growth_timeline(scope, limit=capped)
    return JSONResponse({
        "ok": True,
        "member_id": mid,
        "scope": scope,
        "items": [
            {
                "fact_key": item.fact_key,
                "category": item.category,
                "topic": item.topic,
                "content": item.content,
                "status": item.status,
                "t_valid_from": item.t_valid_from,
                "t_valid_until": item.t_valid_until,
                "evidence_count": item.evidence_count,
                "supersedes_key": item.supersedes_key,
            }
            for item in timeline
        ],
    })


@app.get("/api/household/members")
async def list_household_members():
    """List household member profiles and 30-day raw history retention stats."""
    return JSONResponse(
        {
            "members": [m.to_dict() for m in RUNTIME.store.list_members()],
            "history_stats": RUNTIME.store.stats(),
        }
    )


@app.post("/api/household/members")
async def upsert_household_member(payload: dict[str, Any] = Body(...)):
    """Create or update a household member profile."""
    display_name = str(payload.get("display_name") or "").strip()
    if not display_name:
        return JSONResponse({"ok": False, "error": "display_name is required"}, status_code=400)
    member_id = str(payload.get("member_id") or "").strip()
    role = str(payload.get("role") or "child").strip().lower()
    avatar_emoji = str(payload.get("avatar_emoji") or "").strip()
    voice_pref = str(payload.get("voice_pref") or "").strip()
    try:
        member = RUNTIME.store.upsert_member(
            member_id=member_id,
            display_name=display_name,
            role=role,
            avatar_emoji=avatar_emoji,
            voice_pref=voice_pref,
        )
    except ValueError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    for live in list(RUNTIME.sessions.values()):
        if live.member_id == member.member_id and live.member_role != member.role:
            _clear_personal(live, "member_role_changed")
            await _cancel_active_turn(live)
            _bind_session_member(live, member)
    return JSONResponse(
        {
            "ok": True,
            "member": member.to_dict(),
            "members": [m.to_dict() for m in RUNTIME.store.list_members()],
        }
    )


@app.delete("/api/household/members/{member_id}")
async def delete_household_member(member_id: str):
    """Delete a household member and their local 30-day history."""
    ok, detail = RUNTIME.store.delete_member(member_id)
    if ok:
        turn_diagnostics.clear(RUNTIME.store, member_id)
    if not ok:
        return JSONResponse({"ok": False, "error": detail}, status_code=400)
    # Re-bind any live session currently pointing at the deleted member
    fallback = RUNTIME.store.resolve_member(None)
    for s in list(RUNTIME.sessions.values()):
        if s.member_id == member_id:
            _clear_personal(s, "member_deleted")
            await _cancel_active_turn(s)
            _bind_session_member(s, fallback)
    return JSONResponse(
        {
            "ok": True,
            "members": [m.to_dict() for m in RUNTIME.store.list_members()],
        }
    )


@app.post("/api/household/members/{member_id}/ui_profile")
async def update_member_ui_profile(member_id: str, payload: dict[str, Any] = Body(...)):
    """Set the custom UI interaction profile (parent_pro / child_easy / hold_to_talk) for a member."""
    ui_profile = str(payload.get("ui_profile") or "").strip().lower()
    if ui_profile not in VALID_UI_PROFILES:
        return JSONResponse(
            {"ok": False, "error": f"ui_profile 仅支持: {', '.join(VALID_UI_PROFILES)}"},
            status_code=400,
        )
    member = RUNTIME.store.set_member_preferences(member_id, ui_profile=ui_profile)
    if member is None:
        return JSONResponse({"ok": False, "error": f"未找到成员 {member_id}"}, status_code=404)
    return JSONResponse(
        {
            "ok": True,
            "member": member.to_dict(),
            "members": [m.to_dict() for m in RUNTIME.store.list_members()],
        }
    )


@app.post("/api/household/members/{member_id}/ai_prefs")
async def update_member_ai_prefs(member_id: str, payload: dict[str, Any] = Body(...)):
    """Update per-member input-length, reasoning-depth, web-search, and domestic CN video settings."""
    member = RUNTIME.store.set_member_ai_prefs(member_id, payload)
    if member is None:
        return JSONResponse({"ok": False, "error": f"未找到成员 {member_id}"}, status_code=404)
    return JSONResponse(
        {
            "ok": True,
            "member": member.to_dict(),
            "ai_prefs": member.effective_ai_prefs(),
            "members": [m.to_dict() for m in RUNTIME.store.list_members()],
        }
    )


@app.get("/api/household/members/{member_id}/agent_policy")
async def get_member_agent_policy(member_id: str):
    """Read a member's host workspace path permissions and computer-node task inspection flag."""
    member = RUNTIME.store.get_member(member_id)
    if member is None:
        return JSONResponse({"ok": False, "error": f"未找到成员 {member_id}"}, status_code=404)
    return JSONResponse(
        {
            "ok": True,
            "member_id": member.member_id,
            "role": member.role,
            "agent_policy": member.effective_agent_policy(),
        }
    )


async def _withdraw_task_access(member_id: str):
    client = RUNTIME.freehand_sessions
    if not isinstance(client, TaskClient):
        return
    client.focus.clear(member_id)
    # Clear the affected advanced grants locally before awaiting any external acknowledgement.
    jobs = [RUNTIME.revoke_advanced_token(token) for token, (mid, _) in list(RUNTIME.advanced_tokens.items())
            if mid == member_id]
    if not all(await asyncio.gather(*(job for job in jobs if job is not None))):
        logger.warning('Task broker revocation not acknowledged; local grants removed')


@app.post("/api/household/members/{member_id}/agent_policy")
async def update_member_agent_policy(member_id: str, payload: dict[str, Any] = Body(...)):
    """Update parent-only host read/write directory whitelists and computer-node task permission."""
    member = RUNTIME.store.get_member(member_id)
    if member is None:
        return JSONResponse({"ok": False, "error": f"未找到成员 {member_id}"}, status_code=404)
    if member.role != "parent":
        return JSONResponse(
            {"ok": False, "error": "仅家长角色（role=parent）可以配置 Agent 文件与节点权限"},
            status_code=403,
        )
    try:
        updated = RUNTIME.store.set_member_agent_policy(
            member_id,
            read_paths=payload.get("read_paths") if "read_paths" in payload else None,
            write_paths=payload.get("write_paths") if "write_paths" in payload else None,
            allow_node_tasks=payload.get("allow_node_tasks") if "allow_node_tasks" in payload else None,
        )
    except PermissionError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=403)
    if updated is None:
        return JSONResponse({"ok": False, "error": f"未找到成员 {member_id}"}, status_code=404)
    if not updated.effective_agent_policy().get('allow_node_tasks'):
        await _withdraw_task_access(member_id)
    return JSONResponse(
        {
            "ok": True,
            "member": updated.to_dict(),
            "agent_policy": updated.effective_agent_policy(),
            "members": [m.to_dict() for m in RUNTIME.store.list_members()],
        }
    )


@app.get("/api/parent/node_tasks")
async def get_parent_node_tasks(request: Request, member_id: str | None = None, limit: int = 10):
    grant = request.headers.get("X-Advanced-Token")

    def authorized():
        member = _resolve_admin_member(RUNTIME.verify_advanced_token(grant))
        if not _can_access_freehand(member) or (member_id is not None and member.member_id != member_id):
            return None
        return member.member_id

    owner = authorized()
    if not owner:
        return JSONResponse({"ok": False, "error": "parent_grant_required"}, status_code=403)
    try:
        snap = await member_call(RUNTIME, grant, query_node_tasks, limit=limit)
    except (OSError, ValueError):
        snap = {'ok': False}
    if authorized() != owner:
        return JSONResponse({"ok": False, "error": "parent_grant_required"}, status_code=403)
    snap.pop('db_path', None)
    if not snap.get('ok'):
        snap = {'ok': False, 'error': '节点任务暂不可用'}
    else:
        # Time of this authorized snapshot, not a claim that any session is live.
        snap['checked_at'] = int(time.time())
    return JSONResponse(snap)


@app.get("/api/household/history")
async def get_household_history(
    request: Request,
    member_id: str | None = None,
    limit: int = 30,
    before_id: int | None = None,
):
    """Read local raw conversation history (within 30-day retention window) with cursor pagination."""
    RUNTIME.store.purge_expired_turns()
    lim = max(1, min(100, int(limit)))
    rows = RUNTIME.store.list_turns(
        member_id=member_id or None,
        limit=lim + 1,
        before_id=before_id,
    )
    has_more = len(rows) > lim
    turns = rows[:lim]
    next_before_id = int(turns[-1]["id"]) if turns else None
    personal = request.state.member_history
    if personal:
        fields = ("id", "member_id", "member_name", "user_text", "assistant_text", "route", "created_at")
        turns = [{key: row[key] for key in fields} for row in turns]
    return JSONResponse(
        {
            "member_id": member_id or None,
            "retention_days": RUNTIME.store.retention_days,
            "turns": turns,
            "has_more": has_more,
            "next_before_id": next_before_id,
            "history_stats": RUNTIME.store.stats(member_id if personal else None),
        }
    )


@app.delete("/api/household/history")
async def clear_household_history(member_id: str | None = None):
    """Clear local raw conversation history for a single member or all members."""
    deleted = RUNTIME.store.clear_turns(member_id=member_id or None)
    turn_diagnostics.clear(RUNTIME.store, member_id or None)
    for s in RUNTIME.sessions.values():
        if not member_id or s.member_id == member_id:
            s.history = []
            s.last_reply = ""
    if not member_id:
        RUNTIME.recent_turns.clear()
    else:
        RUNTIME.recent_turns = deque(
            (t for t in RUNTIME.recent_turns if t.get("member_id") != member_id),
            maxlen=30,
        )
    return JSONResponse(
        {
            "ok": True,
            "deleted": deleted,
            "member_id": member_id or None,
            "history_stats": RUNTIME.store.stats(),
        }
    )


_TURN_VISION_LENS_META: dict[int, tuple[str, str, int]] = {}


def _remember_turn_vision_lens(db_turn_id: int, scene_type: str, lens_combo: str, elapsed_ms: int) -> None:
    if db_turn_id <= 0 or not scene_type or not lens_combo:
        return
    if len(_TURN_VISION_LENS_META) >= 200:
        oldest = next(iter(_TURN_VISION_LENS_META))
        _TURN_VISION_LENS_META.pop(oldest, None)
    _TURN_VISION_LENS_META[db_turn_id] = (scene_type, lens_combo, max(0, int(elapsed_ms)))


@app.get("/api/vision/lenses")
async def get_vision_lenses_status():
    """Inspect current objective RSI vision-lens statistics and active scene->lens choices."""
    stats = RUNTIME.store.list_vision_lens_stats()
    active = {}
    for sc in ALL_VISION_SCENES:
        combo, src = choose_lenses_with_rsi(sc, stats)
        active[sc] = {
            "lenses": list(combo),
            "combo_key": lens_combo_key(combo),
            "badge": format_lens_badge(combo),
            "source": src,
        }
    return JSONResponse(
        {
            "ok": True,
            "active_policy": active,
            "stats": stats,
            "native_accel": RUST_MEDIA.status_dict(),
        }
    )


@app.post("/api/embodied/verify-frames")
async def embodied_verify_frames_api(payload: dict[str, Any] = Body(...)):
    """Run zero-VRAM CPU before/after visual verification and optionally record RSI objective outcome."""
    before_b64 = str(payload.get("before_b64") or "").strip()
    after_b64 = str(payload.get("after_b64") or "").strip()
    if not before_b64 or not after_b64:
        return JSONResponse({"ok": False, "error": "需要同时提供 before_b64 和 after_b64"}, status_code=400)
    mime = str(payload.get("mime_type") or "image/png").strip() or "image/png"
    action_desc = str(payload.get("action_desc") or "").strip()[:120]
    raw_kw = payload.get("expected_keywords") or []
    expected_keywords = [str(k).strip() for k in raw_kw if str(k).strip()] if isinstance(raw_kw, list) else []
    run_ocr = bool(payload.get("run_ocr", True))
    record_rsi = bool(payload.get("record_rsi", False))

    before_frame = VisionFrame(b64=before_b64, mime_type=mime, tag="before")
    after_frame = VisionFrame(b64=after_b64, mime_type=mime, tag="after")
    receipt = await asyncio.to_thread(
        verify_before_after_frames,
        before_frame,
        after_frame,
        action_desc=action_desc,
        expected_keywords=expected_keywords,
        run_ocr=run_ocr,
    )
    if record_rsi:
        scene = str(payload.get("scene_type") or "two_frame_delta").strip() or "two_frame_delta"
        combo = str(payload.get("lens_combo") or ("ocr+diff_zoom" if run_ocr else "diff_zoom")).strip()
        try:
            RUNTIME.store.record_vision_lens_outcome(
                scene_type=scene,
                lens_combo=combo,
                success=receipt.passed,
                elapsed_ms=receipt.elapsed_ms,
            )
        except Exception as exc:
            logger.debug("embodied verify RSI writeback skipped: %s", exc)
    return JSONResponse({"ok": True, "receipt": receipt.to_dict()})


@app.post("/api/household/turns/{turn_id}/feedback")
async def rate_household_turn(turn_id: int, payload: dict[str, Any] = Body(...)):
    """Save user thumbs-up (+1) or needs-improvement (-1) rating for a specific turn."""
    try:
        rating = int(payload.get("rating", 0))
    except (TypeError, ValueError):
        rating = 0
    note = str(payload.get("note") or "")
    ok = RUNTIME.store.rate_turn(turn_id, rating, note)
    if not ok:
        return JSONResponse({"ok": False, "error": "未找到对应的历史回复"}, status_code=404)
    norm_rating = 1 if rating > 0 else (-1 if rating < 0 else 0)
    # Objective member feedback feeds bounded RSI vision-lens selection when applicable.
    if norm_rating != 0 and turn_id in _TURN_VISION_LENS_META:
        sc, combo, el_ms = _TURN_VISION_LENS_META.pop(turn_id)
        try:
            RUNTIME.store.record_vision_lens_outcome(
                scene_type=sc,
                lens_combo=combo,
                success=(norm_rating > 0),
                elapsed_ms=el_ms,
            )
        except Exception as exc:
            logger.debug("Failed to record vision-lens feedback: %s", exc)
    return JSONResponse({"ok": True, "turn_id": turn_id, "rating": norm_rating})


@app.delete("/api/household/turns/{turn_id}")
async def delete_household_turn(turn_id: int):
    """Recall / delete a single user+assistant turn from local history and active session context."""
    removed = RUNTIME.store.delete_turn(turn_id)
    if removed is None:
        return JSONResponse({"ok": False, "error": "未找到对应的提问记录"}, status_code=404)
    mid = str(removed.get("member_id") or "")
    u_txt = str(removed.get("user_text") or "")
    for s in RUNTIME.sessions.values():
        if s.member_id == mid and s.history:
            new_hist: list[dict[str, str]] = []
            skip_next = False
            for idx, item in enumerate(s.history):
                if skip_next:
                    skip_next = False
                    continue
                if item.get("role") == "user" and item.get("content") == u_txt:
                    if idx + 1 < len(s.history) and s.history[idx + 1].get("role") == "assistant":
                        skip_next = True
                    continue
                new_hist.append(item)
            s.history = new_hist
    return JSONResponse({"ok": True, "deleted_turn_id": turn_id})


@app.post("/api/household/purge")
async def purge_household_history():
    """Manually trigger 30-day expiration purge."""
    purged = RUNTIME.store.purge_expired_turns()
    turn_diagnostics.purge(RUNTIME.store)
    return JSONResponse({"ok": True, "purged": purged, "history_stats": RUNTIME.store.stats()})


@app.get("/api/household/memories")
async def get_household_memories(member_id: str | None = None, q: str = "", limit: int = 30):
    """Read scoped Agent-Bridge `family:*` long-term memories (isolated from dev memories)."""
    if member_id:
        member = RUNTIME.store.get_member(member_id)
        if member is None:
            return JSONResponse({"ok": False, "error": "member not found"}, status_code=404)
        scopes = allowed_scopes_for(member.member_id, member.role)
    else:
        # Parent dashboard overview: all valid family:* scopes only
        scopes = [m.memory_scope for m in RUNTIME.store.list_members()] + [
            FAMILY_SHARED_SCOPE,
            FAMILY_PARENT_SCOPE,
        ]
    if q.strip():
        items = await RUNTIME.ab.search_family_memories(query=q.strip(), allowed_scopes=scopes, limit=limit)
    else:
        items = await RUNTIME.ab.list_family_memories(allowed_scopes=scopes, limit=limit)
    return JSONResponse(
        {
            "ok": True,
            "scopes": scopes,
            "memories": [it.to_dict() for it in items],
        }
    )


@app.post("/api/household/memories")
async def save_household_memory(payload: dict[str, Any] = Body(...)):
    """Save a long-term memory entry strictly into a `family:*` scope in Agent-Bridge."""
    scope = str(payload.get("scope") or "").strip()
    if not scope:
        member_id = str(payload.get("member_id") or "").strip()
        scope = f"family:member:{member_id}" if member_id else FAMILY_SHARED_SCOPE
    if not is_valid_family_scope(scope):
        return JSONResponse({"ok": False, "error": f"invalid family scope: {scope}"}, status_code=400)
    content = str(payload.get("content") or "").strip()
    if not content:
        return JSONResponse({"ok": False, "error": "content is required"}, status_code=400)
    ok, key_or_err = await RUNTIME.ab.save_family_memory(
        scope=scope,
        content=content,
        key=str(payload.get("key") or "").strip() or None,
        tags=[str(t) for t in (payload.get("tags") or []) if str(t).strip()],
    )
    if not ok:
        return JSONResponse({"ok": False, "error": key_or_err}, status_code=500)
    return JSONResponse({"ok": True, "key": key_or_err, "scope": scope})


@app.delete("/api/household/memories/{key}")
async def delete_household_memory(key: str):
    """Delete a `family:*` long-term memory entry from Agent-Bridge."""
    all_family_scopes = [m.memory_scope for m in RUNTIME.store.list_members()] + [
        FAMILY_SHARED_SCOPE,
        FAMILY_PARENT_SCOPE,
    ]
    ok, detail = await RUNTIME.ab.delete_family_memory(key, allowed_scopes=all_family_scopes)
    if not ok:
        return JSONResponse({"ok": False, "error": detail}, status_code=404)
    return JSONResponse({"ok": True, "key": key})


@app.get("/api/household/proposals")
async def list_household_proposals(status: str = "pending", limit: int = 20):
    """List cloud-suggested role/preference/memory proposals awaiting parent confirmation."""
    st = None if status == "all" else status
    proposals = RUNTIME.store.list_proposals(status=st, limit=limit)
    return JSONResponse({"ok": True, "proposals": [p.to_dict() for p in proposals]})


@app.post("/api/household/proposals/{proposal_id}/approve")
async def approve_household_proposal(proposal_id: int):
    """Parent confirmation endpoint: approve and apply a cloud proposal locally."""
    prop = RUNTIME.store.resolve_proposal(proposal_id, "approved")
    if prop is None:
        return JSONResponse({"ok": False, "error": "proposal not found or already resolved"}, status_code=404)

    applied: dict[str, Any] = {"kind": prop.kind}
    payload = prop.payload or {}
    if prop.kind == "new_member":
        name = str(payload.get("display_name") or prop.title).strip()
        role = str(payload.get("role") or "child").strip().lower()
        mid = str(payload.get("member_id") or "").strip()
        emoji = str(payload.get("avatar_emoji") or "").strip()
        member = RUNTIME.store.upsert_member(mid, name, role, emoji)
        applied["member"] = member.to_dict()
    elif prop.kind == "member_pref":
        target_id = str(payload.get("member_id") or prop.member_id).strip()
        content = str(payload.get("content") or prop.title).strip()
        ok, res = await RUNTIME.ab.save_family_memory(
            scope=f"family:member:{target_id}",
            content=content,
            tags=["member_pref", "parent_approved"],
        )
        applied["memory_saved"] = ok
        applied["detail"] = res
    else:  # family_memory
        raw_scope = str(payload.get("scope") or f"family:member:{prop.member_id}").strip()
        if not is_valid_family_scope(raw_scope):
            return JSONResponse({"ok": False, "error": "invalid scope"}, status_code=400)
        scope = raw_scope
        content = str(payload.get("content") or prop.title).strip()
        if payload.get("source") == "nightly_consolidator":
            nkind = str(payload.get("nightly_kind") or "").strip()
            ncat = str(payload.get("category") or "interest").strip()
            ntopic = str(payload.get("topic") or "").strip()
            ev_hashes = tuple(str(h) for h in (payload.get("evidence_hashes") or []) if str(h).strip())
            if nkind == "flag_stale_fact" and ntopic:
                withdrawn = RUNTIME.bitemporal.withdraw_fact(
                    scope=scope, category=ncat, topic=ntopic
                )
                applied["bitemporal_withdrawn"] = withdrawn
                applied["scope"] = scope
                applied["nightly_kind"] = nkind
            else:
                bt_ok, bt_res = RUNTIME.bitemporal.record_fact(
                    scope=scope,
                    category=ncat,
                    topic=ntopic or prop.title[:24],
                    content=content,
                    evidence_hashes=ev_hashes,
                )
                ok, res = await RUNTIME.ab.save_family_memory(
                    scope=scope,
                    content=content,
                    tags=["parent_approved", "nightly_consolidated"],
                )
                applied["bitemporal_recorded"] = bt_ok
                applied["bitemporal_detail"] = bt_res
                applied["memory_saved"] = ok
                applied["scope"] = scope
                applied["detail"] = res
                applied["nightly_kind"] = nkind
        else:
            ok, res = await RUNTIME.ab.save_family_memory(
                scope=scope,
                content=content,
                tags=["parent_approved"],
            )
            applied["memory_saved"] = ok
            applied["scope"] = scope
            applied["detail"] = res

    return JSONResponse(
        {
            "ok": True,
            "proposal": prop.to_dict(),
            "applied": applied,
            "members": [m.to_dict() for m in RUNTIME.store.list_members()],
        }
    )


@app.post("/api/household/proposals/{proposal_id}/reject")
async def reject_household_proposal(proposal_id: int):
    """Parent rejection endpoint: dismiss a cloud proposal without side effects."""
    prop = RUNTIME.store.resolve_proposal(proposal_id, "rejected")
    if prop is None:
        return JSONResponse({"ok": False, "error": "proposal not found or already resolved"}, status_code=404)
    return JSONResponse({"ok": True, "proposal": prop.to_dict()})


@app.get("/api/household/voiceprints")
async def get_household_voiceprints():
    """Local-only voiceprint status and per-member enrolled sample counts."""
    return JSONResponse(
        {
            "ok": True,
            "voiceprint_enabled": RUNTIME.controls.voiceprint_enabled,
            "model_ready": RUNTIME.speaker_id.is_model_present(),
            "counts": RUNTIME.store.voiceprint_counts(),
        }
    )


@app.post("/api/household/voiceprints/enroll")
async def enroll_household_voiceprint(payload: dict[str, Any] = Body(...)):
    """Enroll a local-only speaker embedding vector for a member (raw audio is discarded)."""
    if payload.get("consent") is not True:
        return JSONResponse(
            {"ok": False, "error": "每次录入声纹前需要本人同意和家长确认"},
            status_code=403,
        )
    member_id = str(payload.get("member_id") or "").strip()
    member = RUNTIME.store.get_member(member_id)
    if member is None:
        return JSONResponse({"ok": False, "error": "member not found"}, status_code=404)
    b64 = str(payload.get("audio_b64") or "")
    mime = str(payload.get("mime_type") or "audio/wav")
    if not b64:
        return JSONResponse({"ok": False, "error": "audio_b64 is required"}, status_code=400)
    try:
        audio_bytes = base64.b64decode(b64)
    except Exception:
        return JSONResponse({"ok": False, "error": "invalid base64 audio"}, status_code=400)

    try:
        vec, dur_s, elapsed_ms = await RUNTIME.speaker_id.extract_embedding(audio_bytes, mime_type=mime)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"voiceprint extraction failed: {exc}"}, status_code=500)
    if vec is None:
        return JSONResponse(
            {"ok": False, "error": f"录音太短（{dur_s:.2f}s），请清晰说满 1 到 3 秒再录入"},
            status_code=400,
        )
    vp_id = RUNTIME.store.add_voiceprint(member.member_id, vec)
    if RUNTIME.store.get_setting("voiceprint_enabled", "") == "":
        RUNTIME.controls.voiceprint_enabled = True
        RUNTIME.store.set_setting("voiceprint_enabled", "1")
    return JSONResponse(
        {
            "ok": True,
            "voiceprint_id": vp_id,
            "member_id": member.member_id,
            "duration_s": round(dur_s, 2),
            "elapsed_ms": elapsed_ms,
            "counts": RUNTIME.store.voiceprint_counts(),
        }
    )


@app.delete("/api/household/voiceprints")
async def clear_household_voiceprints(member_id: str | None = None):
    """Revoke/delete local voiceprint vectors for one member or all members."""
    deleted = RUNTIME.store.clear_voiceprints(member_id=member_id or None)
    for live in RUNTIME.sessions.values():
        if not member_id or live.member_id == member_id:
            live.clear_draft()
    return JSONResponse(
        {
            "ok": True,
            "deleted": deleted,
            "member_id": member_id or None,
            "counts": RUNTIME.store.voiceprint_counts(),
        }
    )


@app.get("/api/parent/status")
async def parent_status():
    """Read-only parent dashboard data: controls, runtime meter, Onkyo zones, household members, and turn summaries."""
    fast_ok = await RUNTIME.router.check_fast_llm_health()
    ab = await RUNTIME.ab.get_status()
    onkyo = await RUNTIME.onkyo.get_status(l1_enabled=RUNTIME.controls.onkyo_l1_enabled)
    return JSONResponse(
        {
            "uptime_s": int(time.time() - RUNTIME.started_at),
            "fast_llm_ok": fast_ok,
            "cloud_backend": RUNTIME.controls.cloud_backend,
            "cloud_backends": describe_cloud_backends(RUNTIME.controls.codex_model, RUNTIME.controls.freehand),
            "home_location": _home_location_payload(),
            "controls": RUNTIME.controls.to_dict(),
            "meter": RUNTIME.meter.snapshot(RUNTIME.controls.cloud_turn_budget),
            "onkyo": onkyo.to_dict(),
            "ab_status": {
                "reachable": ab.reachable,
                "resident_name": ab.resident_name,
                "node_id": ab.node_id,
            },
            "members": [m.to_dict() for m in RUNTIME.store.list_members()],
            "history_stats": RUNTIME.store.stats(),
            "pending_proposals": len(RUNTIME.store.list_proposals(status="pending", limit=50)),
            "satellites": RUNTIME.satellite_hub.snapshot(),
            "active_speaker": RUNTIME.active_speaker.status(),
            "proactive_silence": RUNTIME.proactive_silence.status(),
            "nightly_consolidation": RUNTIME.nightly_consolidator.status(),
            "skill_distillation": {
                "enabled": True,
                "active_skills": list(getattr(RUNTIME.skill_student, "list_active_skill_ids", lambda: ())()),
                "student": RUNTIME.skill_student.stats.snapshot(),
                "distiller": RUNTIME.skill_distiller.stats.snapshot(),
            },
            "north_star": compute_north_star_snapshot(
                RUNTIME.store.db_path,
                days=30,
                calibration_status=read_calibration_status(),
            ),
            "turn_detector": RUNTIME.turn_detector_status,
            "turn_calibration": read_calibration_status(),
            "stats": RUNTIME.stats,
            "active_sessions": [
                {
                    "session_id": s.session_id,
                    "device_name": s.device_name,
                    "member_id": s.member_id,
                    "member_name": s.member_name,
                    "member_role": s.member_role,
                    "state": s.state,
                    "voice": s.voice,
                    "tts_speed": round(s.tts_speed, 2),
                    "turns": s.turn_seq,
                    "context_turns": len(s.history) // 2,
                    "game_context": s.game_context.to_dict() if s.game_context else None,
                    "last_active_s_ago": int(time.time() - s.last_active_at),
                }
                for s in RUNTIME.sessions.values()
            ],
            "recent_turns": list(RUNTIME.recent_turns),
        }
    )


@app.get("/api/parent/skills/distillation")
async def parent_skills_distillation() -> JSONResponse:
    """Read-only D-Skill / SKILL-KD local student & distiller observability snapshot."""
    return JSONResponse(
        {
            "ok": True,
            "enabled": True,
            "active_skills": list(getattr(RUNTIME.skill_student, "list_active_skill_ids", lambda: ())()),
            "student": RUNTIME.skill_student.stats.snapshot(),
            "distiller": RUNTIME.skill_distiller.stats.snapshot(),
            "governance": {
                "public_bounded_tasks_only": True,
                "zero_eval_exec": True,
                "contrastive_gate_required": True,
                "anti_pattern_veto_enabled": True,
                "non_regression_revision_required": True,
            },
        },
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/parent/north_star")
async def parent_north_star(days: int = 30) -> JSONResponse:
    """Read-only North Star natural-sample observability snapshot (raw numerator/denominator)."""
    snap = compute_north_star_snapshot(
        RUNTIME.store.db_path,
        days=days,
        calibration_status=read_calibration_status(),
    )
    return JSONResponse(snap, headers={"Cache-Control": "no-store"})


@app.post("/api/parent/memory/nightly_consolidate")
async def parent_memory_nightly_consolidate(payload: dict[str, Any] = Body(default_factory=dict)) -> JSONResponse:
    """Parent-triggered nightly family memory consolidation (proposals only, zero auto-writes).

    By default strictly read-only. When `enqueue_pending=true` is explicitly passed by an
    authenticated parent, deduplicated drafts are added to `HouseholdStore.proposals` with
    `status='pending'` awaiting explicit parent approval.
    """
    use_local_qwen4 = bool(payload.get("use_local_qwen4", False))
    enqueue_pending = bool(payload.get("enqueue_pending", False))
    report = await RUNTIME.nightly_consolidator.run(use_local_qwen4=use_local_qwen4)
    out = report.to_dict()
    if enqueue_pending:
        out["enqueued"] = enqueue_nightly_proposals(report, RUNTIME.store)
    return JSONResponse(out, headers={"Cache-Control": "no-store"})


@app.post("/api/parent/proactive/evaluate")
async def parent_proactive_evaluate(payload: dict[str, Any] = Body(default_factory=dict)) -> JSONResponse:
    """Evaluate a proactive utterance/card candidate under the StreamDLM silence-first governor."""
    cand = ProactiveCandidate(
        category=str(payload.get("category") or "idle_chatter").strip(),
        scene=str(payload.get("scene") or "public_chat").strip(),
        role=str(payload.get("role") or "child").strip(),
        utility_score=float(payload.get("utility_score", 0.0)),
        interruption_cost=float(payload.get("interruption_cost", 0.5)),
        want_speech=bool(payload.get("want_speech", False)),
        user_speaking=bool(payload.get("user_speaking", False)),
        game_context=bool(payload.get("game_context", False)),
        homework=bool(payload.get("homework", False)),
        parent_authorized=bool(payload.get("parent_authorized", False)),
        local_minute_of_day=(
            int(payload["local_minute_of_day"])
            if payload.get("local_minute_of_day") is not None
            else None
        ),
    )
    commit = bool(payload.get("commit", False))
    dec = RUNTIME.proactive_silence.evaluate(cand, commit_on_allow=commit)
    return JSONResponse(
        {
            "ok": True,
            "decision": dec.to_dict(),
            "status": RUNTIME.proactive_silence.status(),
        },
        headers={"Cache-Control": "no-store"},
    )


def _load_member_advanced_overrides() -> dict[str, dict[str, Any]]:
    raw = RUNTIME.store.get_setting("member_advanced_controls_json", "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return {str(k): v for k, v in parsed.items() if isinstance(v, dict)}
    except Exception:
        pass
    return {}


def _save_member_advanced_overrides(overrides: dict[str, dict[str, Any]]) -> None:
    RUNTIME.store.set_setting(
        "member_advanced_controls_json",
        json.dumps(overrides, ensure_ascii=False),
    )


def load_role_workflow(role: str) -> dict[str, Any]:
    return role_workflows.load_workflow(RUNTIME.store, role)


def _effective_member_advanced_policy(
    member_id: str,
    member_name: str = "",
    member_role: str = "",
) -> dict[str, Any]:
    """Return effective member-scoped advanced policy (role-safe defaults + per-member overrides)."""
    is_admin = _is_admin_member(member_id, member_name, member_role)
    role_norm = str(member_role or "").strip().lower()
    is_child_or_guest = role_norm in ("child", "guest")

    # Role-safe defaults: children start with desktop_agent_enabled=False until parent opts in.
    policy: dict[str, Any] = {
        "member_id": member_id,
        "is_admin": is_admin,
        "desktop_agent_enabled": is_admin,
        "cloud_backend": "local_qwen4" if is_child_or_guest else "auto",
        "tts_engine_mode": "auto",  # "auto" (follow global) | "kokoro" | "dual_story" | "omnivoice"
        "vision_cloud_consent": False if is_child_or_guest else RUNTIME.controls.vision_cloud_consent,
        "cloud_lookup_enabled": RUNTIME.controls.cloud_lookup_enabled,
        "cloud_turn_budget": RUNTIME.controls.cloud_turn_budget,
        "codex_sandbox_mode": RUNTIME.controls.codex_sandbox_mode if is_admin else "read-only",
        "codex_trust_mcp": RUNTIME.controls.codex_trust_mcp if is_admin else False,
        "cursor_exec_mode": RUNTIME.controls.cursor_exec_mode if is_admin else "ask",
        "cursor_approve_mcps": RUNTIME.controls.cursor_approve_mcps if is_admin else False,
        "agent_workspace_dir": RUNTIME.controls.agent_workspace_dir if is_admin else "",
    }

    ov = _load_member_advanced_overrides().get(member_id) or {}
    if "desktop_agent_enabled" in ov:
        policy["desktop_agent_enabled"] = bool(ov["desktop_agent_enabled"])
    can_desktop_cli = bool(policy["desktop_agent_enabled"])
    # Narrow permission for a fixed public request. It never grants access to desktop tools.
    policy["public_coach_enabled"] = (
        role_norm in {"child", "parent"}
        and ov.get("public_coach_enabled", is_admin and can_desktop_cli) is True
    )

    policy["public_skill_enabled"] = (
        role_norm in {"child", "parent"} and ov.get("public_skill_enabled") is True
    )
    policy["public_method_enabled"] = (
        role_norm in {"child", "parent"} and ov.get("public_method_enabled") is True
    )
    role_config = load_role_workflow(role_norm)
    raw_backend = str(ov.get("cloud_backend") or "").strip().lower()
    if not raw_backend and role_config["backend"] != "inherit":
        raw_backend = str(role_config["backend"])
    if raw_backend == "auto":
        policy["cloud_backend"] = "auto"
    elif raw_backend:
        norm_b = normalize_cloud_backend(raw_backend)
        if norm_b in VALID_CLOUD_BACKENDS:
            if not can_desktop_cli and norm_b in DESKTOP_CLI_BACKENDS:
                policy["cloud_backend"] = "local_qwen4"
            else:
                policy["cloud_backend"] = norm_b

    raw_tts = str(ov.get("tts_engine_mode") or "").strip().lower()
    if raw_tts == "auto" or raw_tts in TTS_ENGINE_MODES:
        policy["tts_engine_mode"] = raw_tts

    if "vision_cloud_consent" in ov:
        policy["vision_cloud_consent"] = bool(ov["vision_cloud_consent"])
    if "cloud_lookup_enabled" in ov:
        policy["cloud_lookup_enabled"] = bool(ov["cloud_lookup_enabled"])
    if "cloud_turn_budget" in ov:
        try:
            policy["cloud_turn_budget"] = max(0, min(500, int(ov["cloud_turn_budget"])))
        except (TypeError, ValueError):
            pass

    if can_desktop_cli:
        if ov.get("codex_sandbox_mode") in ("read-only", "workspace-write", "danger-full-access"):
            policy["codex_sandbox_mode"] = str(ov["codex_sandbox_mode"])
        if "codex_trust_mcp" in ov:
            policy["codex_trust_mcp"] = bool(ov["codex_trust_mcp"])
        if ov.get("cursor_exec_mode") in ("ask", "plan", "agent_safe", "agent_force"):
            policy["cursor_exec_mode"] = str(ov["cursor_exec_mode"])
        if "cursor_approve_mcps" in ov:
            policy["cursor_approve_mcps"] = bool(ov["cursor_approve_mcps"])
        ws_val = str(ov.get("agent_workspace_dir") or "").strip()
        if ws_val.startswith("/") and ".." not in ws_val.split("/"):
            policy["agent_workspace_dir"] = ws_val[:240]
    else:
        policy["codex_sandbox_mode"] = "read-only"
        policy["codex_trust_mcp"] = False
        policy["cursor_exec_mode"] = "ask"
        policy["cursor_approve_mcps"] = False
        policy["agent_workspace_dir"] = ""

    # Resolved convenience values for runtime dispatch
    policy["resolved_cloud_backend"] = (
        RUNTIME.controls.cloud_backend if policy["cloud_backend"] == "auto" else policy["cloud_backend"]
    )
    if not can_desktop_cli and policy["resolved_cloud_backend"] in DESKTOP_CLI_BACKENDS:
        # Members without desktop_agent_enabled stay safely on local_qwen4 when global backend changes.
        policy["resolved_cloud_backend"] = "local_qwen4"
    if role_config["workflow"] in {"local_readonly", "conversation", "guest_public"}:
        policy["resolved_cloud_backend"] = "local_qwen4"
    policy["role_workflow"] = role_config["workflow"]
    policy["cloud_backend_override"] = bool(str(ov.get("cloud_backend") or "").strip())
    policy["resolved_tts_engine_mode"] = (
        RUNTIME.controls.tts_engine_mode if policy["tts_engine_mode"] == "auto" else policy["tts_engine_mode"]
    )
    return policy


def _effective_cli_params_for_member(
    member_id: str,
    member_name: str,
    member_role: str,
    *,
    elevated: bool = True,
) -> tuple[dict[str, Any], str]:
    """Return member-isolated CLI params + optional desktop execution audit badge."""
    cp = RUNTIME.controls.cli_params_dict()
    mp = _effective_member_advanced_policy(member_id, member_name, member_role)
    if not elevated or not mp.get("desktop_agent_enabled"):
        cp["codex_sandbox_mode"] = "read-only"
        cp["codex_trust_mcp"] = False
        cp["cursor_exec_mode"] = "plan" if cp.get("cursor_cli_mode") == "plan" else "ask"
        cp["cursor_approve_mcps"] = False
        cp["agent_workspace_dir"] = ""
        return cp, ""

    cp["codex_sandbox_mode"] = mp["codex_sandbox_mode"]
    cp["codex_trust_mcp"] = mp["codex_trust_mcp"]
    cp["cursor_exec_mode"] = mp["cursor_exec_mode"]
    cp["cursor_approve_mcps"] = mp["cursor_approve_mcps"]
    cp["agent_workspace_dir"] = mp["agent_workspace_dir"] or DEFAULT_AGENT_WORKSPACE_DIR

    notes: list[str] = []
    sb = cp.get("codex_sandbox_mode", "read-only")
    if sb == "workspace-write":
        notes.append("Codex工作区可写")
    elif sb == "danger-full-access":
        notes.append("Codex完全命令执行")
    if cp.get("codex_trust_mcp"):
        notes.append("Codex MCP")
    cm = cp.get("cursor_exec_mode", "ask")
    if cm == "agent_safe":
        notes.append("Cursor智能审批执行")
    elif cm == "agent_force":
        notes.append("Cursor直接命令执行")
    if cp.get("cursor_approve_mcps"):
        notes.append("Cursor MCP")
    if not notes:
        return cp, ""
    ws_short = Path(cp.get("agent_workspace_dir") or DEFAULT_AGENT_WORKSPACE_DIR).name
    return cp, f"🛡️ 电脑端执行权限：{' · '.join(notes)}（目录: {ws_short}）"


def _apply_parent_controls(
    payload: dict[str, Any],
    *,
    advanced_token: str | None = None,
) -> tuple[dict[str, Any], str | None]:
    """Apply parent control updates and return (controls_dict, error_code_or_none)."""
    tok = str(advanced_token or payload.get("advanced_token") or "").strip()
    admin_unlocked = RUNTIME.verify_advanced_token(tok) is not None
    if not admin_unlocked:
        return RUNTIME.controls.to_dict(), "advanced_unlock_required"

    mode = payload.get("cloud_mode")
    if mode in ("hybrid", "offline"):
        RUNTIME.controls.cloud_mode = mode
    backend = payload.get("cloud_backend")
    if isinstance(backend, str) and backend.strip():
        norm = normalize_cloud_backend(backend)
        if norm in VALID_CLOUD_BACKENDS:
            RUNTIME.controls.cloud_backend = norm
    codex_model = payload.get("codex_model")
    if isinstance(codex_model, str) and codex_model.strip():
        RUNTIME.controls.codex_model = normalize_codex_model(codex_model)
    if "vision_cloud_consent" in payload:
        RUNTIME.controls.vision_cloud_consent = bool(payload["vision_cloud_consent"])
    if "onkyo_l1_enabled" in payload:
        RUNTIME.controls.onkyo_l1_enabled = bool(payload["onkyo_l1_enabled"])
    if "onkyo_ducking_enabled" in payload:
        RUNTIME.controls.onkyo_ducking_enabled = bool(payload["onkyo_ducking_enabled"])
    if "home_l1_enabled" in payload:
        RUNTIME.controls.home_l1_enabled = bool(payload["home_l1_enabled"])
    if "cloud_lookup_enabled" in payload:
        RUNTIME.controls.cloud_lookup_enabled = bool(payload["cloud_lookup_enabled"])
    if "voiceprint_enabled" in payload:
        enabled = bool(payload["voiceprint_enabled"])
        RUNTIME.controls.voiceprint_enabled = enabled
        if not enabled:
            for live in RUNTIME.sessions.values():
                live.clear_draft()
        RUNTIME.store.set_setting("voiceprint_enabled", "1" if enabled else "0")
    if "family_daily_mode" in payload:
        fdm_enabled = bool(payload["family_daily_mode"])
        RUNTIME.controls.family_daily_mode = fdm_enabled
        RUNTIME.store.set_setting("family_daily_mode", "1" if fdm_enabled else "0")
    if "tts_engine_mode" in payload:
        raw_tts_mode = str(payload["tts_engine_mode"] or "").strip().lower()
        if raw_tts_mode in TTS_ENGINE_MODES:
            RUNTIME.controls.tts_engine_mode = raw_tts_mode
            RUNTIME.store.set_setting("tts_engine_mode", raw_tts_mode)
    if "cloud_turn_budget" in payload:
        try:
            budget = int(payload["cloud_turn_budget"])
            RUNTIME.controls.cloud_turn_budget = max(0, min(500, budget))
        except (TypeError, ValueError):
            pass
    fh_updates = normalize_freehand_params(payload)
    RUNTIME.controls.freehand.update(fh_updates)
    cli_changed = bool(fh_updates)
    if payload.get("codex_reasoning_effort") in ("low", "medium", "high"):
        RUNTIME.controls.codex_reasoning_effort = str(payload["codex_reasoning_effort"])
        cli_changed = True
    if "codex_timeout_s" in payload:
        try:
            RUNTIME.controls.codex_timeout_s = max(15, min(180, int(payload["codex_timeout_s"])))
            cli_changed = True
        except (TypeError, ValueError):
            pass
    if "codex_ephemeral" in payload:
        RUNTIME.controls.codex_ephemeral = bool(payload["codex_ephemeral"])
        cli_changed = True
    if isinstance(payload.get("cursor_cli_model"), str) and payload["cursor_cli_model"].strip():
        RUNTIME.controls.cursor_cli_model = payload["cursor_cli_model"].strip()[:64]
        cli_changed = True
    if "cursor_cli_timeout_s" in payload:
        try:
            RUNTIME.controls.cursor_cli_timeout_s = max(15, min(180, int(payload["cursor_cli_timeout_s"])))
            cli_changed = True
        except (TypeError, ValueError):
            pass
    if payload.get("cursor_cli_mode") in ("ask", "plan"):
        RUNTIME.controls.cursor_cli_mode = str(payload["cursor_cli_mode"])
        if RUNTIME.controls.cursor_exec_mode in ("ask", "plan"):
            RUNTIME.controls.cursor_exec_mode = str(payload["cursor_cli_mode"])
        cli_changed = True
    if payload.get("codex_sandbox_mode") in ("read-only", "workspace-write", "danger-full-access"):
        RUNTIME.controls.codex_sandbox_mode = str(payload["codex_sandbox_mode"])
        cli_changed = True
    if "codex_trust_mcp" in payload:
        RUNTIME.controls.codex_trust_mcp = bool(payload["codex_trust_mcp"])
        cli_changed = True
    if payload.get("cursor_exec_mode") in ("ask", "plan", "agent_safe", "agent_force"):
        RUNTIME.controls.cursor_exec_mode = str(payload["cursor_exec_mode"])
        if RUNTIME.controls.cursor_exec_mode in ("ask", "plan"):
            RUNTIME.controls.cursor_cli_mode = RUNTIME.controls.cursor_exec_mode
        cli_changed = True
    if "cursor_approve_mcps" in payload:
        RUNTIME.controls.cursor_approve_mcps = bool(payload["cursor_approve_mcps"])
        cli_changed = True
    if isinstance(payload.get("agent_workspace_dir"), str) and payload["agent_workspace_dir"].strip():
        ws_candidate = payload["agent_workspace_dir"].strip()[:240]
        if ws_candidate.startswith("/") and ".." not in ws_candidate.split("/"):
            RUNTIME.controls.agent_workspace_dir = ws_candidate
            cli_changed = True
    if cli_changed:
        RUNTIME.store.set_setting(
            "cli_params_json",
            json.dumps(RUNTIME.controls.cli_params_dict(), ensure_ascii=False),
        )
    return RUNTIME.controls.to_dict(), None


@app.post("/api/parent/controls")
async def update_parent_controls(request: Request, payload: dict[str, Any] = Body(...)):
    """Parent toggle for hybrid/offline mode, cloud backend, cloud turn budget, and advanced controls."""
    tok = request.headers.get("X-Advanced-Token") or payload.get("advanced_token")
    updated, err = _apply_parent_controls(payload, advanced_token=tok)
    if err:
        return JSONResponse({"ok": False, "error": err, "controls": updated}, status_code=403)
    return JSONResponse({"ok": True, "controls": updated, "cloud_backends": describe_cloud_backends(RUNTIME.controls.codex_model, RUNTIME.controls.freehand)})


def _resolve_admin_member(member_id: str | None):
    mid = str(member_id or "").strip()
    if not mid:
        return None
    member = RUNTIME.store.get_member(mid)
    if not member:
        return None
    if not _is_admin_member(member.member_id, member.display_name, member.role):
        return None
    return member


def _freehand_denial(member) -> str:
    if not member:
        return 'unlock'
    if _privacy_locked(member.member_id):
        return 'privacy'
    if not member.effective_agent_policy()["allow_node_tasks"]:
        return 'member_tasks'
    workflow = load_role_workflow(member.role)
    if "parent_node_tasks" not in role_workflows.effective_tools(workflow):
        return 'role_tasks'
    return ''


def _can_access_freehand(member) -> bool:
    return not _freehand_denial(member)


app.include_router(build_operations(
    RUNTIME, _resolve_admin_member, _effective_member_advanced_policy, _can_access_freehand,
))


@app.get("/api/parent/advanced/status")
async def get_advanced_config_status(member_id: str = ""):
    member = _resolve_admin_member(member_id)
    return JSONResponse(
        {
            "ok": True,
            "is_admin": member is not None,
            "passcode_configured": bool(RUNTIME.store.get_setting("advanced_passcode_hash", "").strip()),
            "allowed_workspaces": list(ALLOWED_WORKSPACE_PRESETS),
        }
    )


@app.post("/api/parent/advanced/setup_passcode")
async def setup_advanced_passcode(request: Request, payload: dict[str, Any] = Body(...)):
    """Set or update the 6-digit Advanced Config passcode (separate from Pad unlock PIN)."""
    member = _resolve_admin_member(payload.get("member_id"))
    if not member:
        return JSONResponse({"ok": False, "error": "admin_only"}, status_code=403)
    new_code = str(payload.get("passcode") or "").strip()
    if not _is_valid_six_digit_passcode(new_code):
        return JSONResponse({"ok": False, "error": "passcode_must_be_6_digits"}, status_code=400)

    existing_hash = RUNTIME.store.get_setting("advanced_passcode_hash", "").strip()
    if existing_hash:
        tok = request.headers.get("X-Advanced-Token") or payload.get("advanced_token")
        cur_code = str(payload.get("current_passcode") or "").strip()
        if not (RUNTIME.verify_advanced_token(tok) or _check_pin(cur_code)):
            return JSONResponse({"ok": False, "error": "current_passcode_or_unlock_required"}, status_code=403)

    RUNTIME.store.set_setting("advanced_passcode_hash", _hash_advanced_passcode(new_code))
    pending = [RUNTIME.revoke_advanced_token(t) for t in list(RUNTIME.advanced_tokens)]
    RUNTIME.freehand_sessions.focus.reset()
    sessions = list(RUNTIME.sessions.values())
    for session in sessions:
        _clear_personal(session, "passcode_changed")
    for session in sessions:
        await _cancel_active_turn(session)
    await asyncio.gather(*(job for job in pending if job is not None))
    new_tok, ttl_s = RUNTIME.issue_advanced_token(member.member_id)
    return JSONResponse(
        {
            "ok": True,
            "passcode_configured": True,
            "advanced_token": new_tok,
            "expires_in_s": ttl_s,
            "verified_via": "passcode_setup",
        }
    )


@app.post("/api/parent/advanced/unlock")
async def unlock_advanced_config(payload: dict[str, Any] = Body(...)):
    member = _resolve_admin_member(payload.get("member_id"))
    if not member:
        return JSONResponse({"ok": False, "error": "admin_only"}, status_code=403)

    method = str(payload.get("method") or "passcode").strip().lower()
    if method != "passcode":
        return JSONResponse({"ok": False, "error": "passcode_required"}, status_code=403)

    # Only an explicitly supplied passcode can mint this grant.
    stored_hash = RUNTIME.store.get_setting("advanced_passcode_hash", "").strip()
    if not stored_hash:
        return JSONResponse({"ok": False, "error": "passcode_not_configured"}, status_code=400)
    code = str(payload.get("passcode") or "").strip()
    if not _check_pin(code):
        return JSONResponse({"ok": False, "error": "invalid_passcode"}, status_code=403)
    tok, ttl_s = RUNTIME.issue_advanced_token(member.member_id)
    return JSONResponse(
        {
            "ok": True,
            "advanced_token": tok,
            "expires_in_s": ttl_s,
            "verified_via": "passcode",
        }
    )


@app.post("/api/parent/advanced/lock")
async def lock_advanced_config(request: Request, payload: dict[str, Any] = Body(default={})):
    """Immediately revoke an active Advanced Config unlock token."""
    tok = request.headers.get("X-Advanced-Token") or (payload or {}).get("advanced_token")
    owner = RUNTIME.verify_advanced_token(tok)
    if owner is not None:
        reason = str((payload or {}).get("reason") or "manual_or_unspecified")
        allowed_reasons = {
            "manual", "websocket_disconnected", "member_switch", "identity_lock",
            "non_admin_member", "expired", "manual_or_unspecified",
        }
        if reason not in allowed_reasons:
            reason = "manual_or_unspecified"
        _record_lock_event(None, f"advanced_lock:{reason}")
    pending = RUNTIME.revoke_advanced_token(tok)
    if pending is not None:
        return JSONResponse({"ok": True, "broker_revoked": await pending})
    return JSONResponse({"ok": True})


@app.get("/api/parent/advanced/member_policies")
async def get_member_advanced_policies():
    """Return member-scoped advanced policies for every household member."""
    policies: dict[str, dict[str, Any]] = {}
    for m in RUNTIME.store.list_members():
        policies[m.member_id] = _effective_member_advanced_policy(m.member_id, m.display_name, m.role)
    return JSONResponse({"ok": True, "policies": policies})


@app.post("/api/parent/advanced/member_policies/{member_id}")
async def update_member_advanced_policy(
    member_id: str,
    request: Request,
    payload: dict[str, Any] = Body(...),
):
    """Update one household member's isolated advanced policy (requires Cedric/爸爸 unlock token)."""
    tok = str(request.headers.get("X-Advanced-Token") or payload.get("advanced_token") or "").strip()
    if RUNTIME.verify_advanced_token(tok) is None:
        return JSONResponse({"ok": False, "error": "advanced_unlock_required"}, status_code=403)
    member = RUNTIME.store.get_member(member_id)
    if not member:
        return JSONResponse({"ok": False, "error": "member_not_found"}, status_code=404)

    is_admin = _is_admin_member(member.member_id, member.display_name, member.role)
    overrides = _load_member_advanced_overrides()
    cur = dict(overrides.get(member_id) or {})

    if "desktop_agent_enabled" in payload:
        cur["desktop_agent_enabled"] = bool(payload["desktop_agent_enabled"])
    if "public_skill_enabled" in payload:
        cur["public_skill_enabled"] = payload["public_skill_enabled"] is True
    if "public_method_enabled" in payload:
        cur["public_method_enabled"] = payload["public_method_enabled"] is True
    if "public_coach_enabled" in payload:
        cur["public_coach_enabled"] = payload["public_coach_enabled"] is True
    can_desktop_cli = bool(cur.get("desktop_agent_enabled", is_admin))

    if "cloud_backend" in payload:
        raw_b = str(payload.get("cloud_backend") or "").strip().lower()
        if raw_b == "inherit":
            cur.pop("cloud_backend", None)
        elif raw_b == "auto":
            cur["cloud_backend"] = "auto"
        else:
            norm_b = normalize_cloud_backend(raw_b)
            if norm_b in VALID_CLOUD_BACKENDS:
                cur["cloud_backend"] = "local_qwen4" if (not can_desktop_cli and norm_b in DESKTOP_CLI_BACKENDS) else norm_b
    if "tts_engine_mode" in payload:
        raw_t = str(payload.get("tts_engine_mode") or "").strip().lower()
        if raw_t == "auto" or raw_t in TTS_ENGINE_MODES:
            cur["tts_engine_mode"] = raw_t
    if "vision_cloud_consent" in payload:
        cur["vision_cloud_consent"] = bool(payload["vision_cloud_consent"])
    if "cloud_lookup_enabled" in payload:
        cur["cloud_lookup_enabled"] = bool(payload["cloud_lookup_enabled"])
    if "cloud_turn_budget" in payload:
        try:
            cur["cloud_turn_budget"] = max(0, min(500, int(payload["cloud_turn_budget"])))
        except (TypeError, ValueError):
            pass

    if can_desktop_cli:
        if payload.get("codex_sandbox_mode") in ("read-only", "workspace-write", "danger-full-access"):
            cur["codex_sandbox_mode"] = str(payload["codex_sandbox_mode"])
        if "codex_trust_mcp" in payload:
            cur["codex_trust_mcp"] = bool(payload["codex_trust_mcp"])
        if payload.get("cursor_exec_mode") in ("ask", "plan", "agent_safe", "agent_force"):
            cur["cursor_exec_mode"] = str(payload["cursor_exec_mode"])
        if "cursor_approve_mcps" in payload:
            cur["cursor_approve_mcps"] = bool(payload["cursor_approve_mcps"])
        if isinstance(payload.get("agent_workspace_dir"), str) and payload["agent_workspace_dir"].strip():
            ws_val = payload["agent_workspace_dir"].strip()[:240]
            if ws_val.startswith("/") and ".." not in ws_val.split("/"):
                cur["agent_workspace_dir"] = ws_val

    overrides[member_id] = cur
    _save_member_advanced_overrides(overrides)
    if 'desktop_agent_enabled' in payload and not cur['desktop_agent_enabled']:
        await _withdraw_task_access(member_id)
    effective = _effective_member_advanced_policy(member.member_id, member.display_name, member.role)
    return JSONResponse({"ok": True, "member_id": member_id, "policy": effective})


def _role_workflows_response() -> dict[str, Any]:
    return {
        "ok": True,
        "roles": {
            role: {
                **load_role_workflow(role),
                "available_workflows": list(role_workflows.ROLE_WORKFLOWS[role]),
                "available_tools": list(role_workflows.allowed_tools_for_role(role)),
            }
            for role in role_workflows.ROLES
        },
        "workflows": role_workflows.WORKFLOWS,
        "tool_labels": role_workflows.TOOL_LABELS,
    }


@app.get("/api/parent/advanced/role_workflows")
async def get_role_workflows(request: Request):
    if RUNTIME.verify_advanced_token(request.headers.get("X-Advanced-Token")) is None:
        return JSONResponse({"ok": False, "error": "advanced_unlock_required"}, status_code=403)
    return JSONResponse(_role_workflows_response(), headers={"Cache-Control": "no-store"})


@app.post("/api/parent/advanced/role_workflows/{role}")
async def update_role_workflow(role: str, request: Request, payload: dict[str, Any] = Body(...)):
    token_owner = RUNTIME.verify_advanced_token(request.headers.get("X-Advanced-Token"))
    if token_owner is None or _resolve_admin_member(token_owner) is None:
        return JSONResponse({"ok": False, "error": "advanced_unlock_required"}, status_code=403)
    if role not in role_workflows.ROLES:
        return JSONResponse({"ok": False, "error": "未知角色"}, status_code=404)
    try:
        if payload.get("reset") is True and set(payload) == {"reset"}:
            updated = role_workflows.default_workflow(role)
        else:
            updated = role_workflows.validate_workflow(role, payload, load_role_workflow(role))
    except ValueError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    saved = {r: load_role_workflow(r) for r in role_workflows.ROLES}
    saved[role] = updated
    RUNTIME.store.set_setting(role_workflows.SETTING_KEY, json.dumps(saved, ensure_ascii=False))
    if 'parent_node_tasks' not in role_workflows.effective_tools(updated):
        for member in RUNTIME.store.list_members():
            if member.role == role:
                await _withdraw_task_access(member.member_id)
    return JSONResponse(_role_workflows_response(), headers={"Cache-Control": "no-store"})


@app.get("/api/parent/advanced/terminal_access")
async def get_terminal_access(request: Request):
    owner = RUNTIME.verify_advanced_token(request.headers.get("X-Advanced-Token"))
    if owner is None or _resolve_admin_member(owner) is None:
        return JSONResponse({"ok": False, "error": "advanced_unlock_required"}, status_code=403)
    key = _terminal_browser_key(request.cookies.get(_TERMINAL_COOKIE))
    sessions = [s for s in RUNTIME.sessions.values() if key and s.terminal_browser_key == key]
    shared = _load_shared_terminals()
    remembered = bool(key and (shared is None or key in shared))
    for s in sessions:
        remembered = remembered or s.shared_terminal_seen or bool(shared and (_terminal_keys(s) & shared))
    return JSONResponse({
        "ok": True,
        "connected": bool(sessions),
        "personal": bool(sessions) and all(_is_personal_terminal(s) for s in sessions),
        "remembered_shared": remembered,
        "can_reset": bool(sessions) and remembered and all(_declares_personal_terminal(s) for s in sessions),
    }, headers={"Cache-Control": "no-store"})


@app.post("/api/parent/advanced/terminal_access")
async def reset_terminal_access(request: Request, payload: dict[str, Any] = Body(...)):
    owner = RUNTIME.verify_advanced_token(request.headers.get("X-Advanced-Token"))
    if owner is None or _resolve_admin_member(owner) is None:
        return JSONResponse({"ok": False, "error": "advanced_unlock_required"}, status_code=403)
    if payload != {"reset_shared": True}:
        return JSONResponse({"ok": False, "error": "invalid_request"}, status_code=400)
    key = _terminal_browser_key(request.cookies.get(_TERMINAL_COOKIE))
    sessions = [s for s in RUNTIME.sessions.values() if key and s.terminal_browser_key == key]
    if not sessions or not all(_declares_personal_terminal(s) for s in sessions):
        return JSONResponse({"ok": False, "error": "请先将当前浏览器切换为个人手机或非客厅电脑。"}, status_code=400)
    shared = _load_shared_terminals()
    if shared is None:
        return JSONResponse({"ok": False, "error": "终端记录损坏，无法重置。"}, status_code=409)
    for s in sessions:
        shared -= _terminal_keys(s)
    RUNTIME.store.set_setting(_SHARED_TERMINALS_SETTING, json.dumps(sorted(shared)))
    for s in sessions:
        s.shared_terminal_seen = False
    return await get_terminal_access(request)


@app.get("/api/parent/advanced/lock_events")
async def get_lock_events(request: Request):
    if RUNTIME.verify_advanced_token(request.headers.get("X-Advanced-Token")) is None:
        return JSONResponse({"ok": False, "error": "advanced_unlock_required"}, status_code=403)
    events = list(getattr(RUNTIME, "lock_events", ()))
    return JSONResponse({"ok": True, "events": list(reversed(events))},
                        headers={"Cache-Control": "no-store"})


def _diagnostics_response() -> JSONResponse:
    return JSONResponse({
        "ok": True,
        "events": turn_diagnostics.list_events(RUNTIME.store, 50),
        "text_until": turn_diagnostics.text_until(RUNTIME.store),
        "text_ttl_s": turn_diagnostics.TEXT_TTL_S,
    }, headers={"Cache-Control": "no-store"})


@app.get("/api/parent/advanced/turn_diagnostics")
async def get_turn_diagnostics(request: Request):
    owner = RUNTIME.verify_advanced_token(request.headers.get("X-Advanced-Token"))
    if owner is None or _resolve_admin_member(owner) is None:
        return JSONResponse({"ok": False, "error": "advanced_unlock_required"}, status_code=403)
    return _diagnostics_response()


@app.post("/api/parent/advanced/turn_diagnostics")
async def update_turn_diagnostics(request: Request, payload: dict[str, Any] = Body(...)):
    owner = RUNTIME.verify_advanced_token(request.headers.get("X-Advanced-Token"))
    if owner is None or _resolve_admin_member(owner) is None:
        return JSONResponse({"ok": False, "error": "advanced_unlock_required"}, status_code=403)
    if set(payload) != {"store_text"} or not isinstance(payload["store_text"], bool):
        return JSONResponse({"ok": False, "error": "invalid_request"}, status_code=400)
    turn_diagnostics.set_text_enabled(RUNTIME.store, payload["store_text"])
    return _diagnostics_response()


@app.get("/api/household/agent_ops")
async def list_agent_ops(member_id: str | None = None, limit: int = 40):
    """Return recent cloud-agent tool operations and AB memory sync status."""
    ops = RUNTIME.store.list_agent_ops(member_id=(member_id or "").strip() or None, limit=limit)
    return JSONResponse({"ops": ops})


@app.get("/api/household/routing_logs")
async def list_routing_logs(member_id: str | None = None, limit: int = 50):
    """Return parent-only routing outcomes and optional advisory comparisons."""
    logs = RUNTIME.store.list_routing_logs(member_id=(member_id or "").strip() or None, limit=limit)
    summary = RUNTIME.store.routing_feedback_summary()
    return JSONResponse({"logs": logs, "summary": summary, "shadow_enabled": SETTINGS.xacr_shadow_enabled})


@app.post("/api/household/routing_logs/{log_id}/feedback")
async def submit_routing_feedback(log_id: int, payload: dict[str, Any] = Body(...)):
    """Parent lightweight outcome signal (good | too_slow | wrong_tier | bad_reply | '') for RSI reflection."""
    label = str(payload.get("label") or "").strip().lower()
    note = str(payload.get("note") or "").strip()
    try:
        ok = RUNTIME.store.set_routing_feedback(log_id, label=label, note=note)
    except ValueError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    if not ok:
        return JSONResponse({"ok": False, "error": "routing_log_not_found"}, status_code=404)
    return JSONResponse(
        {
            "ok": True,
            "log_id": log_id,
            "label": label,
            "summary": RUNTIME.store.routing_feedback_summary(),
        }
    )


def _home_location_payload() -> dict[str, Any]:
    city, lat, lon = RUNTIME.store.get_home_location()
    if lat is None or lon is None:
        lat, lon = SETTINGS.home_lat, SETTINGS.home_lon
        city = city or SETTINGS.home_city_label
    return {
        "city": city,
        "configured": home_location_configured(lat, lon),
    }


@app.get("/api/parent/location")
async def get_parent_location():
    """Return non-precise weather city configuration status."""
    return JSONResponse(_home_location_payload())


@app.post("/api/parent/location")
async def set_parent_location(payload: dict[str, Any] = Body(...)):
    """Parent-only home city configuration for read-only Open-Meteo weather queries."""
    city = str(payload.get("city") or "").strip()[:40]
    lat_raw = payload.get("lat")
    lon_raw = payload.get("lon")
    if lat_raw is not None and lon_raw is not None:
        try:
            lat = float(lat_raw)
            lon = float(lon_raw)
        except (TypeError, ValueError):
            return JSONResponse({"ok": False, "error": "经纬度格式无效"}, status_code=400)
        RUNTIME.store.set_home_location(city or "家里", lat, lon)
        return JSONResponse({"ok": True, "location": _home_location_payload()})

    if not city:
        return JSONResponse({"ok": False, "error": "请填写城市名称"}, status_code=400)
    geo = await geocode_city(city)
    if not geo.get("ok"):
        return JSONResponse({"ok": False, "error": geo.get("error", "城市解析失败")}, status_code=400)
    RUNTIME.store.set_home_location(str(geo["city"]), float(geo["lat"]), float(geo["lon"]))
    return JSONResponse({"ok": True, "location": _home_location_payload()})


@app.get("/api/parent/smart_turn/summary")
async def get_parent_smart_turn_summary():
    """Return local household Smart Turn calibration dataset counts and latest sweep status."""
    from .turn_calibration import summarize_dataset

    summary = summarize_dataset()
    summary["turn_detector_mode"] = RUNTIME.turn_detector_status
    return JSONResponse({"ok": True, **summary})


@app.post("/api/parent/smart_turn/samples")
async def post_parent_smart_turn_sample(payload: dict[str, Any] = Body(...)):
    """Save a locally labelled household audio clip for Smart Turn threshold calibration."""
    from .turn_calibration import save_labelled_sample, summarize_dataset

    b64 = str(payload.get("audio_b64") or "").strip()
    if not b64 or len(b64) > 3_000_000:
        return JSONResponse({"ok": False, "error": "audio_b64 缺失或超过大小上限"}, status_code=400)
    try:
        audio_bytes = base64.b64decode(b64)
    except Exception:
        return JSONResponse({"ok": False, "error": "audio_b64 解码失败"}, status_code=400)

    try:
        record = await asyncio.to_thread(
            save_labelled_sample,
            audio_bytes,
            label=str(payload.get("label") or ""),
            profile=str(payload.get("profile") or "child_relaxed"),
            mime_type=str(payload.get("mime_type") or "audio/wav"),
            speaker_note=str(payload.get("speaker_note") or ""),
        )
    except ValueError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    return JSONResponse({"ok": True, "sample": record, "summary": summarize_dataset()})


async def _send_json(ws: WebSocket, payload: dict[str, Any]) -> None:
    await ws.send_json(payload)


_STORY_TTS_CUES = (
    "从前", "很久很久以前", "睡前", "童话", "小故事", "讲一个", "讲个故事",
    "晚安", "萤火虫", "小青蛙", "小兔子", "小熊", "魔法", "森林里",
)


def _resolve_tts_engine_for_turn(mode: str, text: str) -> str:
    norm = str(mode or "kokoro").strip().lower()
    if norm == "omnivoice":
        return "omnivoice"
    if norm == "dual_story":
        stripped = (text or "").strip()
        if len(stripped) >= 60 and any(cue in stripped for cue in _STORY_TTS_CUES):
            return "omnivoice"
    return "kokoro"


def _session_auto_speak(session: SessionRecord) -> bool:
    """DuFlex: game companion and homework look stay silent unless the user asks."""
    scene = "game_companion" if session.game_context else (
        "homework" if session.homework_look else "public_chat"
    )
    mode = choose_output_mode(
        scene,
        role=session.member_role,
        game_context=bool(session.game_context),
        homework=bool(session.homework_look),
    )
    return should_auto_speak(mode)


def _mark_homework_look(session: SessionRecord, text: str, frames: list[VisionFrame]) -> None:
    session.homework_look = bool(frames) and classify_vision_scene(text, frames) == "homework_ocr"


def _skill_call_allowed(text: str, *, public: bool) -> bool:
    req = identify_skill(text)
    if req is None:
        return True
    return skill_is_applicable(RUNTIME.skill_contracts, req.skill, text, public=public)


def _looks_like_preference_statement(text: str) -> bool:
    clean = (text or "").strip()
    if not clean or any(token in clean for token in ("？", "?", "什么", "吗", "呢", "哪些", "啥")):
        return False
    return clean.startswith("我") or clean.startswith(("请记住", "记住", "请记下", "记下"))


def _observe_preference(session: SessionRecord, text: str, mode: object):
    if session.game_context or session.member_role not in {"child", "parent"}:
        return None
    if not _looks_like_preference_statement(text):
        return None
    scope = f"family:member:{session.member_id}"
    if not is_valid_family_scope(scope):
        return None
    return observe_preference_evidence(
        RUNTIME.evidence,
        scope=scope,
        role=session.member_role,
        mode=mode,
        utterance=text,
    )


def _schedule_playback_stop(ws: WebSocket, playback_id: str) -> None:
    async def _send_stop() -> None:
        try:
            await _send_json(ws, {"type": "playback_stop", "playback_id": playback_id})
        except Exception:
            pass

    try:
        asyncio.get_running_loop().create_task(_send_stop())
    except RuntimeError:
        pass


def _admit_turn_playback(
    ws: WebSocket,
    session: SessionRecord,
    turn: TurnScope,
) -> TurnPlayback | None:
    """Single speaking-arbitration entry point for ordinary, replay, bridge, and streaming TTS."""
    if not session.owns(turn) or session.satellite is None:
        return None
    playback = session.playback
    if playback is None or playback.turn is not turn:
        if playback is not None:
            playback.abort()
        private = bool(not session.satellite_public_only and (session.authorized() or (
            session.relay and session.relay.receiver is session and session.relay.consumed)))
        playback = TurnPlayback(
            RUNTIME.speech(),
            session.satellite,
            turn,
            private=private,
            receipts=session.playback_receipts,
            timeout_s=RUNTIME.playback_timeout_s,
            on_timeout=lambda pid: _schedule_playback_stop(ws, pid),
        )
        session.playback = playback
        if playback.state.value != "dispatched":
            logger.info(
                "Speech playback denied for %s (room=%s, turn=%d)",
                session.body_id,
                session.satellite_room,
                turn.turn_id,
            )
    return playback


def _prepare_turn_audio(
    ws: WebSocket,
    session: SessionRecord,
    turn: TurnScope,
    payload: dict[str, Any],
) -> bool:
    """Prepare one audio_chunk immediately before sending. Returns False if refused."""
    if not session.owns(turn):
        return False
    if session.satellite is None:
        return True
    playback = _admit_turn_playback(ws, session, turn)
    if playback is None:
        return False
    return playback.prepare(payload)


def _seal_turn_playback(session: SessionRecord, turn: TurnScope) -> None:
    pb = session.playback
    if pb is not None and pb.turn is turn:
        pb.seal()


def _abort_turn_playback(session: SessionRecord, turn: TurnScope) -> str | None:
    pb = session.playback
    if pb is not None and pb.turn is turn:
        return session.abort_playback()
    return None


def _relay_eligible(session, token):
    return bool(session.terminal_registered and not session.satellite_public_only
                and not session.satellite_dnd and not session.satellite_idle_screensaver
                and RUNTIME.satellite_sockets.get(session.body_id) is session.socket
                and _session_auto_speak(session)
                and RUNTIME.verify_advanced_token(token) == session.member_id
                and _resolve_admin_member(session.member_id))


async def _relay_output(pair, turn, text, tools):
    dst = pair.receiver
    ws = dst.socket

    def permitted():
        return (dst.owns(turn) and _is_personal_terminal(dst) and pair.current(_relay_eligible)
                and tools <= role_workflows.effective_tools(load_role_workflow(dst.member_role))
                and ("parent_node_tasks" not in tools or _can_access_freehand(_resolve_admin_member(dst.member_id))))

    try:
        if not permitted():
            return
        await _send_json(ws, {"type": "assistant_text", "turn_id": turn.turn_id, "text": text,
                              "decision": "status_relay", "phase": "direct", "route": "local",
                              "emotion": "gentle", "card": None})
        if permitted():
            await _stream_tts_reply(ws, dst, turn.turn_id, text, "gentle", relay_guard=permitted)
        if permitted():
            _seal_turn_playback(dst, turn)
    except WebSocketDisconnect:
        pass  # Unknown delivery; never retry a send.
    finally:
        pair.cancel()
        await _finish_turn_scope(ws, dst, turn)
        if dst.turn is turn:
            dst.state = "idle"
            await _send_json(ws, {"type": "turn_done", "turn_id": turn.turn_id})


async def _try_status_relay(src, turn, grant, text, tools):
    pair = src.relay
    if not pair or pair.sender is not src or pair.consumed:
        return False
    dst = pair.receiver
    if (grant != pair.sender_token or not pair.current(_relay_eligible) or not status_relay.idle(dst)
            or not tools <= role_workflows.effective_tools(load_role_workflow(src.member_role))):
        pair.cancel()
        await _send_json(src.socket, {"type": "status_relay", "status": "unavailable"})
        return False
    # Never overlap or replay dispatched segments. Drain only the acknowledged prefix.
    pb = src.playback
    if pb and pb.turn is turn:
        pb.seal()
        if not await pb.wait_played():
            pair.cancel()
            await _send_json(src.socket, {"type": "status_relay", "status": "unavailable"})
            return True  # original playback interrupted: no speech on either device
    if not src.owns(turn) or not pair.current(_relay_eligible) or not status_relay.idle(dst):
        pair.cancel()
        if src.owns(turn):
            await _send_json(src.socket, {"type": "status_relay", "status": "unavailable"})
        return True
    pair.consumed = True
    dst.advance_turn()
    dst.active_task = asyncio.create_task(_relay_output(pair, dst.turn, text, tools))
    await _send_json(src.socket, {"type": "status_relay", "status": "transferred"})
    return True


async def _speak_status(ws, session, turn, text, emotion, grant, tools):
    if await _try_status_relay(session, turn, grant, text, tools):
        return
    await _stream_tts_reply(ws, session, turn.turn_id, text, emotion, relay_status=(grant, tools))


async def _stream_tts_reply(
    ws: WebSocket,
    session: SessionRecord,
    turn_id: int,
    text: str,
    emotion: str,
    *,
    force: bool = False,
    relay_status=None,
    relay_guard=None,
) -> None:
    turn = session.turn
    if turn.turn_id != turn_id or not session.owns(turn):
        return
    if not force and not _session_auto_speak(session):
        return
    voice = session.voice
    speed = session.tts_speed
    member_adv_tts = _effective_member_advanced_policy(
        session.member_id,
        session.member_name,
        session.member_role,
    )["resolved_tts_engine_mode"]
    chosen_engine = _resolve_tts_engine_for_turn(member_adv_tts, text)
    first_limit = 18 if chosen_engine == "omnivoice" else None
    chunks = split_sentences_for_tts(text, first_chunk_max_chars=first_limit)
    if not chunks:
        return
    speaking_announced = False
    next_task: asyncio.Task[tuple[bytes, int]] | None = None

    def _synth_chunk(chunk_text: str) -> asyncio.Task[tuple[bytes, int]]:
        if chosen_engine == "kokoro":
            return asyncio.create_task(RUNTIME.tts.synthesize(chunk_text, voice=voice, speed=speed))
        return asyncio.create_task(
            RUNTIME.tts.synthesize(chunk_text, voice=voice, speed=speed, engine=chosen_engine)
        )

    try:
        next_task = _synth_chunk(chunks[0])

        for idx, chunk in enumerate(chunks):
            if not session.owns(turn):
                return
            current_task = next_task
            next_task = None
            assert current_task is not None
            try:
                wav_bytes, tts_ms = await current_task
                RUNTIME.meter.tts_samples_ms.append(tts_ms)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("TTS synthesis failed for chunk %r: %s", chunk, exc)
                if idx + 1 < len(chunks) and session.owns(turn):
                    next_task = _synth_chunk(chunks[idx + 1])
                continue

            if not session.owns(turn):
                return

            if relay_guard and not relay_guard():
                return
            if relay_status and session.relay:
                grant, tools = relay_status
                if await _try_status_relay(session, turn, grant, "".join(chunks[idx:]), tools):
                    return
            if session.satellite is not None:
                pb = _admit_turn_playback(ws, session, turn)
                if pb is None or pb.state.value != "dispatched":
                    return

            # Pre-synthesize the next chunk concurrently while sending the current chunk.
            if idx + 1 < len(chunks):
                next_task = _synth_chunk(chunks[idx + 1])

            if not speaking_announced:
                session.state = "speaking"
                try:
                    await _send_json(
                        ws,
                        {"type": "state", "state": "speaking", "emotion": emotion, "turn_id": turn_id},
                    )
                except Exception:
                    _abort_turn_playback(session, turn)
                    raise
                if not session.owns(turn):
                    _abort_turn_playback(session, turn)
                    return
                speaking_announced = True

            audio_payload: dict[str, Any] = {
                "type": "audio_chunk",
                "turn_id": turn_id,
                "seq": idx,
                "total": len(chunks),
                "text": chunk,
                "emotion": emotion,
                "tts_engine": chosen_engine,
                "wav_b64": base64.b64encode(wav_bytes).decode("ascii"),
                "elapsed_ms": tts_ms,
            }
            if relay_guard and not relay_guard():
                return
            if not _prepare_turn_audio(ws, session, turn, audio_payload):
                return

            try:
                await _send_json(ws, audio_payload)
            except Exception:
                _abort_turn_playback(session, turn)
                raise
    finally:
        if next_task is not None and not next_task.done():
            next_task.cancel()


class _StreamingTtsPipeline:
    """Prefetch-and-stream TTS chunks sentence-by-sentence while local LLM tokens are still arriving."""

    def __init__(
        self,
        ws: WebSocket,
        session: SessionRecord,
        turn_id: int,
        *,
        emotion: str = "happy",
    ) -> None:
        self.ws = ws
        self.session = session
        self.turn_id = turn_id
        self._turn = session.turn
        self.emotion = emotion
        self.ready_to_send = asyncio.Event()
        self._queue: asyncio.Queue[tuple[str, asyncio.Task[tuple[bytes, int]]] | None] = asyncio.Queue()
        self._worker: asyncio.Task[None] | None = None
        self._speaking_announced = False
        self.enqueued_count = 0
        self.sent_chunks = 0
        self.enqueued_texts: list[str] = []
        member_adv_tts = _effective_member_advanced_policy(
            session.member_id,
            session.member_name,
            session.member_role,
        )["resolved_tts_engine_mode"]
        self._member_adv_tts = member_adv_tts

    def _current(self) -> bool:
        return self._turn.turn_id == self.turn_id and self.session.owns(self._turn)

    def _start_worker(self) -> None:
        if self._worker is None:
            self._worker = asyncio.create_task(self._drain())

    async def enqueue_sentence(self, sentence: str) -> None:
        if not self._current():
            return
        first_limit = (
            18
            if self.enqueued_count == 0
            and _resolve_tts_engine_for_turn(self._member_adv_tts, sentence) == "omnivoice"
            else None
        )
        chunks = split_sentences_for_tts(sentence, first_chunk_max_chars=first_limit)
        if not chunks:
            return
        self._start_worker()
        for chunk in chunks:
            if not self._current():
                return
            chosen_engine = _resolve_tts_engine_for_turn(self._member_adv_tts, chunk)
            if chosen_engine == "kokoro":
                synth_task = asyncio.create_task(
                    RUNTIME.tts.synthesize(chunk, voice=self.session.voice, speed=self.session.tts_speed)
                )
            else:
                synth_task = asyncio.create_task(
                    RUNTIME.tts.synthesize(
                        chunk,
                        voice=self.session.voice,
                        speed=self.session.tts_speed,
                        engine=chosen_engine,
                    )
                )
            self.enqueued_count += 1
            self.enqueued_texts.append(chunk)
            await self._queue.put((chunk, synth_task))

    async def _drain(self) -> None:
        await self.ready_to_send.wait()
        seq = 0
        while True:
            item = await self._queue.get()
            if item is None:
                break
            chunk, synth_task = item
            if not self._current():
                if not synth_task.done():
                    synth_task.cancel()
                continue
            try:
                wav_bytes, tts_ms = await synth_task
                RUNTIME.meter.tts_samples_ms.append(tts_ms)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Streaming TTS prefetch failed for %r: %s", chunk, exc)
                continue
            if not self._current():
                continue
            if self.session.satellite is not None:
                pb = _admit_turn_playback(self.ws, self.session, self._turn)
                if pb is None or pb.state.value != "dispatched":
                    continue
            if not self._speaking_announced:
                self.session.state = "speaking"
                try:
                    await _send_json(
                        self.ws,
                        {"type": "state", "state": "speaking", "emotion": self.emotion, "turn_id": self.turn_id},
                    )
                except Exception:
                    _abort_turn_playback(self.session, self._turn)
                    raise
                if not self._current():
                    _abort_turn_playback(self.session, self._turn)
                    return
                self._speaking_announced = True
            try:
                await _send_json(
                    self.ws,
                    {
                        "type": "assistant_delta",
                        "turn_id": self.turn_id,
                        "seq": seq,
                        "text": chunk,
                    },
                )
            except Exception:
                _abort_turn_playback(self.session, self._turn)
                raise
            if not self._current():
                _abort_turn_playback(self.session, self._turn)
                return
            chosen_engine = _resolve_tts_engine_for_turn(self._member_adv_tts, chunk)
            audio_payload: dict[str, Any] = {
                "type": "audio_chunk",
                "turn_id": self.turn_id,
                "seq": seq,
                "total": max(seq + 1, self.enqueued_count),
                "text": chunk,
                "emotion": self.emotion,
                "tts_engine": chosen_engine,
                "wav_b64": base64.b64encode(wav_bytes).decode("ascii"),
                "elapsed_ms": tts_ms,
            }
            if not _prepare_turn_audio(self.ws, self.session, self._turn, audio_payload):
                continue
            try:
                await _send_json(self.ws, audio_payload)
            except Exception:
                _abort_turn_playback(self.session, self._turn)
                raise
            seq += 1
            self.sent_chunks += 1

    async def finish(self) -> None:
        self.ready_to_send.set()
        if self._worker is None:
            return
        await self._queue.put(None)
        try:
            await self._worker
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("Streaming TTS worker exited: %s", exc)

    def cancel(self) -> None:
        if self._worker is not None and not self._worker.done():
            self._worker.cancel()
        while not self._queue.empty():
            try:
                item = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if item is not None:
                _, task = item
                if not task.done():
                    task.cancel()


_THINKING_STAGE_LABELS: dict[str, str] = {
    "hearing": "🎧 正在认真听清你说的话…",
    "routing": "🌱 小树正在动脑筋想一想…",
    "searching": "🔍 正在帮你查阅科普资料与视频…",
    "deep_thinking": "🧠 深脑正在努力思考…",
    "organizing": "📝 正在整理答案并准备朗读…",
}


def _build_thinking_state_payload(
    turn_id: int,
    *,
    stage: str,
    emotion: str = "thinking",
    backend: str = "",
    stage_label: str = "",
) -> dict[str, Any]:
    """Build a backward-compatible `state` WS payload with granular thinking stage metadata."""
    label = stage_label
    if not label:
        if stage == "deep_thinking":
            if backend == "local_qwen4":
                label = "🧠 本地深脑正在努力思考…"
            elif backend:
                label = "✨ 云端大脑正在深度思考…"
            else:
                label = _THINKING_STAGE_LABELS["deep_thinking"]
        else:
            label = _THINKING_STAGE_LABELS.get(stage, "🌱 小树正在动脑筋想一想…")
    payload: dict[str, Any] = {
        "type": "state",
        "state": "thinking",
        "emotion": emotion,
        "stage": stage,
        "stage_label": label,
        "turn_id": turn_id,
    }
    if backend:
        payload["backend"] = backend
    return payload


def _approve_member(msg: dict[str, Any]) -> bool:
    """Issue only a short grant for this socket. Never return administrator credentials."""
    return bool(RUNTIME.verify_advanced_token(msg.get("advanced_token"))) or _check_pin(str(msg.get("passcode", "")))


def _check_pin(code: str) -> bool:
    now = time.monotonic()
    attempts = RUNTIME.member_attempts
    while attempts and attempts[0] <= now - 60:
        attempts.popleft()
    if len(attempts) >= 5:
        return False
    stored = RUNTIME.store.get_setting("advanced_passcode_hash", "")
    if stored and _is_valid_six_digit_passcode(code) and _verify_advanced_passcode(code, stored):
        attempts.clear()
        return True
    attempts.append(now)
    return False


def _local_terminal_inventory() -> list[dict[str, Any]]:
    return [
        {
            "id": s.body_id,
            "kind": s.kind,
            "room": "" if s.room.startswith("session-") else s.room,
            "online": s.online,
        }
        for s in RUNTIME.satellite_hub.list_satellites()
    ]


async def _local_assistant_status() -> dict[str, Any]:
    model_ok = await RUNTIME.router.check_fast_llm_health()
    ab = await RUNTIME.ab.get_status()
    try:
        memory_ready = await asyncio.to_thread(RUNTIME.ab.memory_ready)
    except Exception:
        memory_ready = False
    return {
        "ok": True,
        "assistant_service": "running",
        "local_model_ok": bool(model_ok),
        "local_model": SETTINGS.fast_llm_model if SETTINGS.fast_2b_enabled else SETTINGS.local_qwen4_model,
        "agent_bridge_connected": bool(ab.reachable),
        "family_memory_ready": bool(memory_ready),
        "family_daily_mode": bool(RUNTIME.controls.family_daily_mode),
        "mode": RUNTIME.controls.cloud_mode,
        "online_terminals": sum(1 for s in RUNTIME.satellite_hub.list_satellites() if s.online),
    }


def _record_lock_event(session: SessionRecord | None, reason: str, *, retained: bool = False) -> None:
    # Record lock diagnostics without storing credentials, audio or conversation text.
    event = {
        "ts": int(time.time()),
        "session_id": session.session_id if session else "",
        "member_id": session.member_id if session else "",
        "terminal_kind": session.satellite_kind if session else "",
        "reason": reason,
        "action": "restricted_turn" if retained else "locked",
    }
    events = getattr(RUNTIME, "lock_events", None)
    if events is None:
        events = deque(maxlen=100)
        RUNTIME.lock_events = events
    events.append(event)
    logger.info(
        "Session access event session=%s member=%s terminal=%s reason=%s action=%s",
        event["session_id"], event["member_id"], event["terminal_kind"], reason, event["action"],
    )


def _terminal_keys(session: SessionRecord) -> set[str]:
    keys = {"body:" + session.body_id} if session.body_id else set()
    if session.terminal_browser_key:
        keys.add(session.terminal_browser_key)
    return keys


def _declares_personal_terminal(session: SessionRecord) -> bool:
    if not session.terminal_registered or session.satellite_public_only or session.satellite is None:
        return False
    if session.satellite.is_public_domain:
        return False
    body = session.body_id.lower()
    if body.startswith(("pad-", "esp32", "esp32_box-")):
        return False
    if session.satellite_kind == "phone":
        return True
    if session.satellite_kind == "desktop":
        return session.satellite_room.strip().lower() not in {"living_room", "living-room", "客厅"}
    return False


def _remember_shared_terminal(session: SessionRecord) -> None:
    if _declares_personal_terminal(session):
        return
    session.shared_terminal_seen = True
    shared = _load_shared_terminals()
    if shared is None:
        return
    keys = _terminal_keys(session)
    if not keys <= shared:
        RUNTIME.store.set_setting(_SHARED_TERMINALS_SETTING, json.dumps(sorted(shared | keys)))


def _is_personal_terminal(session: SessionRecord) -> bool:
    if not _declares_personal_terminal(session) or session.shared_terminal_seen:
        return False
    shared = _load_shared_terminals()
    return shared is not None and not (_terminal_keys(session) & shared)


def _clear_personal(session: SessionRecord, reason: str = "") -> None:
    if reason:
        _record_lock_event(session, reason)
    if session.relay:
        session.relay.cancel()
    session.clear_draft()
    session.public_lesson = ""
    session.set_observation(None)
    session.admin_header = ""
    RUNTIME.pedagogy_state.clear_session(session.session_id)
    session.portrait.clear()
    session.private_until = 0.0
    session.history_token = ""
    session.private_member = ""
    session.history.clear()
    session.last_public_topic = ""
    session.last_reply = ""
    session.last_routing_log_id = 0
    session.game_context = None


async def _finish_turn_scope(ws: WebSocket, session: SessionRecord, turn: TurnScope,
                             *, done_sent: bool = False, replay: bool = False) -> None:
    """Close even on cancellation; never clear a replacement binding's state."""
    expired = session.turn is turn and session.private_grant_expired()
    if session.playback is not None and session.playback.turn is turn:
        if expired or not session.playback.sealed:
            pid = session.abort_playback()
            if pid and expired:
                _schedule_playback_stop(ws, pid)
    turn.close()
    if session.turn is not turn or not expired:
        return
    _clear_personal(session, "grant_expired")
    session.state = "idle"
    await _send_json(ws, {"type": "personal_access", "enabled": False})
    # A new turn may have started while delivering the lock notice.
    if session.turn is not turn or done_sent:
        return
    if replay:
        await _send_json(ws, {"type": "state", "state": "idle", "turn_id": turn.turn_id})
    else:
        await _send_json(ws, {"type": "turn_done", "turn_id": turn.turn_id})


async def _handle_identity(ws: WebSocket, session: SessionRecord, msg: dict[str, Any]) -> None:
    """Require a separate, affirmative capture. A probe never mints a grant."""
    action = msg.get("action")
    bound = session.member_id
    grant = session.history_token
    vault = FaceVault(RUNTIME.store)
    ok = False
    text = "请先结束当前对话，核对成员、同意选项和家长密码。"
    probe = action == "probe"
    observation = Observation({}, bound)
    session.set_observation(None)

    def approved() -> bool:
        return bool(grant and grant == session.history_token and bound == session.private_member
                    and bound == session.member_id and session.authorized()
                    and session.member_role in {"parent", "child"})

    try:
        if (msg.get("consent") is not True or msg.get("member_id") != bound
                or action not in ("probe", "enroll", "forget")):
            return
        if session.active_task and not session.active_task.done():
            if not probe:
                return
            await _cancel_active_turn(session)
        if not probe and not (approved() and _check_pin(str(msg.pop("passcode", "")))):
            return
        if action == "forget":
            vault.forget(bound)
            text, ok = "已移除当前成员的长期人脸登记。", True
            return
        raw = msg.pop("frames", None)
        if not isinstance(raw, list) or len(raw) != (1 if probe else 3):
            raise ValueError
        samples = []
        for item in raw:
            frames = parse_ws_images([item])
            if not frames:
                raise ValueError
            vectors = await asyncio.to_thread(extract_vectors, frames[0])
            if not vectors or (not probe and len(vectors) != 1):
                raise ValueError
            samples.extend(vectors)
        if session.member_id != bound:
            return
        if probe:
            observation = vault.observe(samples, bound)
            if not observation.matches:
                raise ValueError
            text = "请在 20 秒内说一句话，需要已启用的成员声纹。"
        else:
            if not approved():
                return
            vault.enroll(bound, samples)
            text = "已在本机加密登记，可随时撤销。"
        ok = True
    except Exception:
        # Decoder/model errors may contain sensitive input. Never forward or log them.
        text = ("没有可靠匹配，已切回公开模式。" if probe else
                "未完成。请检查本机模型与密钥，登记时仅本人入镜，已有登记请先撤销。")
    finally:
        msg.clear()
        if probe and session.member_id == bound:
            if set(observation.matches) != {bound}:
                _clear_personal(session, "face_identity_conflict")
                await _send_json(ws, {"type": "personal_access", "enabled": False, "identity_lock": True})
            session.set_observation(observation)
        await _send_json(ws, {"type": "identity_result", "member_id": bound, "ok": ok, "text": text})


_LESSON_FOLLOW_UPS = {"还是没懂", "我还是没懂", "再举两个例子", "我想练习"}


def _draft_allowed(session: SessionRecord, observation: Observation, fact: str) -> bool:
    # Check enrollment at both ends of the handoff. No raw samples or free text.
    if (not RUNTIME.controls.voiceprint_enabled or session.member_id != observation.context
            or set(observation.matches) != {session.member_id}):
        return False
    memory_workflow = load_role_workflow(session.member_role)
    if ("ab_memory_search" not in role_workflows.effective_tools(memory_workflow)
            or memory_workflow["workflow"] in {"local_readonly", "conversation", "guest_public"}):
        return False
    member = RUNTIME.store.get_member(session.member_id)
    if not member or member.role != session.member_role or member.role not in {"parent", "child"}:
        return False
    mode = member.effective_ai_prefs().get("memory_mode")
    if not fact or durable_fact("记住" + fact, member.role, mode) != fact:
        return False
    try:
        return bool(RUNTIME.store.voiceprint_counts().get(session.member_id)
                    and FaceVault(RUNTIME.store).current(observation))
    except VAULT_ERRORS:
        return False


async def _confirm_draft(ws: WebSocket, session: SessionRecord, msg: dict[str, Any]) -> None:
    # The client cannot supply / edit the fact or reuse a previous unlock.
    draft, grant = session.draft, session.history_token
    session.clear_draft()
    result = "未保存。请重新确认当前成员与记忆设置。"
    if (draft and grant and msg.get("confirm") is True and msg.get("history_token") == grant
            and session.authorized() and msg.get("member_id") == session.member_id == session.private_member
            and time.monotonic() < draft.deadline and _draft_allowed(session, draft.observation, draft.fact)):
        answer = await personal_answer(RUNTIME.ab, "记住" + draft.fact, session.member_id,
                                       session.member_role, "explicit", bitemporal=RUNTIME.bitemporal)
        if answer and answer[1] in {"saved", "updated", "duplicate"}:
            result = "已确认这条个人偏好。"
    await _send_json(ws, {"type": "memory_draft_result", "text": result})


async def _public_turn(ws: WebSocket, session: SessionRecord, turn_id: int, text: str,
                       frames: list[VisionFrame], *, solo: Observation | None = None) -> None:
    """An unverified selection grants public answers, never profile access or delegation."""
    turn = session.turn
    if turn.turn_id != turn_id or not session.owns(turn):
        return
    session.history.clear()
    session.last_reply = ""
    session.last_public_topic = ""
    _mark_homework_look(session, text, frames)
    plain = not frames and session.game_context is None
    request = identify(text) if plain else None
    if (plain and session.public_lesson in LESSONS and time.monotonic() < session.public_lesson_until
            and text.rstrip("。！？?!") in _LESSON_FOLLOW_UPS):
        request = Resource(session.public_lesson, "practice")
    session.public_lesson = ""
    answer = await RUNTIME.coach.answer(RUNTIME.ab, request, lambda: False) if request else None
    if not session.owns(turn):
        return
    reviewed_topic = request.topic if request and answer and request.topic in LESSONS else ""
    if plain and solo and not answer:
        fact = durable_fact(text, session.member_role, "explicit")
        if (fact and 0 <= time.monotonic() - solo.created <= MAX_AGE
                and _draft_allowed(session, solo, fact)):
            session.keep_draft(PreferenceDraft(fact, solo, time.monotonic() + 60))
            answer = Answer("还没有保存。请在一分钟内解锁当前成员，再确认是否记住。", "memory_pending")
    if not answer and not frames and not session.game_context and not mixed_help(text):
        if _skill_call_allowed(text, public=True):
            answer = await RUNTIME.skills.answer(RUNTIME.ab, RUNTIME.store, text, lambda: False, public=True)
        if not session.owns(turn):
            return
        if not answer:
            answer = await RUNTIME.methods.answer(RUNTIME.ab, text, lambda: False)
    if not session.owns(turn):
        return
    if not answer and mixed_help(text):
        answer = Answer("我不会转发这段话。请单独说题目，例如“带我练习时间换算”。", "clarify_locally")
    if not answer and (private_cue(text) or recall_subject(text) or withdrawal(text) or classify_tool_intent(text) == INTENT_MEMORY or
                       re.search(r"记住|记下|记一下|我的偏好|我的兴趣|我的爱好|我最近在学|我在学什么", text)):
        answer = Answer("请先点成员旁的锁，请家长为你开启个人对话。", "member_locked")
    if not answer:
        local = await RUNTIME.router.slow_reason(
            session.session_id, TurnInput(text=text[:240], member_id="guest", member_role="guest",
                member_name="访客", vision_frames=frames, allow_cloud_vision=False,
                allow_external_lookup=False, web_search_enabled=False, recommend_links_enabled=False,
                child_safe_filter_enabled=True,
                workflow_prompt=role_workflows.workflow_prompt(
                    load_role_workflow("guest")),
                workflow_tools=()),
            reason="public_only", backend="local_qwen4", allow_cloud_fallback=False,
        )
        answer = Answer(local.reply, "public_local")
    if not session.owns(turn):
        return
    if reviewed_topic:
        session.public_lesson = reviewed_topic
        session.public_lesson_until = time.monotonic() + 120
    await _send_json(ws, {"type": "assistant_text", "text": answer.text, "route": "local",
                          "decision": answer.source, "phase": "direct", "emotion": "gentle",
                          "public_mode": True,
                          "turn_id": turn_id, "card": None})
    if not session.owns(turn):
        return
    await _stream_tts_reply(ws, session, turn_id, answer.text, "gentle")
    if session.owns(turn):
        _seal_turn_playback(session, turn)
        session.state = "idle"
        await _send_json(ws, {"type": "turn_done", "turn_id": turn_id})


async def _handle_turn(
    ws: WebSocket,
    session: SessionRecord,
    turn_id: int,
    *,
    raw_text: str | None = None,
    audio_bytes: bytes | None = None,
    mime_type: str = "audio/wav",
    vision_frames: list[VisionFrame] | None = None,
    override_backend: str = "",
    override_depth: str = "",
    override_output_length: str = "",
    force_deep: bool = False,
    admin_token: str = "",
) -> None:
    turn = session.turn
    if turn.turn_id != turn_id:
        return

    # Consume only on an actual turn, not the microphone's preceding interrupt.
    previous_focus, session.last_focus_answer = session.last_focus_answer, None
    done_sent = False

    diag: dict[str, Any] = {
        "session_id": session.session_id,
        "terminal_kind": session.satellite_kind,
        "input": "voice" if audio_bytes is not None else "text",
        "intent": "conversation",
        "tools": [],
        "outcome": "completed",
    }
    diag_reply = ""

    async def send(payload: dict[str, Any]) -> None:
        nonlocal done_sent, diag_reply
        # A send can itself suspend. Never continue under a different binding.
        if not session.owns(turn):
            raise asyncio.CancelledError
        if payload.get("type") == "assistant_text" and payload.get("phase") != "bridge":
            diag_reply = str(payload.get("text") or "")
            diag["backend"] = str(payload.get("cloud_backend") or payload.get("route") or "")
            if payload.get("decision"):
                diag["decision"] = str(payload["decision"])
        elif payload.get("type") == "error":
            diag["outcome"] = "error"
        if payload.get("type") == "turn_done":
            _seal_turn_playback(session, turn)
        await _send_json(ws, payload)
        if payload.get("type") == "turn_done":
            done_sent = True
        if not session.owns(turn):
            raise asyncio.CancelledError

    t_turn_start = time.perf_counter()
    asr_ms = 0
    child_text = (raw_text or "").strip()
    frames = list(vision_frames or [])
    ducked = False
    solo = None
    identity_restricted = False
    identity_locked = False
    retained_unlock = False
    try:
        if not session.owns(turn):
            return
        observed = session.observation
        session.set_observation(None)
        if (RUNTIME.controls.onkyo_l1_enabled and RUNTIME.controls.onkyo_ducking_enabled
                and session.member_role in {"parent", "child"}
                and load_role_workflow(session.member_role)["workflow"] in {"parent_assistant", "child_learning"}):
            ducked = await RUNTIME.onkyo.duck_living_room(l1_enabled=True)
            if not session.owns(turn):
                return
        if audio_bytes is not None:
            session.state = "thinking"
            await send(
                _build_thinking_state_payload(turn_id, stage="hearing", emotion="curious"),
            )
            enrolled_vps = (
                RUNTIME.store.list_voiceprints() if RUNTIME.controls.voiceprint_enabled else {}
            )
            if enrolled_vps:
                tr, sp_res = await asyncio.gather(
                    RUNTIME.asr.transcribe(audio_bytes, mime_type=mime_type),
                    RUNTIME.speaker_id.identify(audio_bytes, mime_type=mime_type, enrolled=enrolled_vps),
                )
            else:
                tr = await RUNTIME.asr.transcribe(audio_bytes, mime_type=mime_type)
                sp_res = None
            if not session.owns(turn):
                return
            if sp_res is not None:
                score = turn_diagnostics.number(getattr(sp_res, "score", None))
                second = turn_diagnostics.number(getattr(sp_res, "second_best_score", None))
                diag["voiceprint"] = {
                    "reason": str(getattr(sp_res, "reason", "") or ""),
                    "matched": bool(sp_res.matched),
                    "candidate_id": str(getattr(sp_res, "candidate_id", None) or (sp_res.member_id or "")),
                    "score": score,
                    "second_score": second,
                    "margin": round(score - second, 3) if score is not None and second is not None else None,
                    "duration_s": turn_diagnostics.number(getattr(sp_res, "duration_s", 0.0)),
                    "audio_duration_s": turn_diagnostics.number(getattr(tr, "duration_s", 0.0)),
                    "threshold": turn_diagnostics.number(getattr(RUNTIME.speaker_id, "threshold", SETTINGS.speaker_threshold)),
                    "required_margin": turn_diagnostics.number(getattr(RUNTIME.speaker_id, "margin", SETTINGS.speaker_margin)),
                }
                vp = diag["voiceprint"]
                logger.info(
                    "Voiceprint check session=%s member=%s terminal=%s reason=%s score=%s second=%s margin=%s duration_s=%s",
                    session.session_id, session.member_id, session.satellite_kind, vp["reason"],
                    vp["score"], vp["second_score"], vp["margin"], vp["duration_s"],
                )
            else:
                diag["voiceprint"] = {
                    "reason": "disabled" if not RUNTIME.controls.voiceprint_enabled else "no_enrolled"}
            voice = sp_res.member_id if sp_res and sp_res.matched else None
            valid_voice = (voice and voice in enrolled_vps and RUNTIME.controls.voiceprint_enabled
                           and RUNTIME.store.list_voiceprints(voice) == {voice: enrolled_vps[voice]})
            found = RUNTIME.store.get_member(voice) if valid_voice else None
            try:
                decision = decide(session.member_id, found.member_id if found else None,
                                  observed, FaceVault(RUNTIME.store), voice_attempted=bool(enrolled_vps))
            except VAULT_ERRORS:
                decision = Decision(None, "unavailable", True)
            diag["identity_decision"] = str(decision.reason)
            if decision.reason == "joint" and not decision.lock:
                solo = observed
            if decision.lock:
                speaker_reason = (
                    str(getattr(sp_res, "reason", "") or decision.reason)
                    if sp_res and not observed and not sp_res.matched else decision.reason
                )
                token_owner = RUNTIME.verify_advanced_token(admin_token or session.admin_header)
                personal_grant = bool(
                    session.private_member == session.member_id
                    and session.private_until > time.monotonic()
                )
                preserve = bool(
                    decision.reason == "uncertain"
                    and observed is None
                    and speaker_reason in {"audio_too_short", "low_confidence", "ambiguous"}
                    and _is_personal_terminal(session)
                    and session.member_role in {"parent", "child"}
                    and (token_owner == session.member_id or (personal_grant and not token_owner))
                )
                if preserve:
                    identity_restricted = True
                    retained_unlock = True
                    _record_lock_event(session, f"voiceprint:{speaker_reason}", retained=True)
                else:
                    if decision.member and decision.member != session.member_id:
                        lock_reason = "voiceprint:different_member"
                    elif decision.reason == "uncertain":
                        lock_reason = f"voiceprint:{speaker_reason}"
                    else:
                        lock_reason = f"identity:{decision.reason}"
                    RUNTIME.revoke_advanced_token(admin_token)
                    RUNTIME.revoke_advanced_token(session.admin_header)
                    admin_token = ""
                    identity_locked = True
                    _clear_personal(session, lock_reason)
                    await send({"type": "personal_access", "enabled": False, "identity_lock": True,
                                "reason": lock_reason})
            if decision.member and found and decision.member != session.member_id:
                _bind_session_member(session, found)
                turn = session.turn  # identity handoff only; no new privileges
                await send({"type": "member_updated", **_session_member_sync(session),
                                      "context_turns": 0, "via": "voiceprint", "identity": decision.reason})
            elif decision.lock and not decision.member:
                reason = sp_res.reason if sp_res and not observed and not sp_res.matched else decision.reason
                await send({"type": "speaker_uncertain", "reason": reason,
                                      "retained_unlock": retained_unlock,
                                      "turn_id": turn_id})
            if observed and decision.member:
                await send({"type": "identity_result", "ok": True,
                                      "member_id": session.member_id,
                                      "text": "多人同框，仅用公共对话。" if decision.reason == "group"
                                      else "人脸与说话人一致，权限未提升。"})
            if identity_locked:
                # A confidently recognized different member may use that member's daily access.
                # Unknown or conflicting speakers remain restricted for this turn.
                recognized_handoff = bool(
                    decision.reason == "voiceprint" and found is not None
                    and decision.member == found.member_id == session.member_id
                )
                if not recognized_handoff:
                    identity_restricted = True
            asr_ms = tr.elapsed_ms
            RUNTIME.meter.asr_samples_ms.append(asr_ms)
            child_text = correct_household_terms(tr.text.strip())
            await send(
                {
                    "type": "transcript",
                    "text": child_text,
                    "duration_s": tr.duration_s,
                    "elapsed_ms": asr_ms,
                    "turn_id": turn_id,
                },
            )

        # Ignore punctuation-only ASR artifacts like "。" / "？" / "..." so they never trigger hallucinated LLM replies
        if not frames and not re.sub(r"[\s。，？！,.?!…·、;；:：\"'“”‘’()（）]+", "", child_text):
            child_text = ""

        if not child_text and frames:
            child_text = "请看看这张画面，告诉我你看到了什么！"
        if not child_text:
            session.state = "idle"
            await send({"type": "state", "state": "idle", "emotion": "curious", "turn_id": turn_id})
            await send({"type": "turn_done", "turn_id": turn_id})
            return

        _mark_homework_look(session, child_text, frames)
        RUNTIME.stats["total_turns"] += 1
        if frames:
            RUNTIME.stats["vision_turns"] += 1

        # 1. Deterministic child safety & emergency stop gate.
        safety = check_child_input(child_text)
        if safety.action == "stop":
            RUNTIME.stats["safety_stops"] += 1
            await RUNTIME.router.cancel_session_slow_path(session.session_id)
            if not session.owns(turn):
                return
            session.state = "stopped"
            await send(
                {
                    "type": "assistant_text",
                    "text": safety.reply,
                    "route": "local",
                    "phase": "safety",
                    "emotion": "gentle",
                    "card": None,
                    "elapsed_ms": 0,
                    "turn_id": turn_id,
                },
            )
            await send({"type": "stopped", "reason": safety.reason, "turn_id": turn_id})
            return

        if safety.action == "block":
            RUNTIME.stats["safety_blocks"] += 1
            await send(
                {
                    "type": "assistant_text",
                    "text": safety.reply,
                    "route": "local",
                    "phase": "safety",
                    "emotion": "gentle",
                    "card": {"title": "安全小提醒", "points": ["危险的事情不尝试", "有疑问先问爸爸妈妈"], "kind": "safety"},
                    "elapsed_ms": 0,
                    "turn_id": turn_id,
                },
            )
            await _stream_tts_reply(ws, session, turn_id, safety.reply, "gentle")
            if not session.owns(turn):
                return
            session.state = "idle"
            await send({"type": "turn_done", "turn_id": turn_id})
            return

        if re.search(r"路由器", child_text) and re.search(r"重启|重置|重新启动|reboot", child_text, re.I):
            await send({"type": "assistant_text", "text": "未执行重启。请管理员在高级配置中核实目标并单独确认。",
                        "route": "local", "phase": "direct", "decision": "router_confirmation_required",
                        "emotion": "gentle", "card": None, "turn_id": turn_id})
            session.state = "idle"
            await send({"type": "turn_done", "turn_id": turn_id})
            return
        plain = not frames and not session.game_context
        compute = compute_center.requested(child_text) if plain else None
        query = RUNTIME.ha_readonly.query(child_text) if plain and not compute else None
        if compute or query:
            diag["intent"] = "compute_center" if compute else "ha_readonly"
            grant = admin_token or session.admin_header

            include_tasks = False

            def may_read_home():
                member = _resolve_admin_member(RUNTIME.verify_advanced_token(grant))
                return bool(member and member.member_id == session.member_id and session.owns(turn)
                            and not identity_restricted and not identity_locked and not session.satellite_public_only
                            and _is_personal_terminal(session) and not _privacy_locked(member.member_id)
                            and session.daily_access(family_daily_mode=RUNTIME.controls.family_daily_mode)
                            and (not include_tasks or _can_access_freehand(member))
                            and "home_status" in role_workflows.effective_tools(load_role_workflow(member.role)))

            denied = "未提供设备状态。请家长在个人终端解锁高级配置并核对家庭读取权限。"
            reply, card = denied, None
            if may_read_home():
                if compute:
                    include_tasks = compute in ('overview', 'compare', 'windows') and _can_access_freehand(
                        _resolve_admin_member(session.member_id))
                    reply, card = await compute_center.answer(compute, RUNTIME, grant, session.member_id,
                                                              allow_tasks=include_tasks)
                else:
                    reply = await RUNTIME.ha_readonly.answer(query)
            if not session.owns(turn):
                return
            if not may_read_home():
                reply, card = denied, None
            await send({"type": "assistant_text", "text": reply, "route": "local", "phase": "direct",
                        "decision": diag["intent"], "emotion": "gentle", "card": card, "turn_id": turn_id})
            if reply != denied and may_read_home():
                await _stream_tts_reply(ws, session, turn_id, reply, "gentle", relay_guard=may_read_home)
            if session.owns(turn):
                session.state = "idle"
                await send({"type": "turn_done", "turn_id": turn_id})
            return
        # Keep desktop session information out of ordinary model prompts, history and speech transcripts.
        continuing = task_focus.continues_answer(child_text, previous_focus)
        followup = continuing or task_focus.is_followup(child_text)
        if followup or (re.search(r"free\s*hand|弗里汉德", child_text, re.I) and re.search(
            r"会话|进度|任务状态|历史记录|注入|发送消息|session", child_text, re.I
        )):
            diag["intent"] = "freehand_sessions"
            grant = admin_token or session.admin_header
            def denial() -> str:
                if identity_restricted:
                    return 'identity'
                if session.satellite_public_only or (followup and not _is_personal_terminal(session)):
                    return 'terminal'
                member = _resolve_admin_member(RUNTIME.verify_advanced_token(grant))
                if not member or member.member_id != session.member_id:
                    return 'unlock'
                if not session.daily_access(family_daily_mode=RUNTIME.controls.family_daily_mode):
                    return 'personal'
                return _freehand_denial(member)

            def allowed() -> bool:
                return not denial()

            denied = {
                'identity': '这次没能确认说话人。请在自己的手机上解锁后改用文字查询。',
                'terminal': '请在个人手机或个人电脑上独立解锁后查询，不能在共享终端查看。',
                'unlock': '请在这台设备选择与电脑相同的家长，解锁高级配置后再问。',
                'personal': '当前不能查看个人内容。请先在这台设备解锁个人对话，再确认高级配置已解锁。',
                'privacy': '当前成员的安全锁已开启，不能查看工作进度。请先核对个人解锁状态。',
                'member_tasks': '当前成员未获准查询电脑任务。请到“高级 → 模型与工具权限”，选自己，在“Agent 目录白名单”下查看“允许通过对话查询电脑端正在推进的任务”。不用改目录或开启编程 Agent。',
                'role_tasks': '家长工作流未开放电脑任务。请到“高级 → 角色与技能 → 家长”查看“电脑节点任务”。“本地只读”和“纯对话”不支持此查询。',
            }
            reply_text = "请先在这台设备解锁高级配置，再核对“模型与工具权限”和“角色与技能”中的任务查看权限。"
            rows = None
            focus_card = None
            if followup:
                reason = denial()
                diag['focus_result'] = reason or 'interrupted'
                fh = RUNTIME.freehand_sessions
                mid = session.member_id
                ref = None if reason else fh.focus.get(mid)
                if reason:
                    reply_text = denied[reason]
                elif task_focus.asks_status(child_text) or not ref:
                    state, seconds = fh.focus.status(mid)
                    diag['focus_result'] = state
                    reply_text = task_focus.describe_status(state, seconds)
                    if state == 'missing' and task_focus.asks_xiaoshu(child_text):
                        reply_text = '请先在电脑上明确选择小舒研发这项工作并分享进度。没有查询其他任务。'
                    elif state == 'missing' and re.search('codex', child_text, re.I):
                        reply_text = '还没有关注 Codex 任务，请先在电脑端确认要分享的工作。'
                elif not task_focus.source_matches(child_text, ref):
                    diag['focus_result'] = 'mismatch'
                    reply_text = ('请先在电脑上明确选择小舒研发这项工作并分享进度。没有查询其他任务。'
                                  if task_focus.asks_xiaoshu(child_text) else '当前关注的是另一种工具的任务，没有改选或查询它。')
                elif continuing and (not previous_focus or ref is not previous_focus.focus):
                    diag['focus_result'] = 'changed'
                    reply_text = '上次的任务已变更或无法接续。请问“我关注的任务怎么样了？”来查当前任务。'
                else:
                    try:
                        info = await member_call(RUNTIME, grant, fh.session_info, ref.sid)
                    except (OSError, ValueError):
                        info = None
                    if not session.owns(turn):
                        return
                    reason = denial()
                    if reason:
                        diag['focus_result'] = reason
                        reply_text = denied[reason]
                    elif RUNTIME.freehand_sessions is not fh or fh.focus.get(mid) is not ref:
                        diag['focus_result'] = 'changed'
                        reply_text = '关注的任务已变更或过期，请重新查询。'
                    elif info is None:
                        if isinstance(fh, TaskClient):
                            # A mobile grant may lapse while the desktop still has access.
                            diag['focus_result'] = 'read_unavailable'
                            reply_text = '这次查询暂时不可用，已保留关注。请核对电脑连接和手机的分享许可。'
                        else:
                            fh.focus.end(mid, 'unavailable')
                            diag['focus_result'] = 'unavailable'
                            reply_text = task_focus.describe_status('unavailable', 0)
                    else:
                        last = previous_focus if previous_focus and previous_focus.focus is ref else None
                        reply_text, focus_card = task_focus.answer(child_text, ref, info, last)
                        session.last_focus_answer = task_focus.LastAnswer(ref, info['updated'], time.monotonic())
                        diag['focus_result'] = 'read_ok'
            elif allowed():
                try:
                    rows = await member_call(RUNTIME, grant, RUNTIME.freehand_sessions.sessions)
                except (OSError, ValueError):
                    if allowed():
                        reply_text = 'Freehand 会话暂不可用，未确认运行状态。'
                if not session.owns(turn):
                    return
            if rows is not None and allowed():
                running = sum(row["activity"] == "running" for row in rows)
                unknown = sum(row["activity"] == "unknown" for row in rows)
                latest = ""
                if rows:
                    updated = time.strftime("%m月%d日 %H:%M", time.localtime(rows[0]["updated"]))
                    latest_state = {"running": "运行中", "idle": "空闲", "unknown": "状态未确认"}[rows[0]["activity"]]
                    latest = f"最近会话{latest_state}，最后更新于 {updated}。"
                reply_text = (f"Freehand 可见 {len(rows)} 个会话，{running} 个正在运行，{unknown} 个状态未确认。{latest}"
                              "请在高级配置的 Freehand 窗口查看任务进展或确认发送消息。")
            await send({"type": "assistant_text", "text": reply_text, "route": "local", "phase": "direct",
                        "decision": "freehand_sessions", "emotion": "gentle", "card": focus_card, "turn_id": turn_id,
                        "focus_notice": bool(followup and not focus_card and allowed())})
            if followup:
                # A follow-up is answered only on the asking terminal. Do not forward
                # via a previously paired status relay, even during speech synthesis.
                if allowed():
                    await _stream_tts_reply(ws, session, turn_id, reply_text, "gentle", relay_guard=allowed)
            elif rows is not None and allowed():
                await _speak_status(ws, session, turn, reply_text, "gentle", grant, {"parent_node_tasks"})
            else:
                await _stream_tts_reply(ws, session, turn_id, reply_text, "gentle")
            if session.owns(turn):
                session.state = "idle"
                await send({"type": "turn_done", "turn_id": turn_id})
            return
        if not frames and incomplete_utterance(child_text):
            diag["intent"] = "incomplete"
            reply_text = "这句话好像还没说完，请把想问的问题或想做的事情继续说完。"
            await send({"type": "assistant_text", "text": reply_text, "route": "local",
                        "phase": "direct", "decision": "incomplete_utterance", "emotion": "gentle",
                        "card": None, "turn_id": turn_id})
            await _stream_tts_reply(ws, session, turn_id, reply_text, "gentle")
            if session.owns(turn):
                session.state = "idle"
                await send({"type": "turn_done", "turn_id": turn_id})
            return
        if not session.daily_access(family_daily_mode=RUNTIME.controls.family_daily_mode):
            await _public_turn(ws, session, turn_id, child_text, frames, solo=solo)
            return
        # 1.5. Zero-latency instant voice commands (no LLM call; inspired by freefall).
        instant = match_instant_command(child_text)
        instant_workflow = load_role_workflow(session.member_role)["workflow"] if instant is not None else ""
        instant_workflow_blocked = bool(
            instant is not None and instant.action.startswith("onkyo_")
            and (instant_workflow in {"conversation", "local_readonly", "guest_public"}
                 or session.member_role not in {"parent", "child"})
        )
        if instant is not None and (identity_restricted or instant_workflow_blocked):
            if identity_restricted:
                reply_text = "这一句没能确认说话人，刚才的操作没有执行。请再说一次，或使用文字输入。"
            else:
                reply_text = "当前角色工作流不允许控制家庭设备，刚才的操作没有执行。"
            await send({"type": "assistant_text", "text": reply_text, "route": "local",
                        "phase": "direct",
                        "decision": "identity_restricted" if identity_restricted else "workflow_restricted",
                        "emotion": "gentle",
                        "card": None, "turn_id": turn_id})
            await _stream_tts_reply(ws, session, turn_id, reply_text, "gentle")
            if session.owns(turn):
                session.state = "idle"
                await send({"type": "turn_done", "turn_id": turn_id})
            return
        if instant is not None:
            RUNTIME.stats["instant_commands"] += 1
            RUNTIME.meter.instant_commands += 1
            reply_text = instant.reply
            emotion = "happy"

            if instant.action == "replay":
                if session.last_reply:
                    reply_text = session.last_reply
                    emotion = session.last_emotion
                else:
                    reply_text = "我刚才还没开始讲呢，你想问小树什么呀？"
                    emotion = "curious"
            elif instant.action in ("speed_slower", "speed_faster"):
                session.tts_speed = round(max(0.85, min(1.25, session.tts_speed + instant.delta)), 2)
                await send(
                    {"type": "client_control", "action": "speed", "value": session.tts_speed, "turn_id": turn_id},
                )
            elif instant.action in ("volume_up", "volume_down"):
                await send(
                    {"type": "client_control", "action": "volume", "delta": instant.delta, "turn_id": turn_id},
                )
            elif instant.action.startswith("onkyo_"):
                action_map = {
                    "onkyo_mute": ("mute", None),
                    "onkyo_unmute": ("unmute", None),
                    "onkyo_vol_down": ("volume_down", int(instant.delta)),
                    "onkyo_vol_up": ("volume_up", int(instant.delta)),
                }
                l1_act, l1_val = action_map[instant.action]
                res = await RUNTIME.onkyo.execute_l1(
                    l1_act,
                    zone_id="main",
                    value=l1_val,
                    l1_enabled=RUNTIME.controls.onkyo_l1_enabled,
                )
                if not res.ok:
                    reply_text = (
                        "客厅功放控制还没开启哦，请爸爸妈妈在家长面板打开开关！"
                        if not RUNTIME.controls.onkyo_l1_enabled
                        else f"客厅功放暂时没响应：{res.detail}"
                    )
                    emotion = "gentle"

            await send(
                {
                    "type": "assistant_text",
                    "text": reply_text,
                    "route": "local",
                    "phase": "instant",
                    "emotion": emotion,
                    "card": None,
                    "elapsed_ms": 0,
                    "turn_id": turn_id,
                },
            )
            await _stream_tts_reply(ws, session, turn_id, reply_text, emotion)
            if not session.owns(turn):
                return
            _record_turn_summary(session, child_text, reply_text, f"instant:{instant.action}", asr_ms, 0, t_turn_start)
            await send(
                {"type": "meter", "meter": RUNTIME.meter.snapshot(RUNTIME.controls.cloud_turn_budget, len(session.history) // 2)},
            )
            session.state = "idle"
            await send({"type": "turn_done", "turn_id": turn_id})
            return

        # 2. Local MI50 fast path decision (with host-assembled scoped `family:*` long-term memory).
        session.state = "thinking"
        await send(
            _build_thinking_state_payload(turn_id, stage="routing", emotion="curious"),
        )
        bound_id = session.member_id
        active_member_obj = RUNTIME.store.get_member(session.member_id)
        active_ai_prefs = (
            active_member_obj.effective_ai_prefs()
            if active_member_obj is not None
            else {
                "max_record_s": 20,
                "max_input_chars": 240,
                "reasoning_depth": "balanced",
                "output_length_mode": "auto",
                "web_search_enabled": False,
                "recommend_links_enabled": False,
                "cn_resources_enabled": True,
                "overseas_resources_enabled": False,
                "child_safe_filter_enabled": session.member_role == "child",
                "resource_sites": ["bilibili", "cctv", "kepuchina", "baike"],
                "cn_video_sites": ["bilibili", "cctv"],
            }
        )
        member_adv = _effective_member_advanced_policy(bound_id, session.member_name, session.member_role)
        role_workflow = load_role_workflow(session.member_role)
        role_tools = role_workflows.effective_tools(role_workflow)
        status_query = local_status_query(child_text) if not frames else None
        diag["intent"] = status_query or classify_tool_intent(child_text) or (
            "memory" if private_cue(child_text) or recall_subject(child_text) else "conversation")
        direct: Answer | None = None
        resource = identify(child_text) if not frames and session.game_context is None else None
        if (not frames and session.game_context is None and session.last_public_topic
                and child_text.rstrip("。！？?!") in _LESSON_FOLLOW_UPS):
            resource = Resource(session.last_public_topic, "practice")
        session.last_public_topic = ""

        def reserve(permission: str = "public_coach_enabled") -> bool:
            # No await between checking and charging a shared budget. Recheck after the lock.
            if (identity_restricted or identity_locked
                    or role_workflow["workflow"] in {"local_readonly", "conversation", "guest_public"}
                    or load_role_workflow(session.member_role)["workflow"] in {"local_readonly", "conversation", "guest_public"}):
                return False
            if (not session.owns(turn) or session.member_id != bound_id or not active_member_obj
                    or session.member_role not in {"child", "parent"} or override_backend
                    or not session.daily_access(family_daily_mode=RUNTIME.controls.family_daily_mode)
                    or not RUNTIME.controls.cloud_lookup_enabled
                    or RUNTIME.controls.cloud_mode != "hybrid"):
                return False
            policy = _effective_member_advanced_policy(bound_id, session.member_name, session.member_role)
            if (not policy.get(permission) or not policy["cloud_lookup_enabled"]
                    or policy["resolved_cloud_backend"] not in {"auto", "codex_exec"}
                    or RUNTIME.meter.cloud_calls_used >= min(int(policy["cloud_turn_budget"]),
                                                            RUNTIME.controls.cloud_turn_budget)):
                return False
            RUNTIME.meter.cloud_calls_used += 1
            return True

        def current_workflow_policy() -> dict[str, Any]:
            current_member = RUNTIME.store.get_member(bound_id)
            if current_member is None or current_member.role != session.member_role:
                return role_workflows.default_workflow("guest")
            return load_role_workflow(current_member.role)

        def make_tool_executor(executor_tools: frozenset[str], readonly: bool) -> HostToolExecutor:
            tool_executor = HostToolExecutor(
                workflow_policy=current_workflow_policy,
                turn=turn,
                owns_turn=session.owns,
                ab=RUNTIME.ab,
                store=RUNTIME.store,
                home_gateway=RUNTIME.home_gateway,
                member_id=session.member_id,
                member_role=session.member_role,
                onkyo_l1_enabled=RUNTIME.controls.onkyo_l1_enabled,
                agent_policy=active_member_obj.effective_agent_policy() if active_member_obj else None,
                ai_prefs=active_ai_prefs,
                allowed_tools=executor_tools,
                local_readonly=readonly,
                terminals_provider=_local_terminal_inventory,
                assistant_status_provider=_local_assistant_status,
            )
            original_execute = tool_executor.execute

            async def traced_execute(name: str, raw_args: Any, *, call_id: str = "") -> Any:
                entry = {"name": str(name)[:64], "status": "started"}
                if len(diag["tools"]) < 20:
                    diag["tools"].append(entry)
                try:
                    outcome = await original_execute(name, raw_args, call_id=call_id)
                except asyncio.CancelledError:
                    entry["status"] = "interrupted"
                    raise
                except Exception:
                    entry["status"] = "error"
                    raise
                entry["status"] = str(getattr(outcome[1], "status", ""))
                return outcome

            tool_executor.execute = traced_execute  # type: ignore[method-assign]
            return tool_executor

        async def read_status(executor: HostToolExecutor, name: str, backend: str) -> dict[str, Any]:
            started = time.perf_counter()
            try:
                result, step = await asyncio.wait_for(
                    executor.execute(name, {}, call_id=f"host-local-{name}"), timeout=8.0,
                )
                outcome = step.status
            except asyncio.TimeoutError:
                result = {"ok": False, "error": "读取本地状态超时，暂时无法确认。"}
                outcome = "error"
            except Exception as exc:
                logger.warning("Local status query failed (%s)", type(exc).__name__)
                result = {"ok": False, "error": "读取本地状态失败，暂时无法确认。"}
                outcome = "error"
            executor.require_current_turn()
            try:
                RUNTIME.store.record_agent_op(
                    member_id=bound_id, session_id=session.session_id, backend=backend,
                    model=SETTINGS.local_qwen4_model if backend == "local_qwen4" else "",
                    tool_name=name, args_summary="", result_summary="", status=outcome,
                    elapsed_ms=int((time.perf_counter() - started) * 1000),
                )
            except Exception:
                logger.warning("Failed to record local status query", exc_info=True)
            return result

        # Explicit overview requests need no model, private memory, or external lookup.
        # Keep specific questions (e.g. diagnosing a disconnect) on the evidence path.
        snapshot_ms = 0
        checks = status_snapshot.requested_status(child_text) if (
            not resource and not frames and not session.game_context and not mixed_help(child_text)
            and session.member_role in {"parent", "child"}
        ) else ()
        if checks:
            started = time.perf_counter()
            allowed = role_tools & role_workflows.SHARED_READ_TOOLS
            executor = make_tool_executor(allowed, True)
            results = {}
            for name in checks:
                if name in allowed and session.daily_access(family_daily_mode=RUNTIME.controls.family_daily_mode):
                    results[name] = await read_status(executor, name, "status_snapshot")
            executor.require_current_turn()
            # A role may have been narrowed while either read was pending.
            current = role_workflows.effective_tools(current_workflow_policy())
            if not session.daily_access(family_daily_mode=RUNTIME.controls.family_daily_mode):
                current = frozenset()
            parts = [
                status_snapshot.summarize(name, results[name], query=child_text)
                if name in results and name in current
                else f"当前未开放{role_workflows.TOOL_LABELS[name]}查询。"
                for name in checks
            ]
            direct = Answer("".join(parts), "status_snapshot")
            diag["intent"] = "+".join(checks)
            snapshot_ms = int((time.perf_counter() - started) * 1000)
        elif resource:
            direct = await RUNTIME.coach.answer(RUNTIME.ab, resource, reserve)
            if not direct and resource.kind == "practice":
                direct = Answer("这组练习还没通过共享检查。你可以先说说卡在哪一步。", "resource_unavailable")
        elif not frames and not session.game_context and active_member_obj and not mixed_help(child_text):
            if _skill_call_allowed(child_text, public=False):
                skill_readonly = bool(
                    identity_restricted or identity_locked
                    or role_workflow["workflow"] in {"local_readonly", "conversation", "guest_public"}
                )
                direct = await RUNTIME.skills.answer(
                    RUNTIME.ab, RUNTIME.store, child_text,
                    lambda: reserve("public_skill_enabled"),
                    anti_patterns=RUNTIME.skill_anti_patterns,
                    **({"public": True} if skill_readonly else {}),
                )
            if not session.owns(turn):
                return
            if not direct:
                direct = await RUNTIME.methods.answer(RUNTIME.ab, child_text,
                                                      lambda: reserve("public_method_enabled"))
        if not session.owns(turn):
            return
        if identity_restricted and (
            private_cue(child_text) or recall_subject(child_text) or withdrawal(child_text)
            or classify_tool_intent(child_text) == INTENT_MEMORY
            or re.search(r"记住|记下|记一下|我的偏好|我的兴趣|我的爱好", child_text)
        ):
            unlock_note = "原来的解锁仍然有效，" if retained_unlock else ""
            direct = Answer("这一句没能确认说话人，暂时没有读取或修改个人记忆。" + unlock_note + "请再说一次或使用文字输入。",
                            "identity_restricted")
        memory_enabled = "ab_memory_search" in role_tools
        memory_writable = memory_enabled and role_workflow["workflow"] not in {
            "local_readonly", "conversation", "guest_public"}
        explicit_memory = bool(
            private_cue(child_text) or recall_subject(child_text) or withdrawal(child_text)
            or classify_tool_intent(child_text) == INTENT_MEMORY
            or re.search(r"记住|记下|记一下|我的偏好|我的兴趣|我的爱好", child_text)
        )
        if (not identity_restricted and not direct and not resource and not frames
                and active_member_obj and not memory_enabled and explicit_memory):
            direct = Answer("当前角色工作流未开放个人记忆，这次没有读取或修改记忆。", "workflow_restricted")
        if (memory_enabled and not identity_restricted and not direct and not resource
                and not frames and active_member_obj):
            mode = active_ai_prefs.get("memory_mode")
            evidence = (None if session.game_context or not memory_writable
                        else _observe_preference(session, child_text, mode))
            candidate = "" if session.game_context else await nominate(child_text, session.member_role, mode)
            if (
                not candidate
                and evidence is not None
                and evidence.promote
                and evidence.canonical_request
            ):
                candidate = evidence.canonical_request
            if (session.member_id != bound_id or not session.owns(turn)
                    or not session.daily_access(family_daily_mode=RUNTIME.controls.family_daily_mode)):
                return
            current_memory_workflow = load_role_workflow(session.member_role)
            memory_enabled = "ab_memory_search" in role_workflows.effective_tools(current_memory_workflow)
            memory_writable = (memory_writable and memory_enabled
                               and current_memory_workflow["workflow"] not in {
                                   "local_readonly", "conversation", "guest_public"})
            memory_text = candidate or child_text
            if not memory_enabled:
                private = None
                if explicit_memory or candidate:
                    direct = Answer("当前角色工作流未开放个人记忆，这次没有读取或修改记忆。", "workflow_restricted")
            elif not memory_writable and not recall_subject(memory_text):
                private = None
                if explicit_memory:
                    direct = Answer("当前角色工作流只能读取个人记忆，这次没有修改记忆。", "workflow_restricted")
            else:
                private = await personal_answer(RUNTIME.ab, memory_text, bound_id, session.member_role,
                                                 mode, bitemporal=RUNTIME.bitemporal)
            if not session.owns(turn):
                return
            if direct and direct.source == "workflow_restricted":
                pass
            elif (memory_writable and not candidate and not session.game_context and private_cue(child_text)
                    and (not private or private[1] == "history_only")
                    and (proposal := await suggest(child_text, session.member_role, mode))):
                direct = Answer(proposal, "memory_confirm")
            elif (
                not candidate
                and evidence is not None
                and evidence.proposal
                and (not private or private[1] == "history_only")
            ):
                direct = Answer(evidence.proposal, "memory_confirm")
            elif private:
                direct = Answer(private[0], "memory_" + private[1])
            elif private_cue(child_text):
                direct = Answer("我没能确认这句偏好。可以试试“记住我喜欢科学”或“我喜欢什么”。",
                                "memory_clarify")
        if not direct and mixed_help(child_text):
            direct = Answer("我不会转发这段对话。可以单独说“分步教我分数比大小”“带我练习长方形面积”或“我还是不懂时间换算”。",
                            "clarify_locally")
        if not session.owns(turn):
            return

        memory_snippets: list[str] = []
        if (not direct and not identity_restricted and "ab_memory_search" in role_tools
                and needs_context(child_text) and active_member_obj):
            mem_items = await RUNTIME.ab.search_family_memories(
                query=child_text, allowed_scopes=allowed_scopes_for(bound_id, session.member_role), limit=3,
            )
            memory_snippets = [f"[{it.scope}] {it.content}" for it in mem_items]
        if not session.owns(turn) or session.member_id != bound_id:
            return
        max_in_chars = int(active_ai_prefs.get("max_input_chars") or 240)
        if len(child_text) > max_in_chars:
            child_text = child_text[:max_in_chars]
        active_av = AVATARS_BY_ID.get(session.avatar_id)
        turn_in = TurnInput(
            text=child_text,
            history=[] if identity_restricted else list(session.history),
            vision_frames=frames,
            allow_cloud_vision=bool(member_adv["vision_cloud_consent"]) and not identity_restricted,
            member_id=session.member_id,
            member_name=session.member_name,
            member_role=session.member_role,
            avatar_id=session.avatar_id,
            avatar_name=active_av.name if active_av else "小树",
            avatar_persona=active_av.persona_hint if active_av else "",
            memory_snippets=memory_snippets,
            allow_external_lookup=bool(member_adv["cloud_lookup_enabled"]),
            max_lookup_steps=SETTINGS.cloud_max_lookup_steps,
            onkyo_l1_enabled=RUNTIME.controls.onkyo_l1_enabled,
            onkyo_volume_cap_enabled=SETTINGS.onkyo_volume_cap_enabled,
            game_context=session.game_context,
            reasoning_depth=str(override_depth or active_ai_prefs.get("reasoning_depth") or "balanced"),
            output_length_mode=str(override_output_length or active_ai_prefs.get("output_length_mode") or "auto"),
            tone_style=str(active_ai_prefs.get("tone_style") or ""),
            custom_tone_note=str(active_ai_prefs.get("custom_tone_note") or ""),
            web_search_enabled=bool(active_ai_prefs.get("web_search_enabled")),
            recommend_links_enabled=bool(active_ai_prefs.get("recommend_links_enabled")),
            cn_resources_enabled=bool(active_ai_prefs.get("cn_resources_enabled", True)),
            overseas_resources_enabled=bool(active_ai_prefs.get("overseas_resources_enabled", False)),
            child_safe_filter_enabled=bool(active_ai_prefs.get("child_safe_filter_enabled", session.member_role == "child")),
            resource_sites=list(active_ai_prefs.get("resource_sites") or active_ai_prefs.get("cn_video_sites") or []),
            cn_video_sites=list(active_ai_prefs.get("cn_video_sites") or []),
            vision_lens_stats=RUNTIME.store.list_vision_lens_stats() if frames else [],
        )
        intent = classify_tool_intent(child_text)
        if identity_restricted:
            turn_in.allow_external_lookup = False
            turn_in.web_search_enabled = False
            turn_in.recommend_links_enabled = False
            turn_in.custom_tone_note = ""
            turn_in.game_context = None
        turn_in.workflow_prompt = role_workflows.workflow_prompt(role_workflow)
        effective_turn_tools = role_tools
        if identity_restricted:
            effective_turn_tools = role_tools & role_workflows.SHARED_READ_TOOLS
        turn_in.workflow_tools = tuple(sorted(effective_turn_tools))
        if not direct and not frames and session.member_role == "child":
            topic_key = (
                session.last_public_topic
                or (session.game_context.scene if session.game_context else "")
                or "general_study"
            )
            ped = evaluate_child_turn(
                child_text,
                role=session.member_role,
                session_id=session.session_id,
                member_id=session.member_id,
                topic_key=topic_key,
                state=RUNTIME.pedagogy_state,
            )
            try:
                if not identity_restricted:
                    RUNTIME.store.record_pedagogy_signal(
                        audience="child",
                        direct_answer_request="direct_answer_request" in ped.signals,
                        autonomous_attempt=ped.attempt_recorded,
                        hint_given=ped.action == "scaffold" and ped.hint_level > 0,
                        budget_exhausted=ped.hint_budget_exhausted,
                        affective_input_flag=any(s.startswith("affective_input:") for s in ped.signals),
                    )
            except Exception:
                pass
            if ped.action in ("require_attempt", "budget_exhausted") and ped.reply:
                direct = Answer(ped.reply, f"pedagogy:{ped.action}")
            elif ped.prompt_injection:
                turn_in.pedagogy_prompt_injection = ped.prompt_injection
        if intent == INTENT_MEMORY and not direct and not frames:
            direct = Answer("没有找到能确认的记录。可以说“我喜欢什么”或“我在学什么”。",
                            "memory_clarify")
        if direct:
            fast_decision = RouteDecision("local", "happy", direct.text, None, "", 0, direct.source)
        elif status_query and status_query in effective_turn_tools and not frames:
            fast_decision = RouteDecision(
                route="cloud",
                emotion="thinking",
                reply="",
                card=None,
                cloud_reason=f"tool_intent:{status_query}",
                elapsed_ms=0,
                source="intent_rule",
                target_tier="local_qwen4",
            )
        elif intent is not None and not frames:
            # Tool-needing turns skip the 2B fast model: it cannot know which tools exist.
            if not turn_in.allow_external_lookup or RUNTIME.controls.cloud_mode == "offline":
                fast_decision = RouteDecision(
                    route="local",
                    emotion="gentle",
                    reply="现在没法帮你查这个哦，要请爸爸妈妈打开云端查询或切换到本地+云端模式才行。",
                    card=None,
                    cloud_reason="",
                    elapsed_ms=0,
                    source="intent_rule",
                )
            else:
                fast_decision = RouteDecision(
                    route="cloud",
                    emotion="thinking",
                    reply=intent_bridge_reply(intent),
                    card=None,
                    cloud_reason=f"tool_intent:{intent}",
                    elapsed_ms=0,
                    source="intent_rule",
                )
        else:
            if SETTINGS.fast_2b_enabled:
                fast_decision: RouteDecision = await RUNTIME.router.fast_decide(turn_in)
            else:
                # Direct Qwen4-35B mode (2B retired): 0ms local route directly to Qwen4 or desktop CLI
                fast_decision = RouteDecision(
                    route="cloud",
                    emotion="thinking",
                    reply="",
                    card=None,
                    cloud_reason="direct_qwen4",
                    elapsed_ms=0,
                    source="direct_qwen4",
                    target_tier="local_qwen4",
                    handoff_brief="",
                )
        if not checks:
            RUNTIME.meter.fast_llm_samples_ms.append(fast_decision.elapsed_ms)
        if not session.owns(turn):
            return

        # Respect per-member deep reasoning / explicit force_deep / storytelling, video search & desktop escalation
        _story_or_knowledge_cue = any(
            kw in child_text
            for kw in (
                "讲个故事", "讲故事", "讲一个", "睡前故事", "睡前小故事",
                "冷笑话", "笑话", "成语", "为什么", "原理", "怎么回事",
                "区别", "解释一下", "科普", "十万个为什么", "百科", "数到",
            )
        )
        _explicit_video_or_search_cue = (
            (turn_in.recommend_links_enabled or turn_in.web_search_enabled)
            and any(
                kw in child_text
                for kw in (
                    "找视频", "搜视频", "看视频", "推荐视频", "视频", "B站", "b站",
                    "搜索", "搜一下", "查一下", "查资料", "找资料", "找链接", "推荐网站",
                )
            )
        )
        _admin_desktop_cli_cue = bool(member_adv.get("desktop_agent_enabled")) and any(
            kw in child_text.lower()
            for kw in (
                "目录", "文件夹", "路径", "电脑", "节点", "任务", "开发",
                "代码", "脚本", "命令", "终端", "仓库", "git", "cli", "mcp",
                "服务", "日志", "进程", "端口", "权限", "ls ", "pwd",
            )
        )
        if (
            not direct and (
                force_deep
                or bool(override_backend)
                or turn_in.reasoning_depth == "deep"
                or turn_in.output_length_mode == "400"
                or _story_or_knowledge_cue
                or _explicit_video_or_search_cue
                or _admin_desktop_cli_cue
            )
            and (fast_decision.route == "local" or fast_decision.source == "direct_qwen4")
            and (
                force_deep
                or bool(override_backend)
                or _admin_desktop_cli_cue
                or _explicit_video_or_search_cue
                or (_story_or_knowledge_cue and len(child_text) >= 4)
                or len(child_text) >= 10
            )
            and not frames
        ):
            _need_bridge_text = (
                fast_decision.route == "local"
                or _admin_desktop_cli_cue
                or _explicit_video_or_search_cue
                or force_deep
                or bool(override_backend)
            )
            fast_decision = RouteDecision(
                route="cloud",
                emotion="thinking",
                reply=(
                    (
                        "好的，我来帮你检查电脑端工作目录和权限，稍等一下！"
                        if _admin_desktop_cli_cue
                        else ("好的，小树帮你搜一下视频资料并认真整理，马上告诉你哦！" if _explicit_video_or_search_cue else "好的，小树认真整理一下，马上详细告诉你哦！")
                    )
                    if _need_bridge_text
                    else ""
                ),
                card=None,
                cloud_reason=(
                    "admin_desktop_cli_escalate"
                    if _admin_desktop_cli_cue
                    else (
                        "video_search_escalate"
                        if _explicit_video_or_search_cue
                        else ("force_deep" if force_deep else ("story_knowledge_escalate" if _story_or_knowledge_cue else "member_deep_reasoning"))
                    )
                ),
                elapsed_ms=fast_decision.elapsed_ms,
                source=fast_decision.source,
                # Admin desktop/CLI/directory/MCP queries route straight to flagship CLI agent (Codex/Cursor).
                target_tier="cloud_flagship" if (force_deep or _admin_desktop_cli_cue) else "local_qwen4",
                handoff_brief=fast_decision.handoff_brief or child_text[:120],
            )

        member_budget = int(member_adv.get("cloud_turn_budget", RUNTIME.controls.cloud_turn_budget))
        cloud_budget_exhausted = RUNTIME.meter.cloud_calls_used >= min(member_budget, RUNTIME.controls.cloud_turn_budget)
        effective_backend = (
            normalize_cloud_backend(override_backend)
            if override_backend
            else str(member_adv["resolved_cloud_backend"])
        )
        # A turn with personal evidence must stay local, even with a manual cloud override.
        if not direct and (memory_snippets or needs_context(child_text)):
            effective_backend = "local_qwen4"
            turn_in.allow_external_lookup = False
        if not direct and (
            identity_restricted
            or identity_locked
            or status_query
            or role_workflow["workflow"] in {"local_readonly", "conversation", "guest_public"}
        ):
            effective_backend = "local_qwen4"
            turn_in.allow_external_lookup = False
        # Wire overrides cannot grant desktop access or silently turn a local lock into a cloud call.
        if (not member_adv["desktop_agent_enabled"] or session.member_role == "guest" or
                (override_backend and member_adv["resolved_cloud_backend"] == "local_qwen4")):
            if effective_backend in ("auto", *DESKTOP_CLI_BACKENDS) or override_backend:
                effective_backend = "local_qwen4"
        plan = resolve_dispatch_target(
            fast_decision,
            configured_backend=effective_backend,
            flagship_codex_model=RUNTIME.controls.codex_model,
            fast_codex_model=SETTINGS.codex_fast_model,
            cloud_mode=RUNTIME.controls.cloud_mode,
            cloud_budget_exhausted=cloud_budget_exhausted,
        )
        if (not direct and RUNTIME.controls.cloud_mode == "offline"
                and status_query and status_query in effective_turn_tools):
            plan = DispatchPlan(
                backend="local_qwen4",
                policy_mode="intent_rule",
                proposed_tier="local_qwen4",
                guardrail_reason="offline_local_readonly",
                allow_cloud_fallback=False,
                counts_against_cloud_budget=False,
            )
        # Snapshot before charging this turn. This observer cannot return a DispatchPlan,
        # reserve budget, access credentials, launch tools or write independently of XSK.
        shadow: xacr.ShadowDecision | None = None
        candidate_model = ""
        if SETTINGS.xacr_shadow_enabled and not direct and (
            plan.backend != "fast_2b" or (fast_decision.source == "mi50_fast" and not plan.guardrail_reason)
        ):
            try:
                shadow = xacr.recommend(
                    turn_in.text,
                    xacr.Policy(
                        backend=effective_backend,
                        hybrid=RUNTIME.controls.cloud_mode == "hybrid",
                        budget_available=not cloud_budget_exhausted,
                        desktop_allowed=bool(member_adv["desktop_agent_enabled"]),
                        guest=session.member_role not in ("parent", "child"),
                        private=bool(memory_snippets or needs_context(child_text) or private_cue(child_text)),
                        vision_consent=turn_in.allow_cloud_vision,
                        lookup_allowed=turn_in.allow_external_lookup,
                        fast_enabled=SETTINGS.fast_2b_enabled,
                    ),
                    depth=turn_in.reasoning_depth, vision=bool(frames), intent=intent, force_deep=force_deep,
                )
                # Only host-configured Auto slots; never accept a model name from the prompt.
                candidate_model = {
                    "fast_2b": SETTINGS.fast_llm_model,
                    "local_qwen4": SETTINGS.local_qwen4_model,
                    "cloud_fast": SETTINGS.codex_fast_model,
                    "cloud_flagship": RUNTIME.controls.codex_model,
                }.get(shadow.tier, "")
            except Exception:
                shadow = None
                logger.warning("XACR recommendation unavailable; continuing with host plan")

        def shadow_result(outcome: RouteDecision) -> dict[str, Any] | None:
            if shadow is None or not session.owns(turn):
                return None
            try:
                tier = "manual" if effective_backend != "auto" else (
                    plan.proposed_tier if plan.backend == "codex_exec" else plan.backend
                )
                effort = "off" if outcome.source == "mi50_fast" else outcome.requested_effort
                comparison = shadow.compare(plan.backend, tier, effort, fallback=outcome.source == "fallback")
                if re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}", candidate_model):
                    comparison["model"] = candidate_model
                return comparison
            except Exception:
                logger.warning("XACR comparison unavailable; retaining host log")
                return None

        if plan.backend == "fast_2b":
            RUNTIME.stats["local_routes"] += 1
            # Host read time belongs to the reply and agent_ops, not LLM samples.
            local_tier = "status_snapshot" if checks else plan.proposed_tier
            if fast_decision.route == "cloud" and plan.guardrail_reason:
                reason_hint = (
                    "当前是纯本地离线模式"
                    if plan.guardrail_reason == "offline_mode"
                    else "今天的云端深度问答次数已用完"
                )
                reply_text = f"{reason_hint}，小树先用本地大脑简单回答你：你可以把问题拆短一点再问我哦！"
                phase = "offline_cap"
                route_tag = "local:offline_cap"
            else:
                reply_text = fast_decision.reply
                phase = "direct"
                route_tag = f"local:{direct.source}" if direct else "local"

            if session.member_role == "child":
                pf = filter_child_reply(reply_text, role=session.member_role)
                if pf.filtered:
                    reply_text = pf.text
                    try:
                        RUNTIME.store.record_pedagogy_signal(
                            audience="child",
                            affective_output_flag=True,
                            turn_increment=0,
                        )
                    except Exception:
                        pass

            session.last_reply = "" if identity_restricted else reply_text
            session.last_emotion = fast_decision.emotion
            await send(
                {
                    "type": "assistant_text",
                    "text": reply_text,
                    "route": "local",
                    "phase": phase,
                    "decision": direct.source if direct else fast_decision.source,
                    "target_tier": local_tier,
                    "emotion": fast_decision.emotion,
                    "card": _card_to_dict(
                        fast_decision.card,
                        allow_cn=turn_in.cn_resources_enabled,
                        allow_overseas=turn_in.overseas_resources_enabled,
                        child_safe_only=turn_in.child_safe_filter_enabled,
                        allowed_sites=turn_in.resource_sites or None,
                    ) if phase == "direct" else None,
                    "elapsed_ms": snapshot_ms if checks else fast_decision.elapsed_ms,
                    "turn_id": turn_id,
                },
            )
            if checks and not identity_restricted and set(checks) <= current:
                await _speak_status(ws, session, turn, reply_text, fast_decision.emotion,
                                    admin_token or session.admin_header, set(checks))
            else:
                await _stream_tts_reply(ws, session, turn_id, reply_text, fast_decision.emotion)
            if not session.owns(turn):
                return
            if resource and resource.kind != "guide" and direct and direct.source != "resource_unavailable":
                session.last_public_topic = resource.topic
            if not identity_restricted:
                _append_history(session, child_text, reply_text)
            db_turn_id = 0 if identity_restricted else _record_turn_summary(
                session, child_text, reply_text, route_tag, asr_ms, fast_decision.elapsed_ms, t_turn_start)
            try:
                log_id = RUNTIME.store.record_routing_log(
                    session_id=session.session_id,
                    member_id=session.member_id,
                    member_role=session.member_role,
                    user_text="",
                    policy_mode="intent_rule" if checks else plan.policy_mode,
                    proposed_tier=local_tier,
                    resolved_backend=direct.source if direct else plan.backend,
                    resolved_model=(SETTINGS.fast_llm_model if fast_decision.source == "mi50_fast"
                                    and not plan.guardrail_reason else ""),
                    guardrail_reason=plan.guardrail_reason,
                    handoff_brief="",
                    fast_elapsed_ms=fast_decision.elapsed_ms,
                    deep_elapsed_ms=0,
                    final_source=fast_decision.source,
                    shadow=shadow_result(fast_decision),
                )
                session.last_routing_log_id = log_id
            except Exception as exc:
                logger.warning("Failed to record fast routing log: %s", exc)
            await send(
                {"type": "meter", "meter": RUNTIME.meter.snapshot(RUNTIME.controls.cloud_turn_budget, len(session.history) // 2)},
            )
            session.state = "idle"
            await send(
                {"type": "turn_done", "turn_id": turn_id, "routing_log_id": session.last_routing_log_id, "db_turn_id": db_turn_id},
            )
            return

        # 3. Deep path (L1 local_qwen4 / L2 cloud_fast / L3 cloud_flagship):
        # speak bridge phrase immediately while deep brain runs in parallel.
        RUNTIME.stats["cloud_routes"] += 1
        if plan.counts_against_cloud_budget:
            RUNTIME.meter.cloud_calls_used += 1
        if fast_decision.handoff_brief:
            turn_in.handoff_brief = fast_decision.handoff_brief
        # Skip scraping web/video sites on pure bedtime-story / joke / counting turns OR
        # desktop/CLI/code/file-system tasks unless the user explicitly asked for videos/web links.
        _explicit_search_cue = any(
            kw in child_text for kw in ("搜索", "搜一下", "网上", "视频", "B站", "b站", "链接", "推荐视频", "推荐网站", "推荐链接", "百科", "资料")
        )
        _pure_creative_cue = any(
            kw in child_text for kw in ("睡前故事", "睡前小故事", "讲个故事", "讲故事", "冷笑话", "笑话", "数数", "数到", "数水珠")
        ) and not _explicit_search_cue
        _code_or_desktop_op_cue = (
            _admin_desktop_cli_cue
            or any(
                kw in child_text.lower()
                for kw in (
                    "目录", "文件夹", "路径", "代码", "脚本", "报错", "debug", "bug",
                    "函数", "终端", "命令", "仓库", "git", "服务状态", "日志", "端口",
                    "配置文件", "python", "rust", "javascript", "typescript", "sql",
                    "docker", "systemd", "mcp", "cli", "codex", "cursor",
                )
            )
        ) and not _explicit_search_cue
        if _code_or_desktop_op_cue:
            turn_in.recommend_links_enabled = False
            turn_in.web_search_enabled = False
        if status_query or identity_restricted or not turn_in.allow_external_lookup:
            turn_in.recommend_links_enabled = False
            turn_in.web_search_enabled = False
        if "cn_web_video_search" not in effective_turn_tools:
            turn_in.recommend_links_enabled = False
            turn_in.web_search_enabled = False
        should_prefetch_links = (
            plan.backend != "freehand_cli"
            and not memory_snippets
            and not needs_context(child_text)
            and (turn_in.web_search_enabled or turn_in.recommend_links_enabled)
            and (turn_in.cn_resources_enabled or turn_in.overseas_resources_enabled)
            and RUNTIME.controls.cloud_mode != "offline"
            and len(child_text) >= 6
            and not _pure_creative_cue
            and not _code_or_desktop_op_cue
        )

        local_readonly = bool(
            plan.backend == "local_qwen4"
            and not turn_in.allow_external_lookup
            and session.member_role in {"parent", "child"}
            and not session.satellite_public_only
            and session.daily_access(family_daily_mode=RUNTIME.controls.family_daily_mode)
        )
        turn_in.allow_local_readonly = local_readonly
        executor_tools = effective_turn_tools
        if local_readonly:
            executor_tools = executor_tools & role_workflows.LOCAL_READ_TOOLS
        elif not turn_in.allow_external_lookup:
            executor_tools = frozenset()
        turn_in.workflow_tools = tuple(sorted(executor_tools))

        tool_executor = make_tool_executor(
            executor_tools, local_readonly or role_workflow["workflow"] == "local_readonly",
        )
        if status_query and status_query in executor_tools and plan.backend == "local_qwen4":
            status_result = await read_status(tool_executor, status_query, "local_qwen4")
            turn_in.local_status_evidence = json.dumps(status_result, ensure_ascii=False, default=str)[:12000]
        elif status_query and status_query not in executor_tools:
            turn_in.local_status_evidence = json.dumps(
                {"ok": False, "error": "当前角色工作流未开放此状态查询。"}, ensure_ascii=False)

        cli_workflow = current_workflow_policy()
        cli_tools = role_tools & role_workflows.effective_tools(cli_workflow)
        cli_owner = RUNTIME.verify_advanced_token(admin_token or session.admin_header)
        effective_cli_params, exec_audit_badge = _effective_cli_params_for_member(
            session.member_id,
            session.member_name,
            session.member_role,
            elevated=bool(
                not identity_restricted and not identity_locked
                and cli_owner == session.member_id
                and "parent_fs_read" in cli_tools
                and cli_workflow["workflow"] not in {"local_readonly", "conversation", "guest_public"}
            ),
        )
        if "parent_fs_write" not in cli_tools:
            effective_cli_params = dict(effective_cli_params)
            effective_cli_params["codex_sandbox_mode"] = "read-only"
            effective_cli_params["codex_trust_mcp"] = False
            effective_cli_params["cursor_exec_mode"] = (
                "plan" if effective_cli_params.get("cursor_cli_mode") == "plan" else "ask")
            effective_cli_params["cursor_approve_mcps"] = False
            if exec_audit_badge:
                exec_audit_badge = "🛡️ 电脑端执行权限：当前角色工作流仅允许读取"

        if plan.backend == "freehand_cli":
            exec_audit_badge = "Freehand · 仅文本，无桌面工具"

        stream_tts: _StreamingTtsPipeline | None = (
            _StreamingTtsPipeline(ws, session, turn_id) if plan.backend == "local_qwen4" else None
        )

        def _spawn_slow_task() -> asyncio.Task[RouteDecision]:
            return asyncio.create_task(
                RUNTIME.router.slow_reason(
                    session.session_id,
                    turn_in,
                    reason=fast_decision.cloud_reason,
                    backend=plan.backend,
                    codex_model=plan.codex_model or RUNTIME.controls.codex_model,
                    allow_cloud_fallback=False,
                    tool_executor=tool_executor,
                    cli_params=effective_cli_params,
                    on_reply_sentence=stream_tts.enqueue_sentence if stream_tts is not None else None,
                )
            )

        prefetched_cn_links: list[dict[str, str]] = []
        prefetch_task: asyncio.Task[dict[str, Any]] | None = None
        slow_task: asyncio.Task[RouteDecision] | None = None

        if should_prefetch_links:
            # Run web/video prefetch CONCURRENTLY while speaking the bridge phrase so the user hears
            # immediate audio feedback instead of 4-7 seconds of dead silence.
            prefetch_task = asyncio.create_task(
                asyncio.wait_for(
                    search_cn_knowledge_and_videos(
                        child_text,
                        include_web=turn_in.web_search_enabled,
                        include_videos=turn_in.recommend_links_enabled,
                        resource_sites=turn_in.resource_sites or None,
                        allow_cn=turn_in.cn_resources_enabled,
                        allow_overseas=turn_in.overseas_resources_enabled,
                        child_safe_only=turn_in.child_safe_filter_enabled,
                        max_videos=2,
                        max_articles=2,
                    ),
                    timeout=4.0,
                )
            )
        else:
            slow_task = _spawn_slow_task()

        try:
            bridge_text = (fast_decision.reply or "").strip()
            if plan.backend == "freehand_cli" and (not bridge_text or _admin_desktop_cli_cue):
                bridge_text = "好的，小树认真想一想，马上告诉你。"
            if not bridge_text and (should_prefetch_links or plan.backend in DESKTOP_CLI_BACKENDS):
                bridge_text = (
                    "好的，我来帮你检查电脑端工作目录和权限，稍等一下！"
                    if plan.backend in DESKTOP_CLI_BACKENDS
                    else "好的，小树帮你搜一下资料并认真整理，马上告诉你哦！"
                )
            if bridge_text:
                await send(
                    {
                        "type": "assistant_text",
                        "text": bridge_text,
                        "route": "cloud",
                        "phase": "bridge",
                        "emotion": "thinking",
                        "card": None,
                        "elapsed_ms": fast_decision.elapsed_ms,
                        "turn_id": turn_id,
                    },
                )
                await _stream_tts_reply(ws, session, turn_id, bridge_text, "thinking")
            if stream_tts is not None:
                stream_tts.ready_to_send.set()
            if not session.owns(turn):
                if prefetch_task is not None and not prefetch_task.done():
                    prefetch_task.cancel()
                if slow_task is not None and not slow_task.done():
                    slow_task.cancel()
                return

            session.state = "thinking"
            deep_stage_label = ""
            if frames and plan.backend == "local_qwen4":
                _sc = classify_vision_scene(child_text, frames)
                _combo, _ = choose_lenses_with_rsi(_sc, turn_in.vision_lens_stats)
                deep_stage_label = f"🔍 佩戴「{format_lens_badge(_combo)}」解析画面…"
            if prefetch_task is not None:
                if not prefetch_task.done():
                    await send(
                        _build_thinking_state_payload(
                            turn_id,
                            stage="searching",
                            emotion="curious",
                            backend=plan.backend,
                        ),
                    )
                try:
                    cn_res = await prefetch_task
                    prefetched_cn_links = list(cn_res.get("links") or [])
                    turn_in.prefetched_cn_links = prefetched_cn_links
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.debug("Resource web/video prefetch skipped: %s", exc)
                if not session.owns(turn):
                    return
                await send(
                    _build_thinking_state_payload(
                        turn_id,
                        stage="deep_thinking",
                        emotion="thinking",
                        backend=plan.backend,
                        stage_label=deep_stage_label,
                    ),
                )
                slow_task = _spawn_slow_task()
            else:
                await send(
                    _build_thinking_state_payload(
                        turn_id,
                        stage="deep_thinking",
                        emotion="thinking",
                        backend=plan.backend,
                        stage_label=deep_stage_label,
                    ),
                )

            assert slow_task is not None
            deep_decision = await slow_task
            RUNTIME.meter.cloud_llm_samples_ms.append(deep_decision.elapsed_ms)
            if not session.owns(turn):
                return

            if stream_tts is None or stream_tts.enqueued_count == 0:
                await send(
                    _build_thinking_state_payload(
                        turn_id,
                        stage="organizing",
                        emotion=deep_decision.emotion or "happy",
                        backend=deep_decision.source,
                    ),
                )

            deep_card = (
                _merge_card_with_cn_links(
                    deep_decision.card,
                    prefetched_cn_links,
                    allow_cn=turn_in.cn_resources_enabled,
                    allow_overseas=turn_in.overseas_resources_enabled,
                    child_safe_only=turn_in.child_safe_filter_enabled,
                    allowed_sites=turn_in.resource_sites or None,
                )
                if turn_in.recommend_links_enabled and prefetched_cn_links
                else deep_decision.card
            )
            if _code_or_desktop_op_cue and deep_card is not None:
                deep_card = CardPayload(
                    title=deep_card.title,
                    points=deep_card.points,
                    kind=deep_card.kind,
                    links=[],
                )
            final_deep_reply = deep_decision.reply
            if session.member_role == "child":
                pf = filter_child_reply(final_deep_reply, role=session.member_role)
                if pf.filtered:
                    final_deep_reply = pf.text
                    try:
                        RUNTIME.store.record_pedagogy_signal(
                            audience="child",
                            affective_output_flag=True,
                            turn_increment=0,
                        )
                    except Exception:
                        pass
            session.last_reply = "" if identity_restricted else final_deep_reply
            session.last_emotion = deep_decision.emotion
            await send(
                {
                    "type": "assistant_text",
                    "text": final_deep_reply,
                    "route": "cloud",
                    "phase": "deep",
                    "cloud_backend": deep_decision.source,
                    "reported_model": deep_decision.reported_model,
                    "vision_lens_badge": deep_decision.vision_lens_badge,
                    "agent_tool_steps": len(deep_decision.op_steps),
                    "exec_audit": exec_audit_badge if deep_decision.source in DESKTOP_CLI_BACKENDS else "",
                    "emotion": deep_decision.emotion,
                    "card": _card_to_dict(
                        deep_card,
                        allow_cn=turn_in.cn_resources_enabled,
                        allow_overseas=turn_in.overseas_resources_enabled,
                        child_safe_only=turn_in.child_safe_filter_enabled,
                        allowed_sites=turn_in.resource_sites or None,
                    ),
                    "elapsed_ms": deep_decision.elapsed_ms,
                    "turn_id": turn_id,
                },
            )
            if stream_tts is not None and stream_tts.enqueued_count > 0:
                await stream_tts.finish()
            else:
                await _stream_tts_reply(ws, session, turn_id, final_deep_reply, deep_decision.emotion)
            if not session.owns(turn):
                return
            if not identity_restricted:
                _append_history(session, child_text, final_deep_reply)
            db_turn_id = 0 if identity_restricted else _record_turn_summary(
                session,
                child_text,
                final_deep_reply,
                f"cloud:{deep_decision.source}",
                asr_ms,
                deep_decision.elapsed_ms,
                t_turn_start,
            )
            if deep_decision.vision_scene and deep_decision.vision_lens_combo:
                _remember_turn_vision_lens(
                    db_turn_id,
                    deep_decision.vision_scene,
                    deep_decision.vision_lens_combo,
                    deep_decision.elapsed_ms,
                )
            try:
                log_id = RUNTIME.store.record_routing_log(
                    session_id=session.session_id,
                    member_id=session.member_id,
                    member_role=session.member_role,
                    user_text="",
                    policy_mode=plan.policy_mode,
                    proposed_tier=plan.proposed_tier,
                    resolved_backend=plan.backend,
                    resolved_model=deep_decision.reported_model or (plan.codex_model if plan.backend == "codex_exec" else ""),
                    guardrail_reason=plan.guardrail_reason,
                    handoff_brief="",
                    fast_elapsed_ms=fast_decision.elapsed_ms,
                    deep_elapsed_ms=deep_decision.elapsed_ms,
                    final_source=deep_decision.source,
                    shadow=shadow_result(deep_decision),
                )
                session.last_routing_log_id = log_id
            except Exception as exc:
                logger.warning("Failed to record deep routing log: %s", exc)
            # Record every cloud-agent tool step + turn summary locally and sync back to AB (`companion_op_log`)
            try:
                await record_and_sync_op_logs(
                    store=RUNTIME.store,
                    ab=RUNTIME.ab,
                    member_id=session.member_id,
                    member_role=session.member_role,
                    session_id=session.session_id,
                    backend=deep_decision.source,
                    model=deep_decision.reported_model,
                    steps=list(deep_decision.op_steps),
                    turn_summary="turn",
                    turn_elapsed_ms=deep_decision.elapsed_ms,
                    turn_status="fallback" if deep_decision.source == "fallback" else "ok",
                )
            except Exception as exc:
                logger.warning("Failed to record/sync agent op logs: %s", exc)
            if not session.owns(turn):
                return
            # Queue cloud proposal for parent confirmation (cloud never executes directly)
            if (deep_decision.proposal and not identity_restricted and not identity_locked
                    and "propose_action" in role_tools
                    and "propose_action" in role_workflows.effective_tools(current_workflow_policy())
                    and not turn_in.allow_local_readonly):
                try:
                    prop = RUNTIME.store.create_proposal(
                        member_id=session.member_id,
                        kind=str(deep_decision.proposal.get("kind") or "family_memory"),
                        title=str(deep_decision.proposal.get("title") or ""),
                        payload=deep_decision.proposal.get("payload") or {},
                        reason=str(deep_decision.proposal.get("reason") or ""),
                    )
                    await send({"type": "proposal_created", "proposal": prop.to_dict()})
                except Exception as exc:
                    logger.warning("Failed to queue cloud proposal: %s", exc)
            await send(
                {"type": "meter", "meter": RUNTIME.meter.snapshot(RUNTIME.controls.cloud_turn_budget, len(session.history) // 2)},
            )
            session.state = "idle"
            await send(
                {"type": "turn_done", "turn_id": turn_id, "routing_log_id": session.last_routing_log_id, "db_turn_id": db_turn_id},
            )
        finally:
            if stream_tts is not None:
                stream_tts.cancel()
            if prefetch_task is not None and not prefetch_task.done():
                prefetch_task.cancel()
            if slow_task is not None and not slow_task.done():
                slow_task.cancel()

    except asyncio.CancelledError:
        diag["outcome"] = "cancelled"
        if session.owns(turn):
            await RUNTIME.router.cancel_session_slow_path(session.session_id)
        raise
    except Exception as exc:
        diag["outcome"] = "error"
        logger.exception("Turn %d failed: %s", turn_id, exc)
        _abort_turn_playback(session, turn)
        if session.owns(turn):
            session.state = "idle"
            await send({"type": "error", "message": "小树刚才走神了一下，我们再试一次吧！"})
            await send({"type": "turn_done", "turn_id": turn_id})
    finally:
        if 'focus_result' in diag:
            # Same bounded store for text and voice. Never persist the session,
            # source, transcripts, voiceprint or reply, even during text capture.
            try:
                turn_diagnostics.record(RUNTIME.store, {
                    'member_id': turn.member_id, 'input': diag['input'], 'intent': 'freehand_sessions',
                    'focus_result': diag['focus_result'], 'outcome': diag['outcome'],
                })
            except Exception as exc:
                logger.warning("Failed to record focus category (%s)", type(exc).__name__)
        elif audio_bytes is not None or identity_restricted:
            try:
                diag.update(
                    member_id=turn.member_id,
                    restricted=bool(identity_restricted),
                    identity_locked=bool(identity_locked),
                    retained_unlock=bool(retained_unlock),
                    total_ms=int((time.perf_counter() - t_turn_start) * 1000),
                )
                if identity_restricted:
                    vp_reason = str((diag.get("voiceprint") or {}).get("reason") or "")
                    identity = str(diag.get("identity_decision") or "")
                    diag["restriction_reason"] = (
                        f"voiceprint:{vp_reason}" if identity == "uncertain" and vp_reason
                        else f"identity:{identity or 'unknown'}")
                if diag["intent"] == "conversation" and child_text:
                    diag["intent"] = local_status_query(child_text) or classify_tool_intent(child_text) or "conversation"
                if session.privacy_locked or diag["intent"] in ("freehand_sessions", "compute_center"):
                    turn_diagnostics.record(RUNTIME.store, diag)
                else:
                    turn_diagnostics.record(RUNTIME.store, diag, child_text, diag_reply)
            except Exception as exc:
                logger.warning("Failed to record turn diagnostics (%s)", type(exc).__name__)
        try:
            await _finish_turn_scope(ws, session, turn, done_sent=done_sent)
        finally:
            if ducked:
                await RUNTIME.onkyo.restore_living_room(l1_enabled=RUNTIME.controls.onkyo_l1_enabled)


# Virtual embodied avatar presets selectable per household member:
# 4 classic presets + all 9 Xidengpu (《汐灯》) Lotus Friends characters with authentic art & color palettes.
AVATAR_PRESETS: tuple[dict[str, str], ...] = (
    {"id": "xiaoshu", "label": "经典小树苗", "emoji": "🌱", "group": "classic"},
    {"id": "sunflower", "label": "暖阳向日葵", "emoji": "🌻", "group": "classic"},
    {"id": "starcat", "label": "星云小猫", "emoji": "🐱", "group": "classic"},
    {"id": "owl", "label": "书卷猫头鹰", "emoji": "🦉", "group": "classic"},
    *(
        {
            "id": spec.avatar_id,
            "label": f"汐灯·{spec.name}",
            "emoji": "🪷",
            "group": "xidengpu",
            "image_url": spec.image_url,
            "tint": spec.tint,
            "bg_top": spec.bg_top,
            "bg_bottom": spec.bg_bottom,
            "halo_rgb": spec.halo_rgb,
            "tagline": spec.tagline,
            "expressions": dict(spec.expressions),
        }
        for spec in AVATAR_CATALOG
    ),
)
AVATAR_IDS = frozenset(p["id"] for p in AVATAR_PRESETS)
DEFAULT_AVATAR_ID = "xiaoshu"


def _member_tts_voice(member: MemberProfile) -> str:
    """Return the member's saved Kokoro voice, falling back to the configured default."""
    for candidate in (member.tts_voice, member.voice_pref):
        if candidate and candidate in AVAILABLE_VOICES:
            return candidate
    return SETTINGS.tts_voice if SETTINGS.tts_voice in AVAILABLE_VOICES else "zf_xiaoxiao"


def _member_avatar_id(member: MemberProfile) -> str:
    return member.avatar_id if member.avatar_id in AVATAR_IDS else DEFAULT_AVATAR_ID


def _member_payload(member: MemberProfile) -> dict[str, Any]:
    data = member.to_dict()
    # The picker needs display metadata, never access paths or private agent policy.
    data.pop("agent_policy", None)
    data.pop("memory_scope", None)
    data["tts_voice"] = _member_tts_voice(member)
    data["avatar_id"] = _member_avatar_id(member)
    return data


def _members_payload() -> list[dict[str, Any]]:
    return [_member_payload(m) for m in RUNTIME.store.list_members()]


def _privacy_locked(member_id: str) -> bool:
    return RUNTIME.store.get_setting(f"privacy_lock:{member_id}", "0") != "0"


async def _set_privacy_lock(source: SessionRecord, locked: bool) -> None:
    """Revoke all live bindings for this member before yielding to any other turn."""
    mid = source.member_id
    RUNTIME.store.set_setting(f"privacy_lock:{mid}", "1" if locked else "0")
    revocations = []
    if locked:
        RUNTIME.freehand_sessions.focus.clear(mid)
        for grant, (owner, _) in list(RUNTIME.advanced_tokens.items()):
            if owner == mid:
                pending = RUNTIME.revoke_advanced_token(grant)
                if pending is not None:
                    revocations.append(pending)
    peers = []
    for peer in list(RUNTIME.sessions.values()):
        if peer.member_id != mid:
            continue
        peer.privacy_locked = locked
        if peer is source:
            continue
        if locked:
            peer.advance_turn()
            if peer.active_task and not peer.active_task.done():
                peer.active_task.cancel()
            _clear_personal(peer, "manual_lock")
        if peer.socket:
            peers.append(peer)
    if revocations and not all(await asyncio.gather(*revocations)):
        logger.warning('Task broker revocation not acknowledged; local grants removed')
    for peer in peers:
        if peer.member_id != mid or peer.privacy_locked != locked:
            continue
        try:
            await asyncio.wait_for(_send_json(peer.socket, {
                "type": "personal_access" if locked else "privacy_changed",
                "enabled": False, "member_id": mid, "privacy_locked": locked,
            }), timeout=1.0)
        except (RuntimeError, OSError, asyncio.TimeoutError, WebSocketDisconnect):
            logger.info("Privacy notification unavailable; policy applied server-side")


def _bind_session_member(session: SessionRecord, member: MemberProfile) -> None:
    """Switch a live WS session to a household member, hydrate history, and sync their voice + avatar."""
    if session.member_id != member.member_id:
        session.last_focus_answer = None
        session.abort_playback()
        session.turn.close()
        _clear_personal(session, "member_switch" if (session.private_member or session.admin_header) else "")
        session.member_id = member.member_id
        session.turn = TurnScope(session.session_id, session.member_id, session.turn_seq)
        if session.satellite is not None and session.body_id:
            rec = RUNTIME.speech().connect(
                body_id=session.body_id,
                kind=session.satellite_kind,
                room=session.satellite_room,
                member=None if session.satellite_public_only else session.member_id,
                dnd=session.satellite_dnd,
                idle_screensaver=session.satellite_idle_screensaver,
            )
            session.satellite = rec
    session.privacy_locked = _privacy_locked(member.member_id)
    session.member_name = member.display_name
    session.member_role = member.role
    session.history = (RUNTIME.store.get_recent_history_messages(member.member_id, limit_turns=6)
                       if session.authorized() else [])
    session.last_reply = ""
    # Always apply this member's saved voice (or the default) so a previous member's voice never leaks.
    session.voice = _member_tts_voice(member)
    session.avatar_id = _member_avatar_id(member)


def _session_member_sync(session: SessionRecord) -> dict[str, Any]:
    member = RUNTIME.store.resolve_member(session.member_id)
    return {
        "active_member": _member_payload(member),
        "personal_access": session.authorized(),
        "privacy_locked": session.privacy_locked,
        "public_only": session.satellite_public_only,
        "members": _members_payload(),
        "tts_voice": session.voice,
        "avatar_id": session.avatar_id,
        "ui_profile": member.effective_ui_profile(),
        "ai_prefs": member.effective_ai_prefs(),
    }


def _append_history(session: SessionRecord, user_text: str, assistant_text: str) -> None:
    session.history.append({"role": "user", "content": user_text})
    session.history.append({"role": "assistant", "content": assistant_text})
    if len(session.history) > 12:
        session.history = session.history[-12:]


def _record_turn_summary(
    session: SessionRecord,
    user_text: str,
    reply_text: str,
    route: str,
    asr_ms: int,
    llm_ms: int,
    t_start: float,
) -> int:
    total_ms = int((time.perf_counter() - t_start) * 1000)
    db_turn_id = 0
    try:
        db_turn_id = RUNTIME.store.record_turn(
            member_id=session.member_id,
            session_id=session.session_id,
            device_name=session.device_name,
            user_text=user_text,
            assistant_text=reply_text,
            route=route,
            asr_ms=asr_ms,
            llm_ms=llm_ms,
            total_ms=total_ms,
        )
    except Exception as exc:
        logger.warning("Failed to persist turn to household SQLite: %s", exc)
    RUNTIME.recent_turns.append(
        {
            "ts": int(time.time()),
            "session_id": session.session_id,
            "member_id": session.member_id,
            "member_name": session.member_name,
            "device": session.device_name,
            "game_id": session.game_context.game_id if session.game_context else "",
            "game_scene": session.game_context.scene if session.game_context else "",
            "route": route,
            "asr_ms": asr_ms,
            "llm_ms": llm_ms,
            "total_ms": total_ms,
            "child_preview": user_text[:60],
            "reply_preview": reply_text[:80],
        }
    )
    return db_turn_id


async def _cancel_active_turn(session: SessionRecord) -> None:
    was_active = session.active_task is not None and not session.active_task.done()
    if (was_active or session.state in ("speaking", "thinking")) and session.last_routing_log_id:
        try:
            RUNTIME.store.mark_routing_interrupted(session.last_routing_log_id)
        except Exception:
            pass
    previous = session.active_task
    session.advance_turn()
    next_seq = session.turn_seq
    if previous is not None and not previous.done():
        previous.cancel()
        try:
            await previous
        except asyncio.CancelledError:
            pass
        except Exception:
            pass
    if session.turn_seq == next_seq and session.active_task is previous:
        session.active_task = None
        await RUNTIME.router.cancel_session_slow_path(session.session_id)


def _register_ws_satellite(
    ws: WebSocket,
    session: SessionRecord,
    *,
    body_id: str | None = None,
    kind: str | None = None,
    room: str | None = None,
    trust_tier: str | None = None,
    idle_screensaver: bool = False,
    dnd: bool = False,
) -> dict[str, Any]:
    """Register or update a WebSocket client inside SpeechHandoff/SatelliteHub with ESP32/public-domain isolation."""
    prev_sat = session.satellite
    prev_body_id = session.body_id
    bid = str(body_id or prev_body_id or f"ws-{session.session_id}").strip()[:64] or f"ws-{session.session_id}"
    raw_kind = str(kind or session.satellite_kind or "pad").strip().lower()
    safe_kind = raw_kind if raw_kind in VALID_SATELLITE_KINDS else "pad"
    safe_room = str(room or session.satellite_room or f"session-{session.session_id}").strip()[:40] or f"session-{session.session_id}"
    raw_tier = str(trust_tier or "").strip().lower()
    if raw_tier in VALID_TRUST_TIERS:
        safe_tier = raw_tier
    elif safe_kind == "esp32_box":
        safe_tier = "public_living_room"
    else:
        safe_tier = "member_terminal"

    session.abort_playback()
    if prev_sat is not None and prev_sat.body_id != bid:
        RUNTIME.speech().disconnect(prev_sat)
        if RUNTIME.satellite_sockets.get(prev_sat.body_id) is ws:
            RUNTIME.satellite_sockets.pop(prev_sat.body_id, None)

    rec = RUNTIME.speech().connect(
        body_id=bid,
        kind=safe_kind,
        room=safe_room,
        member=None if safe_tier == "public_living_room" else session.member_id,
        dnd=dnd,
        idle_screensaver=idle_screensaver,
    )
    session.satellite = rec
    session.body_id = rec.body_id
    session.satellite_kind = rec.kind
    session.satellite_room = rec.room
    session.satellite_dnd = rec.dnd
    session.satellite_idle_screensaver = rec.idle_screensaver
    session.satellite_public_only = (rec.trust_tier == "public_living_room" or rec.kind == "esp32_box")
    if session.satellite_public_only:
        _clear_personal(session, "public_terminal" if (session.private_member or session.admin_header) else "")
        session.admin_header = ""
    old_socket = RUNTIME.satellite_sockets.get(rec.body_id)
    if old_socket is not None and old_socket is not ws:
        RUNTIME.broadcast_receipts.disconnect(old_socket.state.broadcast_key)
    RUNTIME.satellite_sockets[rec.body_id] = ws
    return rec.to_dict()


@app.websocket("/ws/companion")
async def companion_ws(ws: WebSocket):
    await ws.accept()
    session_id = uuid.uuid4().hex[:10]
    active_member = RUNTIME.store.resolve_member(SETTINGS.default_member_id)
    session = SessionRecord(session_id=session_id, member_id=active_member.member_id,
                            admin_header=ws.headers.get("X-Advanced-Token", ""))
    _bind_session_member(session, active_member)
    session.socket = ws
    session.terminal_browser_key = _terminal_browser_key(ws.cookies.get(_TERMINAL_COOKIE))
    RUNTIME.sessions[session_id] = session
    ws.state.broadcast_key = object()
    ws.state.broadcast_muted = True  # Wait for hello before delivering ordinary notices.
    _register_ws_satellite(ws, session)

    ab = await RUNTIME.ab.get_status()
    fast_ok = await RUNTIME.router.check_fast_llm_health()
    await _send_json(
        ws,
        {
            "type": "ready",
            "personal_access": session.authorized(),
            "privacy_locked": session.privacy_locked,
            "public_only": session.satellite_public_only,
            "session_id": session_id,
            "resident_name": ab.resident_name,
            "ab_connected": ab.reachable,
            "fast_llm_ok": fast_ok,
            "cloud_backend": RUNTIME.controls.cloud_backend,
            "cloud_backends": describe_cloud_backends(RUNTIME.controls.codex_model, RUNTIME.controls.freehand, public=True),
            "controls": RUNTIME.controls.to_dict(),
            "meter": RUNTIME.meter.snapshot(RUNTIME.controls.cloud_turn_budget, len(session.history) // 2),
            "active_member": _member_payload(active_member),
            "members": _members_payload(),
            "voice": session.voice,
            "tts_voice": session.voice,
            "avatar_id": session.avatar_id,
            "avatars": [dict(p) for p in AVATAR_PRESETS],
            "tts_speed": round(session.tts_speed, 2),
            "voices": list(AVAILABLE_VOICES),
        },
    )

    try:
        while True:
            msg = await ws.receive_json()
            session.last_active_at = time.time()
            mtype = str(msg.get("type") or "")

            if session.private_grant_expired():
                await _cancel_active_turn(session)
                _clear_personal(session, "grant_expired")
                await _send_json(ws, {"type": "personal_access", "enabled": False})
            if mtype in {"stop", "set_member", "hello", "portrait", "identity", "text_turn", "audio_turn", "interrupt"}:
                session.clear_draft()
            if mtype in {"stop", "set_member", "hello", "portrait", "identity"}:
                session.public_lesson = ""
            if mtype in {"stop", "set_member", "text_turn", "hello", "portrait"}:
                session.set_observation(None)
            if mtype == "status_relay":
                if msg.get("action") == "receive" and (not _is_personal_terminal(session)
                                                       or ws.state.broadcast_muted):
                    await _send_json(ws, {"type": "status_relay", "status": "unavailable"})
                    continue
                response = status_relay.configure(RUNTIME.sessions.values(), session, msg, _relay_eligible)
                await _send_json(ws, response)
                continue
            if session.relay and (mtype in {"hello", "set_member", "stop", "replay_tts", "identity"}
                                  or (mtype in {"text_turn", "audio_turn", "interrupt"} and session.relay.receiver is session)):
                session.relay.cancel()
            if mtype == "identity":
                await _handle_identity(ws, session, msg)
                continue
            if mtype == "portrait":
                # Dedicated lane. No general chat, history, cloud vision, token minting or selection.
                action = msg.get("action")
                bound = session.member_id
                result = "请先解锁当前成员，并由本人同意单次拍摄。"
                if action == "clear":
                    session.portrait.clear()
                    result = "已清除本次登记。"
                elif (action in ("enroll", "check") and msg.get("consent") is True
                      and msg.get("member_id") == bound == session.private_member
                      and session.member_role in {"parent", "child"} and session.authorized()
                      and not (session.active_task and not session.active_task.done())):
                    frames = parse_ws_images([msg.get("frame")])
                    result = "没有收到清晰的单张照片。"
                    if frames:
                        result = await session.portrait.check(frames[0], action == "enroll",
                                                              session.private_until - time.monotonic())
                    frames.clear()
                    if not session.authorized() or session.member_id != bound:
                        session.portrait.clear()
                        result = "已锁定。"
                msg.clear()
                await _send_json(ws, {"type": "portrait_result", "text": result, "member_id": bound})
                continue
            if mtype == "confirm_memory_draft":
                await _confirm_draft(ws, session, msg)
                msg.clear()
                continue
            if mtype in {"unlock_member", "lock_member"}:
                await _cancel_active_turn(session)
                if msg.get("member_id", session.member_id) != session.member_id:
                    await _send_json(ws, {"type": "error", "message": "目标成员与当前会话不一致。"})
                    continue
                pending = session.draft if mtype == "unlock_member" and not session.authorized() else None
                offer = {}
                _clear_personal(session, "manual_lock" if mtype == "lock_member" else ("reauthenticate" if (session.private_member or session.admin_header) else ""))
                session.admin_header = ""
                if (mtype == "lock_member" and not session.satellite_public_only
                        and session.member_role in {"parent", "child"} and msg.get("end_only") is not True):
                    await _set_privacy_lock(session, True)
                if mtype == "unlock_member" and not session.satellite_public_only:
                    member = RUNTIME.store.get_member(session.member_id)
                    if (member and member.role in {"child", "parent"} and msg.get("member_id") == session.member_id
                            and _approve_member(msg)):
                        if session.privacy_locked and msg.get("resume_daily") is True:
                            await _set_privacy_lock(session, False)
                        session.private_member = session.member_id
                        session.private_until = time.monotonic() + 7200
                        session.history_token = secrets.token_urlsafe(32)
                        _bind_session_member(session, member)
                        if (pending and time.monotonic() < pending.deadline
                                and _draft_allowed(session, pending.observation, pending.fact)):
                            # Show only behind the PIN. This is not a write or a queued replay.
                            session.keep_draft(pending)
                            offer = {"memory_draft": pending.fact,
                                     "draft_ms": max(0, int((pending.deadline - time.monotonic()) * 1000))}
                pending = None
                msg.clear()
                await _send_json(ws, {"type": "personal_access", "enabled": session.authorized(),
                                      "privacy_locked": session.privacy_locked,
                                      "history_token": session.history_token, **offer,
                                      "member_id": session.member_id, "expires_in_s": 7200})
                offer.clear()
                continue
            if mtype == "set_ai_prefs" and (
                not session.daily_access(family_daily_mode=RUNTIME.controls.family_daily_mode)
                or (msg.get("member_id") and msg["member_id"] != session.member_id and not session.authorized())
            ):
                await _send_json(ws, {"type": "error", "message": "请先解锁对应成员的个人设置。"})
                continue
            if mtype in {"set_voice", "set_avatar", "set_ui_profile"} and (
                msg.get("member_id") and msg["member_id"] != session.member_id
            ):
                await _send_json(ws, {"type": "error", "message": "目标成员与当前会话不一致。"})
                continue
            if mtype == "broadcast_preferences":
                if type(msg.get("muted")) is bool:
                    ws.state.broadcast_muted = msg["muted"]
                    if msg["muted"] and session.relay and session.relay.receiver is session:
                        session.relay.cancel()
                continue
            if mtype == "broadcast_receipt":
                if RUNTIME.satellite_sockets.get(session.body_id) is ws:
                    RUNTIME.broadcast_receipts.finish(str(msg.get("broadcast_id")), session.body_id,
                                                      ws.state.broadcast_key, msg.get("status"))
                continue
            if mtype == "hello":
                if not session.terminal_registered or "broadcast_muted" in msg:
                    ws.state.broadcast_muted = msg.get("broadcast_muted") is True
                if "playback_receipts" in msg:
                    raw_pr = msg.get("playback_receipts")
                    session.playback_receipts = (type(raw_pr) is int and raw_pr == 1)
                name = str(msg.get("device_name") or "").strip()[:40]
                if name:
                    session.device_name = name
                if any(k in msg for k in ("body_id", "satellite_kind", "kind", "room", "trust_tier", "idle_screensaver", "dnd")):
                    sat_info = _register_ws_satellite(
                        ws,
                        session,
                        body_id=str(msg.get("body_id") or "").strip() or None,
                        kind=str(msg.get("satellite_kind") or msg.get("kind") or "").strip() or None,
                        room=str(msg.get("room") or "").strip() or None,
                        trust_tier=str(msg.get("trust_tier") or "").strip() or None,
                        idle_screensaver=bool(msg.get("idle_screensaver", False)),
                        dnd=bool(msg.get("dnd", False)),
                    )
                    if msg.get("satellite_kind") or msg.get("kind"):
                        session.terminal_registered = True
                    if session.terminal_registered:
                        _remember_shared_terminal(session)
                    await _send_json(ws, {"type": "satellite_registered", "satellite": sat_info})
                if "game_context" in msg:
                    session.game_context = normalize_game_context(msg.get("game_context"))
                    await _send_json(
                        ws,
                        {
                            "type": "game_context_updated",
                            "game_context": session.game_context.to_dict() if session.game_context else None,
                        },
                    )
                req_member_id = str(msg.get("member_id") or "").strip()
                if req_member_id and req_member_id != session.member_id:
                    found = RUNTIME.store.get_member(req_member_id)
                    if found is not None:
                        await _cancel_active_turn(session)
                        _bind_session_member(session, found)
                        await _send_json(
                            ws,
                            {
                                "type": "member_updated",
                                **_session_member_sync(session),
                                "context_turns": len(session.history) // 2,
                                "via": "hello",
                            },
                        )
                else:
                    # Same member as the default binding: still confirm its saved voice + avatar to the Pad.
                    await _send_json(
                        ws,
                        {
                            "type": "member_prefs",
                            **_session_member_sync(session),
                        },
                    )

            elif mtype == "set_member":
                req_member_id = str(msg.get("member_id") or "").strip()
                found = RUNTIME.store.get_member(req_member_id)
                if found is not None:
                    await _cancel_active_turn(session)
                    _bind_session_member(session, found)
                    await _send_json(
                        ws,
                        {
                            "type": "member_updated",
                            **_session_member_sync(session),
                            "context_turns": len(session.history) // 2,
                            "via": "manual",
                        },
                    )
                else:
                    await _send_json(ws, {"type": "error", "message": "未找到对应的家庭成员。"})

            elif mtype == "set_game_context":
                session.game_context = normalize_game_context(msg.get("game_context"))
                await _send_json(
                    ws,
                    {
                        "type": "game_context_updated",
                        "game_context": session.game_context.to_dict() if session.game_context else None,
                    },
                )

            elif mtype == "set_voice":
                voice = str(msg.get("voice") or "")
                if voice in AVAILABLE_VOICES:
                    session.voice = voice
                    try:
                        RUNTIME.store.set_member_preferences(session.member_id, tts_voice=voice)
                    except Exception as exc:
                        logger.warning("Failed to persist voice for member %s: %s", session.member_id, exc)
                    await _send_json(
                        ws,
                        {
                            "type": "voice_updated",
                            "voice": voice,
                            "tts_voice": voice,
                            "member_id": session.member_id,
                            "members": _members_payload(),
                        },
                    )

            elif mtype == "set_avatar":
                avatar_id = str(msg.get("avatar_id") or "")
                if avatar_id in AVATAR_IDS:
                    session.avatar_id = avatar_id
                    try:
                        RUNTIME.store.set_member_preferences(session.member_id, avatar_id=avatar_id)
                    except Exception as exc:
                        logger.warning("Failed to persist avatar for member %s: %s", session.member_id, exc)
                    await _send_json(
                        ws,
                        {
                            "type": "avatar_updated",
                            "avatar_id": avatar_id,
                            "member_id": session.member_id,
                            "members": _members_payload(),
                        },
                    )

            elif mtype == "set_ui_profile":
                ui_profile = str(msg.get("ui_profile") or "").strip().lower()
                if ui_profile in VALID_UI_PROFILES:
                    try:
                        RUNTIME.store.set_member_preferences(session.member_id, ui_profile=ui_profile)
                    except Exception as exc:
                        logger.warning("Failed to persist ui_profile for %s: %s", session.member_id, exc)
                    await _send_json(
                        ws,
                        {
                            "type": "ui_profile_updated",
                            "ui_profile": ui_profile,
                            "member_id": session.member_id,
                            "members": _members_payload(),
                        },
                    )

            elif mtype == "set_ai_prefs":
                patch = msg.get("ai_prefs") if isinstance(msg.get("ai_prefs"), dict) else msg
                target_mid = str(msg.get("member_id") or session.member_id).strip() or session.member_id
                updated = RUNTIME.store.set_member_ai_prefs(target_mid, patch)
                if updated is not None:
                    await _send_json(
                        ws,
                        {
                            "type": "ai_prefs_updated",
                            "member_id": target_mid,
                            "ai_prefs": updated.effective_ai_prefs(),
                            "members": _members_payload(),
                        },
                    )

            elif mtype in {"playback_ended", "playback_aborted"}:
                if session.playback is not None:
                    session.playback.receive(msg)

            elif mtype == "replay_tts":
                replay_text = str(msg.get("text") or "").strip()[:1200]
                replay_emotion = str(msg.get("emotion") or "happy").strip().lower()
                if replay_text:
                    await _cancel_active_turn(session)
                    tid = session.turn_seq

                    async def _do_replay(t_id: int, txt: str, emo: str) -> None:
                        turn = session.turn
                        if turn.turn_id != t_id:
                            return
                        idle_sent = False
                        try:
                            await _stream_tts_reply(ws, session, t_id, txt, emo, force=True)
                            if session.owns(turn):
                                _seal_turn_playback(session, turn)
                                session.state = "idle"
                                await _send_json(ws, {"type": "state", "state": "idle", "emotion": emo, "turn_id": t_id})
                                idle_sent = True
                        except asyncio.CancelledError:
                            _abort_turn_playback(session, turn)
                        finally:
                            await _finish_turn_scope(ws, session, turn, done_sent=idle_sent, replay=True)

                    session.active_task = asyncio.create_task(_do_replay(tid, replay_text, replay_emotion))

            elif mtype == "set_controls":
                updated, err = _apply_parent_controls(msg, advanced_token=msg.get("advanced_token") or session.admin_header)
                if err:
                    await _send_json(
                        ws,
                        {
                            "type": "advanced_lock_required",
                            "error": err,
                            "message": "请先输入 6 位高级密码解锁高级配置",
                            "controls": updated,
                        },
                    )
                else:
                    await _send_json(ws, {"type": "controls_updated", "controls": updated})

            elif mtype == "interrupt":
                await _cancel_active_turn(session)
                session.state = "listening"
                await _send_json(
                    ws,
                    {"type": "state", "state": "listening", "emotion": "curious", "turn_id": session.turn_seq},
                )

            elif mtype == "stop":
                session.last_focus_answer = None
                await _cancel_active_turn(session)
                session.state = "stopped"
                await _send_json(ws, {"type": "stopped", "reason": "user_button", "turn_id": session.turn_seq})

            elif mtype == "text_turn":
                text = str(msg.get("text") or "").strip()
                frames = parse_ws_images(msg.get("images"))
                if not text and not frames:
                    continue
                if "game_context" in msg:
                    session.game_context = normalize_game_context(msg.get("game_context"))
                override_backend = str(msg.get("override_backend") or "").strip()
                override_depth = str(msg.get("override_depth") or "").strip()
                override_output_length = str(msg.get("override_output_length") or "").strip()
                force_deep = bool(msg.get("force_deep", False))
                await _cancel_active_turn(session)
                tid = session.turn_seq
                session.active_task = asyncio.create_task(
                    _handle_turn(
                        ws,
                        session,
                        tid,
                        raw_text=text,
                        vision_frames=frames,
                        override_backend=override_backend,
                        override_depth=override_depth,
                        override_output_length=override_output_length,
                        force_deep=force_deep,
                        admin_token=str(msg.get("advanced_token") or ""),
                    )
                )

            elif mtype == "audio_partial":
                # Freefall-inspired partial ASR preview while the child is still speaking (no LLM/TTS triggered).
                b64 = str(msg.get("audio_b64") or "")
                mime = str(msg.get("mime_type") or "audio/wav")
                if not b64 or len(b64) > 2_000_000:
                    continue
                try:
                    partial_bytes = base64.b64decode(b64)
                    tr = await RUNTIME.asr.transcribe_preview(partial_bytes, mime_type=mime)
                    if tr.text.strip():
                        await _send_json(
                            ws,
                            {
                                "type": "partial_transcript",
                                "text": tr.text.strip(),
                                "elapsed_ms": tr.elapsed_ms,
                            },
                        )
                except Exception:
                    pass

            elif mtype == "audio_turn":
                b64 = str(msg.get("audio_b64") or "")
                mime = str(msg.get("mime_type") or "audio/wav")
                if not b64:
                    continue
                if "game_context" in msg:
                    session.game_context = normalize_game_context(msg.get("game_context"))
                try:
                    audio_bytes = base64.b64decode(b64)
                except Exception:
                    await _send_json(ws, {"type": "error", "message": "音频格式有误，请再说一次。"})
                    continue
                frames = parse_ws_images(msg.get("images"))
                await _cancel_active_turn(session)
                tid = session.turn_seq
                session.active_task = asyncio.create_task(
                    _handle_turn(ws, session, tid, audio_bytes=audio_bytes, mime_type=mime, vision_frames=frames,
                                 admin_token=str(msg.get("advanced_token") or ""))
                )

            elif mtype == "ping":
                await _send_json(ws, {"type": "pong", "ts": time.time()})

    except WebSocketDisconnect:
        logger.info("Session %s (%s) disconnected", session_id, session.device_name)
    finally:
        RUNTIME.broadcast_receipts.disconnect(ws.state.broadcast_key)
        await _cancel_active_turn(session)
        _clear_personal(session, "websocket_disconnected" if (session.private_member or session.admin_header) else "")
        if session.satellite is not None:
            RUNTIME.speech().disconnect(session.satellite)
            if RUNTIME.satellite_sockets.get(session.satellite.body_id) is ws:
                RUNTIME.satellite_sockets.pop(session.satellite.body_id, None)
            session.satellite = None
        elif session.body_id:
            RUNTIME.satellite_hub.release_speech_lease(body_id=session.body_id)
            RUNTIME.satellite_hub.unregister_satellite(session.body_id)
            if RUNTIME.satellite_sockets.get(session.body_id) is ws:
                RUNTIME.satellite_sockets.pop(session.body_id, None)
        RUNTIME.sessions.pop(session_id, None)
