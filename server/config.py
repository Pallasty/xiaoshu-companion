"""Runtime configuration for Xiaoshu Companion (Stage 1)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    # Network & TLS
    host: str = os.environ.get("XIAOSHU_HOST", "0.0.0.0")
    port: int = int(os.environ.get("XIAOSHU_PORT", "8443"))
    ssl_certfile: Path = Path(
        os.environ.get(
            "XIAOSHU_SSL_CERT",
            "/4TNVMe3/xiaoshu-companion-runtime/certs/lan.crt",
        )
    )
    ssl_keyfile: Path = Path(
        os.environ.get(
            "XIAOSHU_SSL_KEY",
            "/4TNVMe3/xiaoshu-companion-runtime/certs/lan.key",
        )
    )

    # Local fast LLM (MI50 Vulkan llama-server); disabled by default so Qwen4-35B gets full MI50 VRAM
    fast_2b_enabled: bool = (
        os.environ.get("XIAOSHU_FAST_2B_ENABLED", "0").strip().lower() in ("1", "true", "yes")
    )
    fast_llm_url: str = os.environ.get(
        "XIAOSHU_FAST_LLM_URL",
        "http://127.0.0.1:18081/v1/chat/completions",
    )
    fast_llm_health_url: str = os.environ.get(
        "XIAOSHU_FAST_LLM_HEALTH_URL",
        "http://127.0.0.1:18081/health",
    )
    fast_llm_model: str = os.environ.get("XIAOSHU_FAST_LLM_MODEL", "edgeinstant")
    fast_llm_timeout_s: float = float(os.environ.get("XIAOSHU_FAST_LLM_TIMEOUT", "15.0"))

    # Advisory only. Opt in to storing categorical shadow comparisons with routing logs.
    xacr_shadow_enabled: bool = os.environ.get("XIAOSHU_XACR_SHADOW", "0").strip().lower() in ("1", "true", "yes")

    # Selectable deep reasoning backends
    # Tiered default: L0 EdgeIn-2B (policy router + fast) -> L1 local_qwen4 -> L2 gpt-6.2-sol -> L3 gpt-6.3-astra
    cloud_backend: str = os.environ.get("XIAOSHU_CLOUD_BACKEND", "auto")
    codex_bin: str = os.environ.get("XIAOSHU_CODEX_BIN", "/home/pallasting/.npm-global/bin/codex")
    codex_model: str = os.environ.get("XIAOSHU_CODEX_MODEL", "gpt-6.3-astra")
    codex_fast_model: str = os.environ.get("XIAOSHU_CODEX_FAST_MODEL", "gpt-6.2-sol")
    codex_reasoning_effort: str = os.environ.get("XIAOSHU_CODEX_REASONING_EFFORT", "low")
    codex_timeout_s: float = float(os.environ.get("XIAOSHU_CODEX_TIMEOUT", "60.0"))
    codex_isolated_home: Path = Path(
        os.environ.get(
            "XIAOSHU_CODEX_HOME",
            str(
                Path(os.environ.get("XIAOSHU_RUNTIME_DIR", "/4TNVMe3/xiaoshu-companion-runtime"))
                / "cache"
                / "codex_home_isolated"
            ),
        )
    )
    # Kilo Gateway AutoFree (anonymous free, zero-cost catalog verified)
    kilo_api_url: str = os.environ.get(
        "XIAOSHU_KILO_URL",
        "https://ai-gateway.kilo.ai/api/v1/chat/completions",
    )
    kilo_models_url: str = os.environ.get(
        "XIAOSHU_KILO_MODELS_URL",
        "https://ai-gateway.kilo.ai/api/v1/models",
    )
    kilo_model: str = os.environ.get("XIAOSHU_KILO_MODEL", "kilo-auto/free")
    kilo_api_key_env: str = os.environ.get("XIAOSHU_KILO_API_KEY_ENV", "KILO_API_KEY")
    kilo_timeout_s: float = float(os.environ.get("XIAOSHU_KILO_TIMEOUT", "60.0"))
    # xAI Grok HTTP (standby OpenAI-compatible agent backend; key from env / machine.env)
    grok_api_url: str = os.environ.get(
        "XIAOSHU_GROK_URL",
        os.environ.get("XIAOSHU_CLOUD_HTTP_URL", "https://api.x.ai/v1/chat/completions"),
    )
    grok_model: str = os.environ.get(
        "XIAOSHU_GROK_MODEL",
        os.environ.get("XIAOSHU_CLOUD_HTTP_MODEL", "grok-3-mini"),
    )
    grok_api_key_env: str = os.environ.get("XIAOSHU_GROK_API_KEY_ENV", "XAI_API_KEY")
    # Freehand headless text backend (OpenAI Responses, no desktop tool access)
    freehand_bin: str = os.environ.get("XIAOSHU_FREEHAND_BIN", str(Path.home() / ".local/bin/freehand"))
    freehand_model: str = os.environ.get("XIAOSHU_FREEHAND_MODEL", "auto")
    freehand_effort: str = os.environ.get("XIAOSHU_FREEHAND_EFFORT", "low")
    freehand_timeout_s: int = int(os.environ.get("XIAOSHU_FREEHAND_TIMEOUT", "60"))
    # Cursor CLI headless read-only backend (`cursor-agent -p --mode ask`)
    cursor_cli_bin: str = os.environ.get(
        "XIAOSHU_CURSOR_CLI_BIN", "/home/pallasting/.local/bin/cursor-agent"
    )
    cursor_cli_model: str = os.environ.get("XIAOSHU_CURSOR_CLI_MODEL", "auto")
    cursor_cli_api_key_env: str = os.environ.get("XIAOSHU_CURSOR_CLI_API_KEY_ENV", "CURSOR_API_KEY")
    cursor_cli_timeout_s: float = float(os.environ.get("XIAOSHU_CURSOR_CLI_TIMEOUT", "60.0"))
    # Local Qwen4-35B-A3B "deep brain" (llama-server on MI50, no key, loopback only)
    local_qwen4_api_url: str = os.environ.get(
        "XIAOSHU_LOCAL_QWEN4_URL", "http://127.0.0.1:18082/v1/chat/completions"
    )
    local_qwen4_model: str = os.environ.get("XIAOSHU_LOCAL_QWEN4_MODEL", "qwen4")
    machine_env_path: Path = Path(
        os.environ.get("XIAOSHU_MACHINE_ENV", "/home/pallasting/.agent-bridge-secure/machine.env")
    )
    # Legacy HTTP aliases kept for backwards compatibility
    cloud_http_url: str = os.environ.get("XIAOSHU_CLOUD_HTTP_URL", "")
    cloud_http_model: str = os.environ.get("XIAOSHU_CLOUD_HTTP_MODEL", "")
    cloud_http_api_key_env: str = os.environ.get("XIAOSHU_CLOUD_API_KEY_ENV", "XAI_API_KEY")
    cloud_turn_budget: int = int(os.environ.get("XIAOSHU_CLOUD_TURN_BUDGET", "50"))
    cloud_allow_external_lookup: bool = os.environ.get("XIAOSHU_CLOUD_ALLOW_LOOKUP", "1") == "1"
    cloud_max_lookup_steps: int = int(os.environ.get("XIAOSHU_CLOUD_MAX_LOOKUP_STEPS", "3"))
    github_allowed_repos: str = os.environ.get(
        "XIAOSHU_GITHUB_REPOS",
        "Pallasty/xiaoshu-companion,Pallasty/Agent-Bridge",
    )
    # Home location for read-only weather (host-configured only; never set from child or model output)
    home_lat: float | None = (
        float(os.environ["XIAOSHU_HOME_LAT"]) if os.environ.get("XIAOSHU_HOME_LAT") else None
    )
    home_lon: float | None = (
        float(os.environ["XIAOSHU_HOME_LON"]) if os.environ.get("XIAOSHU_HOME_LON") else None
    )
    home_city_label: str = os.environ.get("XIAOSHU_HOME_CITY", "")
    # Intent-matched tool turns use a tool-capable cloud backend (Codex Exec has no tools)
    tool_intent_backend: str = os.environ.get("XIAOSHU_TOOL_INTENT_BACKEND", "kilo_autofree")

    # Local ASR (Qwen3-ASR-0.6B HTTP on WX3200 Vulkan0 by default; SenseVoiceSmall ONNX int8 CPU instant fallback)
    asr_backend: str = os.environ.get("XIAOSHU_ASR_BACKEND", "qwen3_http")
    qwen3_asr_url: str = os.environ.get(
        "XIAOSHU_QWEN3_ASR_URL",
        "http://127.0.0.1:18084/v1/audio/transcriptions",
    )
    qwen3_asr_health_url: str = os.environ.get(
        "XIAOSHU_QWEN3_ASR_HEALTH_URL",
        "http://127.0.0.1:18084/health",
    )
    qwen3_asr_timeout_s: float = float(os.environ.get("XIAOSHU_QWEN3_ASR_TIMEOUT", "12.0"))
    qwen3_asr_max_duration_s: float = float(os.environ.get("XIAOSHU_QWEN3_ASR_MAX_DURATION", "25.0"))
    sensevoice_model: Path = Path(
        os.environ.get(
            "XIAOSHU_SENSEVOICE_MODEL",
            "/4TNVMe3/xiaoshu-companion-runtime/models/sensevoice/model.int8.onnx",
        )
    )
    sensevoice_tokens: Path = Path(
        os.environ.get(
            "XIAOSHU_SENSEVOICE_TOKENS",
            "/4TNVMe3/xiaoshu-companion-runtime/models/sensevoice/tokens.txt",
        )
    )
    sensevoice_threads: int = int(os.environ.get("XIAOSHU_SENSEVOICE_THREADS", "4"))
    whisper_model: str = os.environ.get("XIAOSHU_WHISPER_MODEL", "small")

    # Local speaker recognition / voiceprint (sherpa-onnx 3D-Speaker, local-only, parent-gated)
    speaker_model: Path = Path(
        os.environ.get(
            "XIAOSHU_SPEAKER_MODEL",
            "/4TNVMe3/xiaoshu-companion-runtime/models/speaker/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx",
        )
    )
    speaker_threads: int = int(os.environ.get("XIAOSHU_SPEAKER_THREADS", "4"))
    speaker_threshold: float = float(os.environ.get("XIAOSHU_SPEAKER_THRESHOLD", "0.52"))
    speaker_margin: float = float(os.environ.get("XIAOSHU_SPEAKER_MARGIN", "0.08"))
    whisper_dir: Path = Path(
        os.environ.get(
            "XIAOSHU_WHISPER_DIR",
            "/4TNVMe3/xiaoshu-companion-runtime/models/whisper",
        )
    )
    whisper_cpu_threads: int = int(os.environ.get("XIAOSHU_WHISPER_THREADS", "16"))

    # Local Mandarin TTS (Kokoro v1.0 ONNX)
    kokoro_model: Path = Path(
        os.environ.get(
            "XIAOSHU_KOKORO_MODEL",
            "/home/pallasting/.local/share/ab-tts/kokoro-v1.0.onnx",
        )
    )
    kokoro_voices: Path = Path(
        os.environ.get(
            "XIAOSHU_KOKORO_VOICES",
            "/home/pallasting/.local/share/ab-tts/voices-v1.0.bin",
        )
    )
    kokoro_vocab_source: Path = Path(
        os.environ.get(
            "XIAOSHU_KOKORO_VOCAB_SRC",
            "/Data/CascadeProjects/agent-bridge/crates/ab-tts/src/kokoro.rs",
        )
    )
    tts_voice: str = os.environ.get("XIAOSHU_TTS_VOICE", "zf_xiaoxiao")
    tts_speed: float = float(os.environ.get("XIAOSHU_TTS_SPEED", "1.02"))
    tts_threads: int = int(os.environ.get("XIAOSHU_TTS_THREADS", "16"))

    # Agent-Bridge integration (HTTP status + scoped family:* long-term memory via agent-cli)
    ab_http_url: str = os.environ.get("XIAOSHU_AB_HTTP_URL", "http://127.0.0.1:7878")
    ab_cli_bin: str = os.environ.get("XIAOSHU_AB_CLI_BIN", "/home/pallasting/.local/bin/agent-cli")
    ab_db_path: str = os.environ.get("XIAOSHU_AB_DB") or str(
        Path.home() / ".agent-bridge-secure/data/agent-bridge/family/state.db"
    )

    # Home Hub adapters: Onkyo PR-RZ5100 (eISCP) + optional local Home Assistant / MQTT
    onkyo_host: str = os.environ.get("XIAOSHU_ONKYO_HOST", "192.168.1.20")
    onkyo_port: int = int(os.environ.get("XIAOSHU_ONKYO_PORT", "60128"))
    onkyo_max_volume: int = int(os.environ.get("XIAOSHU_ONKYO_MAX_VOLUME", "45"))
    # Disabled until real room loudness calibration is completed.
    onkyo_volume_cap_enabled: bool = os.environ.get("XIAOSHU_ONKYO_VOLUME_CAP_ENABLED", "0") == "1"
    home_assistant_url: str = os.environ.get("XIAOSHU_HA_URL", "")
    home_assistant_token_env: str = os.environ.get("XIAOSHU_HA_TOKEN_ENV", "XIAOSHU_HA_TOKEN")
    mqtt_broker: str = os.environ.get("XIAOSHU_MQTT_BROKER", "")

    # Runtime storage & household 30-day raw history SQLite
    runtime_dir: Path = Path(
        os.environ.get("XIAOSHU_RUNTIME_DIR", "/4TNVMe3/xiaoshu-companion-runtime")
    )
    household_db_path: Path = Path(
        os.environ.get(
            "XIAOSHU_HOUSEHOLD_DB",
            str(
                Path(os.environ.get("XIAOSHU_RUNTIME_DIR", "/4TNVMe3/xiaoshu-companion-runtime"))
                / "household.db"
            ),
        )
    )
    raw_history_retention_days: int = int(os.environ.get("XIAOSHU_HISTORY_RETENTION_DAYS", "30"))
    default_member_id: str = os.environ.get("XIAOSHU_DEFAULT_MEMBER_ID", "child")
    web_dir: Path = Path(__file__).resolve().parent.parent / "web"


SETTINGS = Settings()
