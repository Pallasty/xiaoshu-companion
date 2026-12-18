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

    # Local fast LLM (MI50 Vulkan llama-server)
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

    # Cloud deep reasoning (codex exec by default; optional OpenAI-compatible/Grok HTTP fallback)
    cloud_backend: str = os.environ.get("XIAOSHU_CLOUD_BACKEND", "codex_exec")
    codex_bin: str = os.environ.get("XIAOSHU_CODEX_BIN", "/home/pallasting/.npm-global/bin/codex")
    codex_model: str = os.environ.get("XIAOSHU_CODEX_MODEL", "")
    codex_timeout_s: float = float(os.environ.get("XIAOSHU_CODEX_TIMEOUT", "60.0"))
    cloud_http_url: str = os.environ.get("XIAOSHU_CLOUD_HTTP_URL", "")
    cloud_http_model: str = os.environ.get("XIAOSHU_CLOUD_HTTP_MODEL", "")
    cloud_http_api_key_env: str = os.environ.get("XIAOSHU_CLOUD_API_KEY_ENV", "OPENAI_API_KEY")
    cloud_turn_budget: int = int(os.environ.get("XIAOSHU_CLOUD_TURN_BUDGET", "50"))
    cloud_allow_external_lookup: bool = os.environ.get("XIAOSHU_CLOUD_ALLOW_LOOKUP", "1") == "1"
    cloud_max_lookup_steps: int = int(os.environ.get("XIAOSHU_CLOUD_MAX_LOOKUP_STEPS", "3"))

    # Local ASR (SenseVoiceSmall ONNX int8 by default for Mandarin accuracy; faster-whisper fallback)
    asr_backend: str = os.environ.get("XIAOSHU_ASR_BACKEND", "sensevoice")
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
    speaker_threshold: float = float(os.environ.get("XIAOSHU_SPEAKER_THRESHOLD", "0.62"))
    speaker_margin: float = float(os.environ.get("XIAOSHU_SPEAKER_MARGIN", "0.06"))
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
    ab_db_path: str = os.environ.get("XIAOSHU_AB_DB", "")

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
