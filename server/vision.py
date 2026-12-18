"""Stage 2 on-demand vision helpers: frame validation, multimodal message formatting, and ephemeral cleanup.

Privacy invariants:
- Frames are strictly on-demand (max 2 per turn, max 1.5 MiB decoded each).
- Frames stay local on MI50 by default; cloud forwarding requires explicit parent `vision_cloud_consent`.
- Temporary files for `codex exec -i` live in an ephemeral scratch folder and are deleted immediately
  after the turn completes or is cancelled.
"""

from __future__ import annotations

import base64
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_FRAMES_PER_TURN = 2
MAX_FRAME_BYTES = 1_500_000
ALLOWED_IMAGE_MIMES = ("image/jpeg", "image/png", "image/webp")


@dataclass(frozen=True)
class VisionFrame:
    b64: str
    mime_type: str = "image/jpeg"
    ts_ms: int = 0
    tag: str = "snap"  # "snap" | "speech_start" | "speech_end"


def parse_ws_images(raw_images: Any) -> list[VisionFrame]:
    """Validate and normalize up to MAX_FRAMES_PER_TURN images from a WS payload."""
    if not isinstance(raw_images, list):
        return []
    frames: list[VisionFrame] = []
    for item in raw_images[:MAX_FRAMES_PER_TURN]:
        if not isinstance(item, dict):
            continue
        raw_b64 = str(item.get("b64") or "").strip()
        if not raw_b64:
            continue
        # Strip optional data URL prefix if client included one
        mime = str(item.get("mime_type") or "image/jpeg").strip().lower()
        if raw_b64.startswith("data:") and "," in raw_b64:
            header, raw_b64 = raw_b64.split(",", 1)
            if ";" in header:
                mime = header[5:].split(";", 1)[0].strip().lower()
        if mime not in ALLOWED_IMAGE_MIMES:
            mime = "image/jpeg"
        try:
            decoded = base64.b64decode(raw_b64, validate=True)
        except Exception:
            continue
        if not decoded or len(decoded) > MAX_FRAME_BYTES:
            continue
        tag = str(item.get("tag") or "snap").strip()[:20] or "snap"
        try:
            ts_ms = int(item.get("ts_ms") or 0)
        except (TypeError, ValueError):
            ts_ms = 0
        frames.append(VisionFrame(b64=raw_b64, mime_type=mime, ts_ms=ts_ms, tag=tag))
    return frames


def build_openai_multimodal_content(text: str, frames: list[VisionFrame]) -> str | list[dict[str, Any]]:
    """Build OpenAI-compatible multimodal content array for llama-server (mmproj) or HTTP VLM."""
    if not frames:
        return text
    parts: list[dict[str, Any]] = []
    for f in frames[:MAX_FRAMES_PER_TURN]:
        parts.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{f.mime_type};base64,{f.b64}"},
            }
        )
    frame_note = f"（附带 {len(frames[:MAX_FRAMES_PER_TURN])} 张现场画面）"
    parts.append({"type": "text", "text": f"{frame_note}\n{text}"})
    return parts


def materialize_ephemeral_frames(frames: list[VisionFrame], scratch_dir: Path) -> list[Path]:
    """Write frames to ephemeral scratch files for `codex exec -i`. Caller MUST clean up via cleanup_paths."""
    if not frames:
        return []
    scratch_dir.mkdir(parents=True, exist_ok=True)
    ext_map = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}
    paths: list[Path] = []
    for idx, frame in enumerate(frames[:MAX_FRAMES_PER_TURN]):
        ext = ext_map.get(frame.mime_type, ".jpg")
        try:
            raw = base64.b64decode(frame.b64)
        except Exception:
            continue
        with tempfile.NamedTemporaryFile(
            mode="wb",
            suffix=ext,
            prefix=f"xiaoshu_frame_{idx}_",
            dir=scratch_dir,
            delete=False,
        ) as tf:
            tf.write(raw)
            paths.append(Path(tf.name))
    return paths


def cleanup_paths(paths: list[Path]) -> None:
    """Best-effort immediate deletion of ephemeral frame files."""
    for p in paths:
        try:
            p.unlink(missing_ok=True)
        except Exception:
            pass
