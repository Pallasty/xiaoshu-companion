"""Embodied Visual Action Verifier (Before/After Two-Frame Closed Loop).

Provides a zero-VRAM, deterministic CPU verification receipt for desktop, browser, or camera
embodied actions by combining:
1. Two-frame 3x3 pixel-delta radar (`compute_two_frame_diff_stats`)
2. Incremental OCR text diff (`extract_ocr_lines_for_frame`) to detect newly appeared errors,
   disabled states, or confirmation banners
3. Structured verdict + actionable `recovery_hint` that feeds directly into `classify_step_and_recovery`
   (PyRUA / RUA-SFT short-loop verification) and optional RSI objective lens stats.
"""

from __future__ import annotations

import base64
import io
import logging
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .vision import VisionFrame
from .vision_lenses import compute_two_frame_diff_stats, extract_ocr_lines_for_frame

logger = logging.getLogger("xiaoshu.embodied_verify")

_ERROR_CUE_WORDS = (
    "失败",
    "错误",
    "报错",
    "必填",
    "未填写",
    "无效",
    "拒绝",
    "禁用",
    "权限不足",
    "无法",
    "超时",
    "error",
    "failed",
    "invalid",
    "denied",
    "forbidden",
    "timeout",
)


@dataclass(frozen=True)
class EmbodiedVerifyReceipt:
    verdict: str  # "visual_change_confirmed" | "no_visual_change" | "error_detected" | "expectation_missed"
    changed: bool
    diff_pct: float
    diff_regions: tuple[str, ...] = field(default_factory=tuple)
    added_texts: tuple[str, ...] = field(default_factory=tuple)
    removed_texts: tuple[str, ...] = field(default_factory=tuple)
    error_cues: tuple[str, ...] = field(default_factory=tuple)
    matched_expected: tuple[str, ...] = field(default_factory=tuple)
    recovery_hint: str = ""
    elapsed_ms: int = 0

    @property
    def passed(self) -> bool:
        return self.verdict == "visual_change_confirmed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "passed": self.passed,
            "changed": self.changed,
            "diff_pct": round(self.diff_pct, 2),
            "diff_regions": list(self.diff_regions),
            "added_texts": list(self.added_texts),
            "removed_texts": list(self.removed_texts),
            "error_cues": list(self.error_cues),
            "matched_expected": list(self.matched_expected),
            "recovery_hint": self.recovery_hint,
            "elapsed_ms": self.elapsed_ms,
        }


def verify_before_after_frames(
    before_frame: VisionFrame,
    after_frame: VisionFrame,
    *,
    action_desc: str = "",
    expected_keywords: list[str] | tuple[str, ...] = (),
    run_ocr: bool = True,
    min_change_pct: float = 0.35,
) -> EmbodiedVerifyReceipt:
    """Compare before/after visual frames and produce an objective verification receipt."""
    t0 = time.perf_counter()
    diff_pct, diff_regions = compute_two_frame_diff_stats(before_frame, after_frame)
    changed = diff_pct >= min_change_pct

    before_texts: list[str] = []
    after_texts: list[str] = []
    if run_ocr:
        before_texts = [txt for _, txt in extract_ocr_lines_for_frame(before_frame)]
        after_texts = [txt for _, txt in extract_ocr_lines_for_frame(after_frame)]

    before_set = set(before_texts)
    after_set = set(after_texts)
    added = tuple(t for t in after_texts if t not in before_set)[:12]
    removed = tuple(t for t in before_texts if t not in after_set)[:12]

    # Detect newly surfaced error banners or validation failures.
    error_cues: list[str] = []
    for txt in added:
        low = txt.lower()
        if any(cue in low for cue in _ERROR_CUE_WORDS):
            error_cues.append(txt)

    # Check optional caller-provided expected post-action keywords against after-frame OCR text.
    after_joined = " ".join(after_texts).lower()
    matched_expected: list[str] = []
    norm_expected = [str(k).strip() for k in expected_keywords if str(k).strip()]
    for kw in norm_expected:
        if kw.lower() in after_joined:
            matched_expected.append(kw)

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    act_tag = f"「{action_desc}」" if action_desc else "该操作"

    if error_cues:
        return EmbodiedVerifyReceipt(
            verdict="error_detected",
            changed=changed,
            diff_pct=diff_pct,
            diff_regions=diff_regions,
            added_texts=added,
            removed_texts=removed,
            error_cues=tuple(error_cues[:4]),
            matched_expected=tuple(matched_expected),
            recovery_hint=(
                f"执行{act_tag}后画面新出现错误/校验提示（{'；'.join(error_cues[:2])}）；"
                "请先根据提示补齐必填项或修正参数，切勿原样重试。"
            ),
            elapsed_ms=elapsed_ms,
        )

    if norm_expected and not matched_expected:
        return EmbodiedVerifyReceipt(
            verdict="expectation_missed",
            changed=changed,
            diff_pct=diff_pct,
            diff_regions=diff_regions,
            added_texts=added,
            removed_texts=removed,
            error_cues=(),
            matched_expected=(),
            recovery_hint=(
                f"执行{act_tag}后未在界面中观察到预期结果（{', '.join(norm_expected[:3])}）；"
                "请核对页面状态或调整下一步操作路径。"
            ),
            elapsed_ms=elapsed_ms,
        )

    if not changed and not added:
        return EmbodiedVerifyReceipt(
            verdict="no_visual_change",
            changed=False,
            diff_pct=diff_pct,
            diff_regions=(),
            added_texts=(),
            removed_texts=(),
            error_cues=(),
            matched_expected=tuple(matched_expected),
            recovery_hint=(
                f"执行{act_tag}前后画面几乎无变化（变化占比 {diff_pct:.2f}%）；"
                "请核查焦点窗口、按钮可用状态或点击坐标，避免盲目重复同一动作。"
            ),
            elapsed_ms=elapsed_ms,
        )

    return EmbodiedVerifyReceipt(
        verdict="visual_change_confirmed",
        changed=changed or bool(added),
        diff_pct=diff_pct,
        diff_regions=diff_regions,
        added_texts=added,
        removed_texts=removed,
        error_cues=(),
        matched_expected=tuple(matched_expected),
        recovery_hint="",
        elapsed_ms=elapsed_ms,
    )


def capture_desktop_frame(*, tag: str = "desktop") -> VisionFrame | None:
    """Best-effort read-only local desktop capture for embodied pre/post action verification."""
    ts_ms = int(time.time() * 1000)
    with tempfile.TemporaryDirectory(prefix="xiaoshu_cap_") as tmpdir:
        out_png = Path(tmpdir) / "frame.png"
        commands: list[list[str]] = []
        if shutil.which("grim"):
            commands.append(["grim", str(out_png)])
        if shutil.which("scrot"):
            commands.append(["scrot", "-o", str(out_png)])
        if shutil.which("import"):
            commands.append(["import", "-window", "root", str(out_png)])

        for cmd in commands:
            try:
                proc = subprocess.run(cmd, timeout=4.0, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                if proc.returncode == 0 and out_png.exists() and out_png.stat().st_size > 0:
                    raw = out_png.read_bytes()
                    return VisionFrame(
                        b64=base64.b64encode(raw).decode("ascii"),
                        mime_type="image/png",
                        ts_ms=ts_ms,
                        tag=tag,
                    )
            except Exception:
                continue

    try:
        from PIL import ImageGrab

        img = ImageGrab.grab()
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return VisionFrame(
            b64=base64.b64encode(buf.getvalue()).decode("ascii"),
            mime_type="image/png",
            ts_ms=ts_ms,
            tag=tag,
        )
    except Exception as exc:
        logger.debug("capture_desktop_frame unavailable in headless session: %s", exc)
        return None
