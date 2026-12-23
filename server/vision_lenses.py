"""Modular Vision Lenses & Evidence-Driven RSI Lens-Selection Policy.

Architecture ("Native Eyes + Interchangeable Lenses + Bounded RSI"):
- Native eyes (`bare`): local Qwen4-35B + mmproj handles 80% of general scenes directly.
- Interchangeable zero-VRAM CPU lenses:
  * `ocr`        : RapidOCR (ONNX CPU) extracts crisp Chinese/math/UI text + spatial grid tags.
  * `diff_zoom`  : Pure Pillow/NumPy two-frame pixel delta radar & single-frame detail summary.
  * `think_mode` : Enables short model `<think>` reasoning for arithmetic/UI assertion turns.
- Bounded RSI policy (`LensPolicyEngine`):
  * Classifies each visual turn into a concrete scene (`homework_ocr`, `chart_table`,
    `two_frame_delta`, `ui_verify`, `general_scene`).
  * Selects at most 2 lenses per turn (hard latency/complexity guardrail).
  * Updates scene -> lens rankings ONLY from independent objective outcomes (benchmark pass/fail,
    verifier receipts, or explicit member thumbs-up/down), never self-reported confidence.
"""

from __future__ import annotations

import base64
import io
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from .vision import VisionFrame

logger = logging.getLogger("xiaoshu.vision_lenses")

VALID_LENSES = ("bare", "ocr", "diff_zoom", "think_mode")
MAX_LENSES_PER_TURN = 2

LENS_LABELS: dict[str, str] = {
    "bare": "👁️ 原配裸眼",
    "ocr": "📖 文字镜",
    "diff_zoom": "🔍 差分放大镜",
    "think_mode": "🧠 慢思镜",
}

DEFAULT_SCENE_LENSES: dict[str, tuple[str, ...]] = {
    "homework_ocr": ("ocr", "think_mode"),
    "chart_table": ("ocr",),
    "two_frame_delta": ("diff_zoom",),
    "ui_verify": ("ocr", "think_mode"),
    "general_scene": ("bare",),
}

SCENE_CANDIDATE_COMBOS: dict[str, tuple[tuple[str, ...], ...]] = {
    "homework_ocr": (("ocr", "think_mode"), ("think_mode",), ("ocr",), ("bare",)),
    "chart_table": (("ocr",), ("ocr", "think_mode"), ("bare",)),
    "two_frame_delta": (("diff_zoom",), ("diff_zoom", "ocr"), ("bare",)),
    "ui_verify": (("ocr", "think_mode"), ("ocr",), ("bare",)),
    "general_scene": (("bare",), ("ocr",), ("diff_zoom",)),
}

_OCR_LOCK = threading.Lock()
_OCR_ENGINE: Any = None
_OCR_UNAVAILABLE = False
OCR_MAX_LONG_EDGE = 1024


@dataclass(frozen=True)
class VisionLensReport:
    scene_type: str
    lenses: tuple[str, ...]
    lens_combo_key: str
    lens_badge: str
    prompt_augmentation: str
    enable_thinking: bool
    preprocess_ms: int
    policy_source: str = "default_prior"  # "default_prior" | "rsi_evidence" | "manual"
    ocr_line_count: int = 0
    diff_regions: tuple[str, ...] = field(default_factory=tuple)


def normalize_lens_combo(lenses: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    """Deduplicate, validate, and enforce MAX_LENSES_PER_TURN guardrail."""
    seen: list[str] = []
    for item in lenses:
        k = str(item or "").strip().lower()
        if k in VALID_LENSES and k not in seen:
            seen.append(k)
    if not seen:
        return ("bare",)
    if len(seen) > 1 and "bare" in seen:
        seen = [x for x in seen if x != "bare"]
    trimmed = seen[:MAX_LENSES_PER_TURN]
    # Canonical ordering prevents duplicate DB keys like "think_mode+ocr" vs "ocr+think_mode".
    trimmed.sort(key=lambda x: VALID_LENSES.index(x))
    return tuple(trimmed)


def lens_combo_key(lenses: tuple[str, ...] | list[str]) -> str:
    return "+".join(normalize_lens_combo(lenses))


def format_lens_badge(lenses: tuple[str, ...] | list[str]) -> str:
    norm = normalize_lens_combo(lenses)
    return " + ".join(LENS_LABELS.get(x, x) for x in norm)


def classify_vision_scene(text: str, frames: list[VisionFrame]) -> str:
    """Classify the visual request into one of 5 operational scenes."""
    t = (text or "").strip().lower()
    if len(frames) >= 2 or any(
        kw in t for kw in ("前后", "对比", "变化", "哪里变", "移动", "两张图", "两张画面", "区别", "不同")
    ):
        return "two_frame_delta"
    if any(
        kw in t for kw in ("柱状图", "折线图", "饼图", "图表", "统计", "表格", "最多", "最少", "毫米", "数值", "曲线", "坐标")
    ):
        return "chart_table"
    if any(
        kw in t for kw in ("界面", "按钮", "弹窗", "报错", "提交", "表单", "设置", "禁用", "修复", "页面", "屏幕", "点击")
    ):
        return "ui_verify"
    if any(
        kw in t for kw in ("作业", "算式", "口算", "算错", "对不对", "计算", "几道题", "正确答案", "数学题", "竖式", "批改")
    ):
        return "homework_ocr"
    return "general_scene"


def choose_lenses_with_rsi(
    scene_type: str,
    stats_rows: list[dict[str, Any]] | None = None,
    *,
    min_objective_samples: int = 3,
    latency_penalty_per_s: float = 0.015,
) -> tuple[tuple[str, ...], str]:
    """Select the optimal lens combo for `scene_type` using objective RSI evidence.

    Utility formula: `success_rate - latency_penalty_per_s * (avg_elapsed_ms / 1000.0)`
    Only combos with >= `min_objective_samples` verified outcomes can override the prior.
    """
    default_combo = DEFAULT_SCENE_LENSES.get(scene_type, ("bare",))
    if not stats_rows:
        return default_combo, "default_prior"

    allowed_keys = {lens_combo_key(c) for c in SCENE_CANDIDATE_COMBOS.get(scene_type, (default_combo,))}
    best_combo: tuple[str, ...] | None = None
    best_score = -1e9

    for row in stats_rows:
        if str(row.get("scene_type") or "") != scene_type:
            continue
        combo_str = str(row.get("lens_combo") or "").strip()
        if combo_str not in allowed_keys:
            continue
        pos = int(row.get("success_count") or 0)
        neg = int(row.get("fail_count") or 0)
        total = pos + neg
        if total < min_objective_samples:
            continue
        avg_ms = float(row.get("avg_elapsed_ms") or 0.0)
        success_rate = pos / float(total)
        # Mild latency tie-breaker so redundant lenses that add latency without accuracy lift get pruned.
        utility = success_rate - latency_penalty_per_s * (avg_ms / 1000.0)
        if utility > best_score:
            best_score = utility
            best_combo = normalize_lens_combo(combo_str.split("+"))

    if best_combo is None:
        return default_combo, "default_prior"
    return best_combo, "rsi_evidence"


def _get_ocr_engine() -> Any:
    global _OCR_ENGINE, _OCR_UNAVAILABLE
    if _OCR_UNAVAILABLE:
        return None
    if _OCR_ENGINE is not None:
        return _OCR_ENGINE
    with _OCR_LOCK:
        if _OCR_ENGINE is not None:
            return _OCR_ENGINE
        try:
            from rapidocr_onnxruntime import RapidOCR

            _OCR_ENGINE = RapidOCR()
            return _OCR_ENGINE
        except Exception as exc:
            logger.info("RapidOCR unavailable, OCR lens will degrade gracefully: %s", exc)
            _OCR_UNAVAILABLE = True
            return None


def warmup_vision_lenses_sync() -> bool:
    """Eagerly initialize RapidOCR ONNX session with a tiny dry-run frame so first real frame has 0 cold-start."""
    engine = _get_ocr_engine()
    if engine is None:
        return False
    try:
        import numpy as np

        dummy = np.full((64, 128, 3), 255, dtype=np.uint8)
        engine(dummy)
        return True
    except Exception as exc:
        logger.debug("Vision lenses warmup dry-run skipped: %s", exc)
        return False


def _decode_pil_rgb(frame: VisionFrame) -> Any:
    from PIL import Image

    raw = base64.b64decode(frame.b64)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def _resize_for_ocr(img: Any, max_long_edge: int = OCR_MAX_LONG_EDGE) -> Any:
    """Downscale oversized camera frames proportionally to keep CPU OCR crisp and ~2-3x faster."""
    w, h = img.size
    long_edge = max(w, h)
    if long_edge <= max_long_edge or long_edge <= 0:
        return img
    from PIL import Image

    scale = max_long_edge / float(long_edge)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", Image.BILINEAR)
    return img.resize((nw, nh), resample)


def _grid_position_label(cx_norm: float, cy_norm: float) -> str:
    col = "左" if cx_norm < 0.36 else ("右" if cx_norm > 0.64 else "中")
    row = "上" if cy_norm < 0.36 else ("下" if cy_norm > 0.64 else "中")
    if col == "中" and row == "中":
        return "正中"
    return f"{col}{row}"


def _run_ocr_lens(frames: list[VisionFrame]) -> tuple[str, int]:
    """Run lightweight CPU RapidOCR and return spatially anchored text lines."""
    engine = _get_ocr_engine()
    if engine is None or not frames:
        return "", 0
    import numpy as np

    sections: list[str] = []
    total_lines = 0
    for idx, frame in enumerate(frames[:2], start=1):
        try:
            img = _resize_for_ocr(_decode_pil_rgb(frame))
            w, h = img.size
            arr = np.asarray(img)
            result, _ = engine(arr)
            if not result:
                continue
            lines: list[str] = []
            for item in result[:24]:
                if len(item) < 3:
                    continue
                box, txt, conf = item[0], str(item[1] or "").strip(), float(item[2] or 0.0)
                if not txt or conf < 0.45:
                    continue
                xs = [float(pt[0]) for pt in box]
                ys = [float(pt[1]) for pt in box]
                pos = _grid_position_label((sum(xs) / len(xs)) / max(w, 1), (sum(ys) / len(ys)) / max(h, 1))
                lines.append(f"  - [{pos}] {txt}")
                total_lines += 1
            if lines:
                hdr = f"画面{idx}" if len(frames) > 1 else "画面"
                sections.append(f"{hdr} OCR文字读数（请以原图和文字读数交叉核对）：\n" + "\n".join(lines))
        except Exception as exc:
            logger.debug("OCR lens frame %d skipped: %s", idx, exc)
    return "\n".join(sections), total_lines


def _run_diff_zoom_lens(frames: list[VisionFrame]) -> tuple[str, tuple[str, ...]]:
    """Compute pure Pillow/NumPy two-frame change hotspots (or single-frame resolution/layout cue)."""
    if not frames:
        return "", ()
    try:
        import numpy as np
    except Exception:
        return "", ()

    if len(frames) >= 2:
        try:
            img1 = _decode_pil_rgb(frames[0]).resize((240, 160))
            img2 = _decode_pil_rgb(frames[1]).resize((240, 160))
            a1 = np.asarray(img1, dtype=np.int16)
            a2 = np.asarray(img2, dtype=np.int16)
            diff = np.abs(a1 - a2).mean(axis=2)  # shape (160, 240)
            changed = diff > 22.0
            overall_pct = float(changed.mean() * 100.0)
            if overall_pct < 0.4:
                return "【差分镜读数】两张画面几乎无明显像素变化（变化占比 < 0.4%）。", ()

            # Divide into 3x3 spatial grid to tell the VLM exactly which regions changed.
            hotspots: list[tuple[float, str]] = []
            row_names = ("上", "中", "下")
            col_names = ("左", "中", "右")
            gh, gw = changed.shape
            for r in range(3):
                y0, y1 = (r * gh) // 3, ((r + 1) * gh) // 3
                for c in range(3):
                    x0, x1 = (c * gw) // 3, ((c + 1) * gw) // 3
                    pct = float(changed[y0:y1, x0:x1].mean() * 100.0)
                    if pct >= 5.0:
                        label = "正中" if (r == 1 and c == 1) else f"{col_names[c]}{row_names[r]}"
                        hotspots.append((pct, label))
            hotspots.sort(reverse=True)
            top_labels = tuple(f"{lbl}({pct:.0f}%)" for pct, lbl in hotspots[:4])
            region_str = "、".join(top_labels) if top_labels else "多处细微变化"
            note = (
                f"【差分镜读数】两张画面整体变化占比 {overall_pct:.1f}%，显著变化热区位于：{region_str}。"
                "请重点对照这些区域的物体移动、增减或状态变化。"
            )
            return note, top_labels
        except Exception as exc:
            logger.debug("diff_zoom two-frame lens skipped: %s", exc)
            return "", ()

    # Single-frame lightweight sharpness/size cue
    try:
        img = _decode_pil_rgb(frames[0])
        w, h = img.size
        return f"【细节镜提示】当前画面分辨率 {w}×{h}，请仔细检查画面中的细小文字与边缘元素。", ()
    except Exception:
        return "", ()


def apply_vision_lenses(
    text: str,
    frames: list[VisionFrame],
    *,
    stats_rows: list[dict[str, Any]] | None = None,
    forced_lenses: list[str] | tuple[str, ...] | None = None,
) -> VisionLensReport:
    """Classify scene, choose lenses via RSI policy, run CPU lenses, and build prompt augmentation."""
    t0 = time.perf_counter()
    scene = classify_vision_scene(text, frames)
    if forced_lenses is not None:
        chosen = normalize_lens_combo(forced_lenses)
        policy_source = "manual"
    else:
        chosen, policy_source = choose_lenses_with_rsi(scene, stats_rows)

    notes: list[str] = []
    ocr_count = 0
    diff_regions: tuple[str, ...] = ()

    if "ocr" in chosen:
        ocr_note, ocr_count = _run_ocr_lens(frames)
        if ocr_note:
            notes.append(ocr_note)

    if "diff_zoom" in chosen:
        diff_note, diff_regions = _run_diff_zoom_lens(frames)
        if diff_note:
            notes.append(diff_note)

    enable_thinking = "think_mode" in chosen
    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    return VisionLensReport(
        scene_type=scene,
        lenses=chosen,
        lens_combo_key=lens_combo_key(chosen),
        lens_badge=format_lens_badge(chosen),
        prompt_augmentation="\n".join(notes),
        enable_thinking=enable_thinking,
        preprocess_ms=elapsed_ms,
        policy_source=policy_source,
        ocr_line_count=ocr_count,
        diff_regions=diff_regions,
    )
