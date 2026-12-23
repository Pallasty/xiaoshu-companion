"""Modular Vision Lenses & Evidence-Driven RSI Lens-Selection Policy.

Architecture ("Native Eyes + Interchangeable Lenses + Bounded RSI"):
- Native eyes (`bare`): local Qwen4-35B + mmproj handles general scenes directly.
- Interchangeable zero-VRAM CPU lenses (max 2 per turn):
  * `doc_deskew` : OpenCV perspective deskew + adaptive shadow removal for skewed phone homework shots.
  * `crop_zoom`  : Auto-crops dense text / two-frame diff hotspots at 2x magnification and feeds crisp
                   enhanced frames directly into the native VLM eyes.
  * `ocr`        : RapidOCR (ONNX CPU) extracts crisp Chinese/math/UI text + 9-grid spatial tags.
  * `diff_zoom`  : Pure Pillow/NumPy two-frame 3x3 pixel delta radar & single-frame detail summary.
  * `think_mode` : Enables short model `<think>` reasoning for arithmetic/UI assertion turns.
- Bounded RSI policy (`choose_lenses_with_rsi`):
  * Classifies each visual turn into a concrete scene (`homework_ocr`, `chart_table`,
    `two_frame_delta`, `ui_verify`, `doc_scan`, `tiny_detail`, `general_scene`).
  * Selects at most 2 lenses per turn (hard latency/complexity guardrail).
  * Updates scene -> lens rankings ONLY from independent objective outcomes (benchmark pass/fail,
    visual verifier receipts, or explicit member thumbs-up/down), never self-reported confidence.
"""

from __future__ import annotations

import base64
import io
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from .rust_media import RUST_MEDIA
from .vision import MAX_FRAMES_PER_TURN, VisionFrame

logger = logging.getLogger("xiaoshu.vision_lenses")

# Canonical ordering puts image-transform lenses before OCR/diff/think so chaining composes cleanly.
VALID_LENSES = ("bare", "doc_deskew", "crop_zoom", "ocr", "diff_zoom", "think_mode")
MAX_LENSES_PER_TURN = 2

LENS_LABELS: dict[str, str] = {
    "bare": "👁️ 原配裸眼",
    "doc_deskew": "📐 拉正去阴影镜",
    "crop_zoom": "🔎 局部放大镜",
    "ocr": "📖 文字镜",
    "diff_zoom": "🔍 差分放大镜",
    "think_mode": "🧠 慢思镜",
}

ALL_VISION_SCENES = (
    "homework_ocr",
    "doc_scan",
    "chart_table",
    "tiny_detail",
    "two_frame_delta",
    "ui_verify",
    "general_scene",
)

DEFAULT_SCENE_LENSES: dict[str, tuple[str, ...]] = {
    "homework_ocr": ("ocr", "think_mode"),
    "doc_scan": ("doc_deskew", "ocr"),
    "chart_table": ("ocr",),
    "tiny_detail": ("crop_zoom", "ocr"),
    "two_frame_delta": ("diff_zoom",),
    "ui_verify": ("ocr", "think_mode"),
    "general_scene": ("bare",),
}

SCENE_CANDIDATE_COMBOS: dict[str, tuple[tuple[str, ...], ...]] = {
    "homework_ocr": (("ocr", "think_mode"), ("doc_deskew", "ocr"), ("think_mode",), ("ocr",), ("bare",)),
    "doc_scan": (("doc_deskew", "ocr"), ("doc_deskew", "think_mode"), ("doc_deskew",), ("ocr", "think_mode"), ("bare",)),
    "chart_table": (("ocr",), ("crop_zoom", "ocr"), ("ocr", "think_mode"), ("bare",)),
    "tiny_detail": (("crop_zoom", "ocr"), ("crop_zoom",), ("crop_zoom", "think_mode"), ("ocr",), ("bare",)),
    "two_frame_delta": (("diff_zoom",), ("crop_zoom", "diff_zoom"), ("ocr", "diff_zoom"), ("bare",)),
    "ui_verify": (("ocr", "think_mode"), ("crop_zoom", "ocr"), ("ocr",), ("bare",)),
    "general_scene": (("bare",), ("ocr",), ("diff_zoom",), ("crop_zoom",)),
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
    enhanced_frames: tuple[VisionFrame, ...] = field(default_factory=tuple)
    deskew_applied: bool = False
    crop_regions: tuple[str, ...] = field(default_factory=tuple)


def normalize_lens_combo(lenses: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    """Deduplicate, validate, canonicalize order, and enforce MAX_LENSES_PER_TURN guardrail."""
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
    trimmed.sort(key=lambda x: VALID_LENSES.index(x))
    return tuple(trimmed)


def lens_combo_key(lenses: tuple[str, ...] | list[str]) -> str:
    return "+".join(normalize_lens_combo(lenses))


def format_lens_badge(lenses: tuple[str, ...] | list[str]) -> str:
    norm = normalize_lens_combo(lenses)
    return " + ".join(LENS_LABELS.get(x, x) for x in norm)


def classify_vision_scene(text: str, frames: list[VisionFrame]) -> str:
    """Classify the visual request into one of 7 operational scenes."""
    t = (text or "").strip().lower()
    if len(frames) >= 2 or any(
        kw in t for kw in ("前后", "对比", "变化", "哪里变", "移动", "两张图", "两张画面", "区别", "不同")
    ):
        return "two_frame_delta"
    if any(
        kw in t for kw in ("斜拍", "拍斜", "拍歪", "歪了", "阴影", "暗影", "反光", "拉正", "去阴影", "扫描件", "纸面")
    ):
        return "doc_scan"
    if any(
        kw in t for kw in ("小字", "看不清", "放大", "局部", "密密麻麻", "细看", "角落", "太小")
    ):
        return "tiny_detail"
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
        canonical_str = lens_combo_key(combo_str.split("+")) if combo_str else ""
        if canonical_str not in allowed_keys:
            continue
        pos = int(row.get("success_count") or 0)
        neg = int(row.get("fail_count") or 0)
        total = pos + neg
        if total < min_objective_samples:
            continue
        avg_ms = float(row.get("avg_elapsed_ms") or 0.0)
        success_rate = pos / float(total)
        utility = success_rate - latency_penalty_per_s * (avg_ms / 1000.0)
        if utility > best_score:
            best_score = utility
            best_combo = normalize_lens_combo(canonical_str.split("+"))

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


def _encode_pil_to_frame(img: Any, *, tag: str = "enhanced", ts_ms: int = 0) -> VisionFrame:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return VisionFrame(
        b64=base64.b64encode(buf.getvalue()).decode("ascii"),
        mime_type="image/png",
        ts_ms=ts_ms,
        tag=tag,
    )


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


def _order_quad_points(pts: Any) -> Any:
    import numpy as np

    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[int(np.argmin(s))]  # top-left
    rect[2] = pts[int(np.argmax(s))]  # bottom-right
    d = np.diff(pts, axis=1)
    rect[1] = pts[int(np.argmin(d))]  # top-right
    rect[3] = pts[int(np.argmax(d))]  # bottom-left
    return rect


def _run_doc_deskew_lens(frames: list[VisionFrame]) -> tuple[list[VisionFrame], str, bool]:
    """Perspective-correct skewed paper shots and remove uneven lamp/hand shadows (pure CPU OpenCV)."""
    if not frames:
        return [], "", False
    try:
        import cv2
        import numpy as np
        from PIL import Image
    except Exception as exc:
        logger.debug("doc_deskew unavailable: %s", exc)
        return list(frames), "", False

    out_frames: list[VisionFrame] = []
    actions: list[str] = []
    any_changed = False

    for idx, frame in enumerate(frames[:MAX_FRAMES_PER_TURN], start=1):
        try:
            pil_img = _decode_pil_rgb(frame)
            rgb = np.asarray(pil_img)
            h, w = rgb.shape[:2]
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

            warped_bgr = bgr
            did_perspective = False
            # 1) Try to find a prominent 4-corner paper sheet contour (18% - 92% of frame area).
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            edges = cv2.Canny(blurred, 50, 150)
            edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contours = sorted(contours, key=cv2.contourArea, reverse=True)
            img_area = float(w * h)
            for cnt in contours[:6]:
                area = float(cv2.contourArea(cnt))
                if area < img_area * 0.18 or area > img_area * 0.94:
                    continue
                peri = cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, 0.025 * peri, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    quad = _order_quad_points(approx.reshape(4, 2).astype(np.float32))
                    tl, tr, br, bl = quad
                    w_top = float(np.linalg.norm(tr - tl))
                    w_bot = float(np.linalg.norm(br - bl))
                    h_left = float(np.linalg.norm(bl - tl))
                    h_right = float(np.linalg.norm(br - tr))
                    dst_w = max(160, int(round(max(w_top, w_bot))))
                    dst_h = max(160, int(round(max(h_left, h_right))))
                    dst_pts = np.array(
                        [[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]],
                        dtype=np.float32,
                    )
                    mat = cv2.getPerspectiveTransform(quad, dst_pts)
                    warped_bgr = cv2.warpPerspective(bgr, mat, (dst_w, dst_h), flags=cv2.INTER_CUBIC)
                    did_perspective = True
                    any_changed = True
                    actions.append(f"画面{idx}完成四点透视拉正({dst_w}×{dst_h})")
                    break

            # 2) Adaptive shadow removal on LAB luminance channel (preserves ink colors like red pen).
            lab = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2LAB)
            l_chan, a_chan, b_chan = cv2.split(lab)
            ksize = max(15, (min(l_chan.shape[:2]) // 14) | 1)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
            bg = cv2.morphologyEx(l_chan, cv2.MORPH_CLOSE, kernel)
            bg = np.maximum(bg, 24).astype(np.uint8)
            l_flat = cv2.divide(l_chan, bg, scale=255)
            # Blend flattened luminance with original so dark ink stays rich while shadows lift cleanly.
            l_blend = cv2.addWeighted(l_flat, 0.78, l_chan, 0.22, 0)
            clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
            l_clean = clahe.apply(l_blend)
            clean_bgr = cv2.cvtColor(cv2.merge((l_clean, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
            clean_rgb = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB)
            any_changed = True
            if not did_perspective:
                actions.append(f"画面{idx}完成自适应去阴影与对比度增强")
            else:
                actions.append(f"画面{idx}完成去阴影增强")
            out_frames.append(
                _encode_pil_to_frame(
                    Image.fromarray(clean_rgb),
                    tag=f"{frame.tag}_deskew",
                    ts_ms=frame.ts_ms,
                )
            )
        except Exception as exc:
            logger.debug("doc_deskew frame %d fallback to original: %s", idx, exc)
            out_frames.append(frame)

    note = (
        f"【拉正去阴影镜】已对画面完成预处理（{'；'.join(actions)}），送入图像已拉正并抹平阴影，请直接辨认清晰字迹与算式。"
        if actions
        else ""
    )
    return out_frames, note, any_changed


def _find_dense_detail_crop_box(rgb: Any) -> tuple[int, int, int, int, str]:
    """Locate the highest text/edge-density sub-region in a single frame for 2x magnification."""
    import numpy as np

    h, w = rgb.shape[:2]
    if RUST_MEDIA.active:
        native = RUST_MEDIA.find_dense_crop_box(rgb, grad_threshold=18.0)
        if native is not None:
            x0, y0, x1, y1, _ = native
            cx = (x0 + x1) / (2.0 * max(w, 1))
            cy = (y0 + y1) / (2.0 * max(h, 1))
            return x0, y0, x1, y1, _grid_position_label(cx, cy)

    gray = rgb.mean(axis=2)
    # Gradient energy highlights tiny text / dense UI tables while ignoring blank background.
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    energy = (gx + gy) > 18.0

    # Evaluate overlapping 50%-width x 50%-height windows on a 3x3 stride grid.
    win_w = max(80, int(round(w * 0.52)))
    win_h = max(60, int(round(h * 0.52)))
    best_score = -1.0
    best_box = (0, 0, win_w, win_h)
    xs = [0, max(0, (w - win_w) // 2), max(0, w - win_w)]
    ys = [0, max(0, (h - win_h) // 2), max(0, h - win_h)]
    for y0 in ys:
        y1 = min(h, y0 + win_h)
        for x0 in xs:
            x1 = min(w, x0 + win_w)
            score = float(energy[y0:y1, x0:x1].mean())
            if score > best_score:
                best_score = score
                best_box = (x0, y0, x1, y1)

    x0, y0, x1, y1 = best_box
    cx = (x0 + x1) / (2.0 * max(w, 1))
    cy = (y0 + y1) / (2.0 * max(h, 1))
    return x0, y0, x1, y1, _grid_position_label(cx, cy)


def _run_crop_zoom_lens(frames: list[VisionFrame]) -> tuple[list[VisionFrame], str, tuple[str, ...]]:
    """Auto-crop and 2x-magnify the densest detail region (1f) or diff hotspot (2f)."""
    if not frames:
        return [], "", ()
    try:
        import numpy as np
        from PIL import Image
    except Exception:
        return list(frames), "", ()

    resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", Image.BILINEAR)

    if len(frames) >= 2:
        try:
            img1 = _decode_pil_rgb(frames[0])
            img2 = _decode_pil_rgb(frames[1])
            w, h = img1.size
            if img2.size != (w, h):
                img2 = img2.resize((w, h), resample)
            a1_u8 = np.asarray(img1, dtype=np.uint8)
            a2_u8 = np.asarray(img2, dtype=np.uint8)
            if RUST_MEDIA.active:
                ndiff = RUST_MEDIA.two_frame_diff_grid(a1_u8, a2_u8, threshold=22.0)
                if ndiff is None or ndiff.changed_pixels < 20:
                    return list(frames), "", ()
                raw_x0, raw_y0, raw_x1, raw_y1 = ndiff.bbox
            else:
                changed = np.abs(a1_u8.astype(np.int16) - a2_u8.astype(np.int16)).mean(axis=2) > 22.0
                ys, xs = np.where(changed)
                if xs.size < 20:
                    return list(frames), "", ()
                raw_x0, raw_y0, raw_x1, raw_y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
            pad_x = max(24, int(round((raw_x1 - raw_x0) * 0.25)))
            pad_y = max(20, int(round((raw_y1 - raw_y0) * 0.25)))
            x0 = max(0, raw_x0 - pad_x)
            y0 = max(0, raw_y0 - pad_y)
            x1 = min(w, raw_x1 + pad_x)
            y1 = min(h, raw_y1 + pad_y)
            # Keep crop bounded so 2x zoom stays crisp and compact.
            c1 = img1.crop((x0, y0, x1, y1))
            c2 = img2.crop((x0, y0, x1, y1))
            zw = min(512, max(160, (x1 - x0) * 2))
            zh = min(420, max(120, int(round(zw * (y1 - y0) / max(1, (x1 - x0))))))
            c1z = c1.resize((zw, zh), resample)
            c2z = c2.resize((zw, zh), resample)
            canvas = Image.new("RGB", (zw * 2 + 8, zh), (30, 41, 59))
            canvas.paste(c1z, (0, 0))
            canvas.paste(c2z, (zw + 8, 0))
            pos = _grid_position_label((x0 + x1) / (2.0 * max(w, 1)), (y0 + y1) / (2.0 * max(h, 1)))
            zoom_frame = _encode_pil_to_frame(canvas, tag="crop_zoom_delta", ts_ms=frames[1].ts_ms)
            # Keep full 'after' frame + zoomed before|after hotspot pair within MAX_FRAMES_PER_TURN (2).
            note = (
                f"【局部放大镜】已将两帧变化最集中的[{pos}]区域 2× 放大并左右拼成第 2 张对照图（左=操作前，右=操作后），"
                "请结合第 1 张操作后全景与第 2 张放大对照图精准核对细节。"
            )
            return [frames[1], zoom_frame], note, (f"{pos}热区2×对照",)
        except Exception as exc:
            logger.debug("crop_zoom 2-frame skipped: %s", exc)
            return list(frames), "", ()

    # Single-frame dense detail crop: return [original, 2x zoomed detail] within MAX_FRAMES_PER_TURN (2).
    try:
        img = _decode_pil_rgb(frames[0])
        rgb = np.asarray(img)
        x0, y0, x1, y1, pos = _find_dense_detail_crop_box(rgb)
        crop = img.crop((x0, y0, x1, y1))
        cw, ch = crop.size
        scale = min(2.0, OCR_MAX_LONG_EDGE / float(max(cw, ch, 1)))
        zoomed = crop.resize((max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))), resample)
        zoom_frame = _encode_pil_to_frame(zoomed, tag="crop_zoom_detail", ts_ms=frames[0].ts_ms)
        note = (
            f"【局部放大镜】已自动定位画面细节最密集的[{pos}]区域并生成第 2 张 2× 放大特写图，"
            "请以第 1 张全景定位上下文，以第 2 张特写图准确读出细小文字与数值。"
        )
        return [frames[0], zoom_frame], note, (f"{pos}特写2×",)
    except Exception as exc:
        logger.debug("crop_zoom single-frame skipped: %s", exc)
        return list(frames), "", ()


def extract_ocr_lines_for_frame(frame: VisionFrame) -> list[tuple[str, str]]:
    """Return list of `(grid_pos, text)` OCR detections for a single frame (reused by embodied verifier)."""
    engine = _get_ocr_engine()
    if engine is None:
        return []
    import numpy as np

    try:
        img = _resize_for_ocr(_decode_pil_rgb(frame))
        w, h = img.size
        arr = np.asarray(img)
        result, _ = engine(arr)
        if not result:
            return []
        lines: list[tuple[str, str]] = []
        for item in result[:32]:
            if len(item) < 3:
                continue
            box, txt, conf = item[0], str(item[1] or "").strip(), float(item[2] or 0.0)
            if not txt or conf < 0.45:
                continue
            xs = [float(pt[0]) for pt in box]
            ys = [float(pt[1]) for pt in box]
            pos = _grid_position_label((sum(xs) / len(xs)) / max(w, 1), (sum(ys) / len(ys)) / max(h, 1))
            lines.append((pos, txt))
        return lines
    except Exception as exc:
        logger.debug("extract_ocr_lines_for_frame failed: %s", exc)
        return []


def _run_ocr_lens(frames: list[VisionFrame]) -> tuple[str, int]:
    """Run lightweight CPU RapidOCR and return spatially anchored text lines."""
    if not frames:
        return "", 0
    sections: list[str] = []
    total_lines = 0
    for idx, frame in enumerate(frames[:MAX_FRAMES_PER_TURN], start=1):
        detected = extract_ocr_lines_for_frame(frame)
        if not detected:
            continue
        lines = [f"  - [{pos}] {txt}" for pos, txt in detected[:24]]
        total_lines += len(lines)
        hdr = f"画面{idx}" if len(frames) > 1 else "画面"
        sections.append(f"{hdr} OCR文字读数（请以原图和文字读数交叉核对）：\n" + "\n".join(lines))
    return "\n".join(sections), total_lines


def compute_two_frame_diff_stats(frame1: VisionFrame, frame2: VisionFrame) -> tuple[float, tuple[str, ...]]:
    """Compute overall pixel change % and top 3x3 spatial hotspots between two frames."""
    try:
        import numpy as np

        img1 = _decode_pil_rgb(frame1).resize((240, 160))
        img2 = _decode_pil_rgb(frame2).resize((240, 160))
        row_names = ("上", "中", "下")
        col_names = ("左", "中", "右")
        if RUST_MEDIA.active:
            ndiff = RUST_MEDIA.two_frame_diff_grid(
                np.asarray(img1, dtype=np.uint8),
                np.asarray(img2, dtype=np.uint8),
                threshold=22.0,
            )
            if ndiff is not None:
                if ndiff.overall_pct < 0.35:
                    return ndiff.overall_pct, ()
                hotspots: list[tuple[float, str]] = []
                for idx, pct in enumerate(ndiff.grid_pct):
                    if pct >= 4.0:
                        r, c = divmod(idx, 3)
                        label = "正中" if (r == 1 and c == 1) else f"{col_names[c]}{row_names[r]}"
                        hotspots.append((pct, label))
                hotspots.sort(reverse=True)
                return ndiff.overall_pct, tuple(f"{lbl}({pct:.0f}%)" for pct, lbl in hotspots[:4])

        a1 = np.asarray(img1, dtype=np.int16)
        a2 = np.asarray(img2, dtype=np.int16)
        diff = np.abs(a1 - a2).mean(axis=2)
        changed = diff > 22.0
        overall_pct = float(changed.mean() * 100.0)
        if overall_pct < 0.35:
            return overall_pct, ()

        hotspots = []
        gh, gw = changed.shape
        for r in range(3):
            y0, y1 = (r * gh) // 3, ((r + 1) * gh) // 3
            for c in range(3):
                x0, x1 = (c * gw) // 3, ((c + 1) * gw) // 3
                pct = float(changed[y0:y1, x0:x1].mean() * 100.0)
                if pct >= 4.0:
                    label = "正中" if (r == 1 and c == 1) else f"{col_names[c]}{row_names[r]}"
                    hotspots.append((pct, label))
        hotspots.sort(reverse=True)
        top_labels = tuple(f"{lbl}({pct:.0f}%)" for pct, lbl in hotspots[:4])
        return overall_pct, top_labels
    except Exception as exc:
        logger.debug("compute_two_frame_diff_stats failed: %s", exc)
        return 0.0, ()


def _run_diff_zoom_lens(frames: list[VisionFrame]) -> tuple[str, tuple[str, ...]]:
    """Compute pure Pillow/NumPy two-frame change hotspots (or single-frame resolution/layout cue)."""
    if not frames:
        return "", ()

    if len(frames) >= 2:
        overall_pct, top_labels = compute_two_frame_diff_stats(frames[0], frames[1])
        if overall_pct < 0.35:
            return "【差分镜读数】两张画面几乎无明显像素变化（变化占比 < 0.35%）。", ()
        region_str = "、".join(top_labels) if top_labels else "多处细微变化"
        note = (
            f"【差分镜读数】两张画面整体变化占比 {overall_pct:.1f}%，显著变化热区位于：{region_str}。"
            "请重点对照这些区域的物体移动、增减或状态变化。"
        )
        return note, top_labels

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
    """Classify scene, choose lenses via RSI policy, run CPU lenses, and build prompt + frame augmentation."""
    t0 = time.perf_counter()
    scene = classify_vision_scene(text, frames)
    if forced_lenses is not None:
        chosen = normalize_lens_combo(forced_lenses)
        policy_source = "manual"
    else:
        chosen, policy_source = choose_lenses_with_rsi(scene, stats_rows)

    working_frames: list[VisionFrame] = list(frames[:MAX_FRAMES_PER_TURN])
    notes: list[str] = []
    ocr_count = 0
    diff_regions: tuple[str, ...] = ()
    deskew_applied = False
    crop_regions: tuple[str, ...] = ()

    # Image-transform lenses run BEFORE OCR so OCR & native eyes both benefit from cleaned/zoomed frames.
    if "doc_deskew" in chosen:
        working_frames, deskew_note, deskew_applied = _run_doc_deskew_lens(working_frames)
        if deskew_note:
            notes.append(deskew_note)

    if "diff_zoom" in chosen:
        # Compute diff on original/deskewed pair BEFORE crop_zoom replaces frame list.
        diff_note, diff_regions = _run_diff_zoom_lens(working_frames)
        if diff_note:
            notes.append(diff_note)

    if "crop_zoom" in chosen:
        working_frames, crop_note, crop_regions = _run_crop_zoom_lens(working_frames)
        if crop_note:
            notes.append(crop_note)

    if "ocr" in chosen:
        ocr_note, ocr_count = _run_ocr_lens(working_frames)
        if ocr_note:
            notes.append(ocr_note)

    enable_thinking = "think_mode" in chosen
    augmentation = "\n\n".join(notes).strip()
    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    return VisionLensReport(
        scene_type=scene,
        lenses=chosen,
        lens_combo_key=lens_combo_key(chosen),
        lens_badge=format_lens_badge(chosen),
        prompt_augmentation=augmentation,
        enable_thinking=enable_thinking,
        preprocess_ms=elapsed_ms,
        policy_source=policy_source,
        ocr_line_count=ocr_count,
        diff_regions=diff_regions,
        enhanced_frames=tuple(working_frames),
        deskew_applied=deskew_applied,
        crop_regions=crop_regions,
    )
