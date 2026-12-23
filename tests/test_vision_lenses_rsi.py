from __future__ import annotations

import base64
import io
from pathlib import Path

from server.household_store import HouseholdStore
from server.vision import VisionFrame
from server.vision_lenses import (
    DEFAULT_SCENE_LENSES,
    apply_vision_lenses,
    choose_lenses_with_rsi,
    classify_vision_scene,
    format_lens_badge,
    lens_combo_key,
    normalize_lens_combo,
)


def _make_png_b64(width: int, height: int, fill: tuple[int, int, int], box: tuple[int, int, int, int] | None = None) -> str:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (width, height), fill)
    if box is not None:
        draw = ImageDraw.Draw(img)
        draw.rectangle(box, fill=(220, 40, 40))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_scene_classification_covers_five_embodied_modes() -> None:
    one = [VisionFrame(b64="AA==", mime_type="image/png", tag="snap")]
    two = [
        VisionFrame(b64="AA==", mime_type="image/png", tag="speech_start"),
        VisionFrame(b64="AA==", mime_type="image/png", tag="speech_end"),
    ]
    assert classify_vision_scene("请帮我检查作业算式对不对", one) == "homework_ocr"
    assert classify_vision_scene("请读出这张柱状图的数值", one) == "chart_table"
    assert classify_vision_scene("请核验弹窗里的状态开关", one) == "ui_verify"
    assert classify_vision_scene("这两张照片有什么变化", two) == "two_frame_delta"
    assert classify_vision_scene("桌子左边的积木是什么颜色", one) == "general_scene"


def test_normalize_lens_combo_enforces_max_two_and_canonical_order() -> None:
    assert normalize_lens_combo(["unknown", "ocr", "diff_zoom", "think_mode"]) == ("ocr", "diff_zoom")
    assert normalize_lens_combo(["bare", "ocr"]) == ("ocr",)
    assert normalize_lens_combo([]) == ("bare",)
    assert lens_combo_key(["think_mode", "ocr"]) == "ocr+think_mode"
    assert "文字镜" in format_lens_badge(("ocr", "think_mode"))


def test_rsi_selector_uses_default_prior_until_min_objective_samples() -> None:
    under_sampled = [
        {
            "scene_type": "homework_ocr",
            "lens_combo": "bare",
            "success_count": 2,
            "fail_count": 0,
            "avg_elapsed_ms": 2000.0,
        }
    ]
    combo, source = choose_lenses_with_rsi("homework_ocr", under_sampled, min_objective_samples=3)
    assert combo == DEFAULT_SCENE_LENSES["homework_ocr"]
    assert source == "default_prior"

    rich_stats = [
        {
            "scene_type": "homework_ocr",
            "lens_combo": "ocr+think_mode",
            "success_count": 5,
            "fail_count": 0,
            "avg_elapsed_ms": 6200.0,
        },
        {
            "scene_type": "homework_ocr",
            "lens_combo": "ocr",
            "success_count": 5,
            "fail_count": 0,
            "avg_elapsed_ms": 2800.0,
        },
        {
            "scene_type": "homework_ocr",
            "lens_combo": "bare",
            "success_count": 3,
            "fail_count": 2,
            "avg_elapsed_ms": 2500.0,
        },
    ]
    combo2, source2 = choose_lenses_with_rsi("homework_ocr", rich_stats, min_objective_samples=3)
    assert combo2 == ("ocr",)
    assert source2 == "rsi_evidence"


def test_diff_zoom_detects_bottom_right_change_hotspot() -> None:
    f1 = VisionFrame(b64=_make_png_b64(180, 120, (240, 240, 240)), mime_type="image/png", tag="speech_start")
    f2 = VisionFrame(
        b64=_make_png_b64(180, 120, (240, 240, 240), box=(125, 85, 175, 115)),
        mime_type="image/png",
        tag="speech_end",
    )
    report = apply_vision_lenses(
        "这两帧前后发生了什么变化？",
        [f1, f2],
        forced_lenses=("diff_zoom",),
    )
    assert report.scene_type == "two_frame_delta"
    assert report.lenses == ("diff_zoom",)
    assert report.enable_thinking is False
    assert "右下" in report.prompt_augmentation
    assert any("右下" in r for r in report.diff_regions)


def test_household_store_records_and_aggregates_vision_lens_stats(tmp_path: Path) -> None:
    store = HouseholdStore(tmp_path / "household.db")
    store.record_vision_lens_outcome(
        scene_type="homework_ocr",
        lens_combo="ocr+think_mode",
        success=True,
        elapsed_ms=5400,
    )
    store.record_vision_lens_outcome(
        scene_type="homework_ocr",
        lens_combo="ocr+think_mode",
        success=True,
        elapsed_ms=4600,
    )
    store.record_vision_lens_outcome(
        scene_type="homework_ocr",
        lens_combo="ocr+think_mode",
        success=False,
        elapsed_ms=5000,
    )

    rows = store.list_vision_lens_stats(scene_type="homework_ocr")
    assert len(rows) == 1
    row = rows[0]
    assert row["lens_combo"] == "ocr+think_mode"
    assert row["success_count"] == 2
    assert row["fail_count"] == 1
    assert row["total_elapsed_ms"] == 15000
    assert abs(row["avg_elapsed_ms"] - 5000.0) < 1e-6


def test_incremental_reply_extractor_strips_split_think_and_parses_json_reply() -> None:
    from server.cloud_agent import IncrementalReplyExtractor

    ex = IncrementalReplyExtractor()
    chunks = [
        "<thi",
        "nk>秘密思考过程不应该被朗读出来。</thi",
        'nk>```json\n{"emotion": "happy", "re',
        'ply": "哇，这是一道有趣的算术题！',
        '第二题应该是 34，不是 44 哦。\\n我们再核对一遍吧！", "card": {"title": "批改"}}```',
    ]
    emitted: list[str] = []
    for c in chunks:
        emitted.extend(ex.feed(c))
    emitted.extend(ex.flush())

    joined = "".join(emitted)
    assert "秘密思考" not in joined
    assert "emotion" not in joined
    assert "批改" not in joined
    assert len(emitted) >= 2
    assert "这是一道有趣的算术题！" in emitted[0]
    assert "34" in joined and "再核对一遍" in joined


def test_incremental_reply_extractor_handles_plain_text_and_unicode_escape() -> None:
    from server.cloud_agent import IncrementalReplyExtractor

    ex_plain = IncrementalReplyExtractor()
    out = ex_plain.feed("你好呀！小树正在陪你学习呢。") + ex_plain.flush()
    assert "".join(out) == "你好呀！小树正在陪你学习呢。"

    ex_uni = IncrementalReplyExtractor()
    out_u = ex_uni.feed('{"reply": "\\u5c0f\\u6811\\u4f60\\u597d\\uff01"}') + ex_uni.flush()
    assert "".join(out_u) == "小树你好！"


def test_ocr_resize_caps_oversized_frame_and_warmup_succeeds() -> None:
    from PIL import Image
    from server.vision_lenses import OCR_MAX_LONG_EDGE, _resize_for_ocr, warmup_vision_lenses_sync

    big = Image.new("RGB", (2400, 1600), (255, 255, 255))
    resized = _resize_for_ocr(big)
    assert max(resized.size) == OCR_MAX_LONG_EDGE
    assert resized.size == (1024, 683)

    small = Image.new("RGB", (640, 420), (255, 255, 255))
    assert _resize_for_ocr(small).size == (640, 420)
    assert warmup_vision_lenses_sync() is True
