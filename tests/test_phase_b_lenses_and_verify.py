from __future__ import annotations

import base64
import io
import os
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from server.cloud_agent import classify_step_and_recovery
from server.embodied_verify import verify_before_after_frames
from server.vision import VisionFrame
from server.vision_lenses import apply_vision_lenses, classify_vision_scene


def _img_to_frame(img: Image.Image, tag: str = "snap") -> VisionFrame:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return VisionFrame(b64=base64.b64encode(buf.getvalue()).decode("ascii"), mime_type="image/png", tag=tag)


def test_doc_deskew_removes_heavy_shadow_and_returns_enhanced_frame() -> None:
    # Build a synthetic dark desk with a slightly tilted white paper sheet covered on the left by a dark shadow.
    w, h = 420, 300
    img = Image.new("RGB", (w, h), (35, 45, 60))
    draw = ImageDraw.Draw(img)
    quad = [(60, 45), (365, 62), (350, 258), (48, 240)]
    draw.polygon(quad, fill=(245, 244, 236))
    # Draw dark strokes simulating homework lines
    draw.rectangle((110, 110, 260, 124), fill=(20, 25, 35))
    draw.rectangle((110, 155, 245, 169), fill=(20, 25, 35))

    # Overlay a strong uneven shadow over the left half of the paper
    arr = np.asarray(img, dtype=np.float32)
    arr[:, :210, :] *= 0.42
    shadowed = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    frame = _img_to_frame(shadowed, tag="skew_doc")

    assert classify_vision_scene("这张斜拍带阴影的作业纸写了什么？", [frame]) == "doc_scan"
    report = apply_vision_lenses("斜拍阴影作业纸", [frame], forced_lenses=("doc_deskew",))
    assert report.deskew_applied is True
    assert len(report.enhanced_frames) == 1
    assert "拉正" in report.prompt_augmentation or "去阴影" in report.prompt_augmentation

    # Verify the shadowed left side brightness recovered markedly after shadow removal
    out_img = Image.open(io.BytesIO(base64.b64decode(report.enhanced_frames[0].b64))).convert("L")
    out_arr = np.asarray(out_img, dtype=np.float32)
    left_mean = float(out_arr[:, : out_arr.shape[1] // 2].mean())
    right_mean = float(out_arr[:, out_arr.shape[1] // 2 :].mean())
    assert left_mean > 140.0
    assert abs(left_mean - right_mean) < 55.0


def test_crop_zoom_single_and_two_frame_produce_focused_2x_frame() -> None:
    # Single frame: blank top-left, dense high-contrast stripes in bottom-right corner.
    img = Image.new("RGB", (400, 260), (248, 250, 252))
    draw = ImageDraw.Draw(img)
    for y in range(165, 245, 8):
        draw.rectangle((235, y, 382, y + 3), fill=(15, 23, 42))
    f1 = _img_to_frame(img, tag="dense_ui")

    assert classify_vision_scene("右下角小字太小看不清，请放大细看", [f1]) == "tiny_detail"
    rep1 = apply_vision_lenses("小字看不清放大", [f1], forced_lenses=("crop_zoom",))
    assert len(rep1.enhanced_frames) == 2
    assert any("右下" in r for r in rep1.crop_regions)
    assert "放大" in rep1.prompt_augmentation

    # Two-frame diff crop: change in top-right box produces [after_full, before|after zoomed pair]
    before = Image.new("RGB", (320, 200), (240, 242, 245))
    after = before.copy()
    ImageDraw.Draw(after).rectangle((220, 20, 295, 80), fill=(220, 38, 38))
    rep2 = apply_vision_lenses(
        "前后两张图哪里变了",
        [_img_to_frame(before, "before"), _img_to_frame(after, "after")],
        forced_lenses=("crop_zoom", "diff_zoom"),
    )
    assert len(rep2.enhanced_frames) == 2
    assert any("右上" in r for r in rep2.diff_regions)
    assert any("右上" in r for r in rep2.crop_regions)


def test_embodied_verifier_all_verdicts_and_short_loop_integration(monkeypatch) -> None:
    base = Image.new("RGB", (240, 160), (240, 240, 240))
    same_f1 = _img_to_frame(base, "before")
    same_f2 = _img_to_frame(base, "after")

    # 1) No visual change -> no_visual_change
    r_none = verify_before_after_frames(same_f1, same_f2, action_desc="点击保存", run_ocr=False)
    assert r_none.verdict == "no_visual_change"
    assert r_none.passed is False
    assert "无变化" in r_none.recovery_hint

    # 2) Significant visual change without errors -> visual_change_confirmed
    changed_img = base.copy()
    ImageDraw.Draw(changed_img).rectangle((130, 80, 225, 145), fill=(34, 197, 94))
    changed_f = _img_to_frame(changed_img, "after")
    r_ok = verify_before_after_frames(same_f1, changed_f, action_desc="切换开关", run_ocr=False)
    assert r_ok.verdict == "visual_change_confirmed"
    assert r_ok.passed is True
    assert r_ok.diff_pct > 5.0

    # 3) Mock OCR error cue surfaced -> error_detected -> classify_step_and_recovery demotes to failed
    def _fake_ocr(frame: VisionFrame) -> list[tuple[str, str]]:
        if frame.tag == "before":
            return [("正中", "房间编号：未填写")]
        return [("正中", "房间编号：未填写"), ("中下", "提交失败：房间编号为必填项")]

    monkeypatch.setattr("server.embodied_verify.extract_ocr_lines_for_frame", _fake_ocr)
    r_err = verify_before_after_frames(same_f1, changed_f, action_desc="提交表单", run_ocr=True)
    assert r_err.verdict == "error_detected"
    assert r_err.passed is False
    assert any("提交失败" in c for c in r_err.error_cues)

    # 4) Expectation missed when expected keyword absent
    def _fake_ocr_no_match(frame: VisionFrame) -> list[tuple[str, str]]:
        return [("正中", "当前页面：首页")] if frame.tag == "after" else []

    monkeypatch.setattr("server.embodied_verify.extract_ocr_lines_for_frame", _fake_ocr_no_match)
    r_miss = verify_before_after_frames(
        same_f1,
        changed_f,
        action_desc="跳转设置页",
        expected_keywords=["Wi-Fi 绑定成功"],
        run_ocr=True,
    )
    assert r_miss.verdict == "expectation_missed"
    assert r_miss.passed is False

    # 5) Short-loop supervision decoupling demotes exit-0 tool step when _visual_verify fails
    quality, train_worth, hint = classify_step_and_recovery(
        tool_name="desktop_click",
        args_summary='{"target":"save_btn"}',
        result={"ok": True, "_visual_verify": r_err.to_dict()},
        status="ok",
        prior_steps=[],
    )
    assert quality == "failed"
    assert train_worth == 0
    assert "提交失败" in hint


def test_api_embodied_verify_frames_and_seven_scenes_policy() -> None:
    os.environ["XIAOSHU_SKIP_WARMUP"] = "1"
    from server.app import app

    before = Image.new("RGB", (200, 140), (245, 245, 245))
    after = before.copy()
    ImageDraw.Draw(after).rectangle((100, 60, 185, 125), fill=(59, 130, 246))
    bf = _img_to_frame(before, "before")
    af = _img_to_frame(after, "after")

    with TestClient(app) as client:
        resp = client.post(
            "/api/embodied/verify-frames",
            json={
                "before_b64": bf.b64,
                "after_b64": af.b64,
                "action_desc": "点击启用按钮",
                "run_ocr": False,
                "record_rsi": False,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["ok"] is True
        assert body["receipt"]["verdict"] == "visual_change_confirmed"
        assert body["receipt"]["passed"] is True

        lens_resp = client.get("/api/vision/lenses")
        assert lens_resp.status_code == 200
        policy = lens_resp.json()["active_policy"]
        assert "doc_scan" in policy
        assert "tiny_detail" in policy
        assert policy["doc_scan"]["lenses"] == ["doc_deskew", "ocr"]
        assert policy["tiny_detail"]["lenses"] == ["crop_zoom", "ocr"]
