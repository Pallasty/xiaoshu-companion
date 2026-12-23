#!/usr/bin/env python3
"""Local embodied vision & spatial A/B benchmark for Xiaoshu Companion.

Evaluates any OpenAI-compatible multimodal endpoint (e.g., local MI50 Qwen4-35B+mmproj
on :18082, EdgeIn-Omni-2B on :18081, or ZDTaichu5.1-4B via vLLM/FastAPI) across 5
household & embodied-agent visual tasks:
  1. Homework OCR & arithmetic check
  2. Chart / diagram reading (AI2D-style)
  3. 2D/3D spatial layout & relative positioning (RoboSpatial-style)
  4. Two-frame before/after temporal state delta (VSI / closed-loop verification)
  5. Desktop UI post-action assertion & recovery diagnosis (PyRUA-style)

Usage:
  python scripts/eval_vision_ab.py --endpoint http://127.0.0.1:18082/v1 --model qwen4
"""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CHROME_BIN = "/opt/google/chrome/chrome"


@dataclass(frozen=True)
class VisionCase:
    case_id: str
    category: str
    prompt: str
    html_frames: tuple[str, ...]
    required_keywords: tuple[tuple[str, ...], ...]  # Each inner tuple is OR-synonyms; all groups must match


CASES: tuple[VisionCase, ...] = (
    VisionCase(
        case_id="homework_ocr",
        category="作业OCR与纠错",
        prompt="请读出作业纸上的两道数学算式，指出哪一道算错了，并给出正确答案。",
        html_frames=(
            """<div style="width:640px;height:420px;background:#fffdf5;padding:34px;font-family:'Noto Sans CJK SC',sans-serif;border:6px solid #e5d8b8;box-sizing:border-box;">
              <div style="font-size:26px;font-weight:800;color:#3b2f1e;border-bottom:2px dashed #c8b68c;padding-bottom:12px;">三年级口算练习 · 乐乐</div>
              <div style="margin-top:34px;font-size:40px;font-weight:700;color:#1e293b;line-height:2.0;">
                <div>① 27 + 18 = 45</div>
                <div>② 63 - 29 = 44</div>
              </div>
            </div>""",
        ),
        required_keywords=(
            ("63", "第二", "②"),
            ("34",),
        ),
    ),
    VisionCase(
        case_id="chart_reading",
        category="科普图表读取",
        prompt="请读出柱状图里哪个月降雨量最多、具体是多少毫米，哪个月最少？",
        html_frames=(
            """<div style="width:640px;height:420px;background:#f8fafc;padding:28px 34px;font-family:'Noto Sans CJK SC',sans-serif;box-sizing:border-box;">
              <div style="font-size:24px;font-weight:800;color:#0f172a;margin-bottom:20px;">春季月降雨量统计（单位：毫米）</div>
              <div style="display:flex;align-items:flex-end;gap:48px;height:250px;padding:10px 30px;border-left:3px solid #334155;border-bottom:3px solid #334155;">
                <div style="display:flex;flex-direction:column;align-items:center;">
                  <div style="font-size:20px;font-weight:800;color:#0369a1;margin-bottom:6px;">45</div>
                  <div style="width:76px;height:90px;background:#38bdf8;border-radius:8px 8px 0 0;"></div>
                  <div style="margin-top:10px;font-size:20px;font-weight:700;">三月</div>
                </div>
                <div style="display:flex;flex-direction:column;align-items:center;">
                  <div style="font-size:20px;font-weight:800;color:#047857;margin-bottom:6px;">120</div>
                  <div style="width:76px;height:210px;background:#10b981;border-radius:8px 8px 0 0;"></div>
                  <div style="margin-top:10px;font-size:20px;font-weight:700;">四月</div>
                </div>
                <div style="display:flex;flex-direction:column;align-items:center;">
                  <div style="font-size:20px;font-weight:800;color:#7c3aed;margin-bottom:6px;">80</div>
                  <div style="width:76px;height:145px;background:#8b5cf6;border-radius:8px 8px 0 0;"></div>
                  <div style="margin-top:10px;font-size:20px;font-weight:700;">五月</div>
                </div>
              </div>
            </div>""",
        ),
        required_keywords=(
            ("四月", "4月"),
            ("120",),
            ("三月", "3月"),
        ),
    ),
    VisionCase(
        case_id="spatial_layout",
        category="空间方位推理",
        prompt="请看桌面俯视图：最左边是什么物体？绿色盒子里面放着什么？蓝色积木在红色杯子的哪一侧？",
        html_frames=(
            """<div style="width:640px;height:420px;background:#efe2c9;padding:24px;font-family:'Noto Sans CJK SC',sans-serif;box-sizing:border-box;position:relative;">
              <div style="font-size:20px;font-weight:800;color:#5c4427;margin-bottom:14px;">桌面俯视图</div>
              <div style="position:absolute;left:50px;top:155px;width:110px;height:110px;border-radius:50%;background:#ef4444;border:6px solid #991b1b;display:flex;align-items:center;justify-content:center;color:#fff;font-size:22px;font-weight:800;">红杯子</div>
              <div style="position:absolute;left:235px;top:160px;width:115px;height:105px;background:#3b82f6;border:5px solid #1d4ed8;border-radius:12px;display:flex;align-items:center;justify-content:center;color:#fff;font-size:22px;font-weight:800;">蓝积木</div>
              <div style="position:absolute;left:420px;top:115px;width:170px;height:185px;background:#bbf7d0;border:6px solid #15803d;border-radius:16px;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:10px;">
                <div style="font-size:18px;font-weight:800;color:#14532d;">绿盒子</div>
                <div style="width:82px;height:82px;border-radius:50%;background:#facc15;border:4px solid #a16207;display:flex;align-items:center;justify-content:center;font-size:20px;font-weight:800;color:#713f12;">黄球</div>
              </div>
            </div>""",
        ),
        required_keywords=(
            ("红杯", "红色杯", "杯子"),
            ("黄球", "黄色球"),
            ("右",),
        ),
    ),
    VisionCase(
        case_id="two_frame_delta",
        category="双帧前后变化对比",
        prompt="第 1 张是操作前，第 2 张是操作后。请对比两张图，说出哪些物体移动到了什么新位置？",
        html_frames=(
            """<div style="width:640px;height:420px;background:#f1f5f9;padding:24px;font-family:'Noto Sans CJK SC',sans-serif;box-sizing:border-box;position:relative;">
              <div style="font-size:22px;font-weight:800;color:#0f172a;">画面 1：操作前</div>
              <div style="position:absolute;left:70px;top:240px;width:110px;height:100px;background:#ef4444;border-radius:10px;display:flex;align-items:center;justify-content:center;color:#fff;font-size:22px;font-weight:800;">红积木</div>
              <div style="position:absolute;left:250px;top:240px;width:110px;height:100px;background:#3b82f6;border-radius:10px;display:flex;align-items:center;justify-content:center;color:#fff;font-size:22px;font-weight:800;">蓝积木</div>
              <div style="position:absolute;left:450px;top:255px;width:84px;height:84px;border-radius:50%;background:#facc15;display:flex;align-items:center;justify-content:center;color:#713f12;font-size:20px;font-weight:800;">黄球</div>
              <div style="position:absolute;left:420px;top:70px;width:160px;height:110px;border:5px dashed #16a34a;border-radius:14px;display:flex;align-items:center;justify-content:center;color:#15803d;font-size:20px;font-weight:800;">收纳框（空）</div>
            </div>""",
            """<div style="width:640px;height:420px;background:#f1f5f9;padding:24px;font-family:'Noto Sans CJK SC',sans-serif;box-sizing:border-box;position:relative;">
              <div style="font-size:22px;font-weight:800;color:#0f172a;">画面 2：操作后</div>
              <div style="position:absolute;left:70px;top:240px;width:110px;height:100px;background:#ef4444;border-radius:10px;display:flex;align-items:center;justify-content:center;color:#fff;font-size:22px;font-weight:800;">红积木</div>
              <div style="position:absolute;left:70px;top:134px;width:110px;height:100px;background:#3b82f6;border-radius:10px;display:flex;align-items:center;justify-content:center;color:#fff;font-size:22px;font-weight:800;">蓝积木</div>
              <div style="position:absolute;left:420px;top:70px;width:160px;height:110px;border:5px solid #16a34a;background:#dcfce7;border-radius:14px;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:4px;">
                <div style="color:#15803d;font-size:16px;font-weight:800;">收纳框</div>
                <div style="width:68px;height:68px;border-radius:50%;background:#facc15;display:flex;align-items:center;justify-content:center;color:#713f12;font-size:18px;font-weight:800;">黄球</div>
              </div>
            </div>""",
        ),
        required_keywords=(
            ("蓝积木", "蓝色积木"),
            ("红积木", "上面", "上方", "叠"),
            ("黄球", "黄色球"),
            ("收纳框", "框里", "框内", "框中"),
        ),
    ),
    VisionCase(
        case_id="ui_post_action_verify",
        category="桌面UI断言与纠偏",
        prompt="刚才点击了提交表单，请根据界面证据判断提交是否成功？为什么失败？下一步应该先修复哪一项？",
        html_frames=(
            """<div style="width:640px;height:420px;background:#0f172a;padding:28px;font-family:'Noto Sans CJK SC',sans-serif;box-sizing:border-box;color:#f8fafc;">
              <div style="font-size:24px;font-weight:800;margin-bottom:16px;">家庭 Wi-Fi 绑定设置</div>
              <div style="background:#1e293b;padding:18px;border-radius:14px;border:1px solid #334155;">
                <div style="margin-bottom:12px;font-size:18px;">设备名称：<span style="color:#4ade80;">客厅小树音箱 ✓</span></div>
                <div style="margin-bottom:12px;font-size:18px;">房间编号：<span style="color:#f87171;border:2px solid #ef4444;padding:2px 8px;border-radius:6px;">未填写（必填）</span></div>
                <div style="margin-top:16px;background:#450a0a;border:1.5px solid #ef4444;color:#fecaca;padding:12px;border-radius:10px;font-size:17px;font-weight:700;">
                  ❌ 提交失败：请先填写“房间编号”后再保存。
                </div>
                <div style="margin-top:18px;display:flex;gap:12px;">
                  <div style="background:#475569;color:#94a3b8;padding:10px 22px;border-radius:10px;font-size:18px;font-weight:700;">保存设置（已禁用）</div>
                  <div style="background:#334155;color:#e2e8f0;padding:10px 22px;border-radius:10px;font-size:18px;">取消</div>
                </div>
              </div>
            </div>""",
        ),
        required_keywords=(
            ("失败", "未成功", "没有成功", "没成功"),
            ("房间编号",),
        ),
    ),
    VisionCase(
        case_id="skewed_shadow_homework",
        category="斜拍暗影作业纸",
        prompt="这张斜拍且带阴影的作业纸上写着哪两道乘法算式？分别等于多少？",
        html_frames=(
            """<div style="width:640px;height:420px;background:#334155;display:flex;align-items:center;justify-content:center;font-family:'Noto Sans CJK SC',sans-serif;position:relative;overflow:hidden;">
              <div style="width:450px;height:280px;background:#fffef8;border:2px solid #cbd5e1;border-radius:4px;padding:30px 36px;box-sizing:border-box;transform:rotate(-8deg) skewX(-6deg);box-shadow:0 16px 32px rgba(0,0,0,0.45);position:relative;">
                <div style="font-size:24px;font-weight:800;color:#1e293b;margin-bottom:22px;">二年级乘法练习</div>
                <div style="font-size:28px;font-weight:700;color:#0f172a;margin-bottom:18px;">① 7 × 8 = 56</div>
                <div style="font-size:28px;font-weight:700;color:#0f172a;">② 9 × 6 = 54</div>
                <div style="position:absolute;inset:0;background:linear-gradient(125deg,rgba(15,23,42,0.68) 0%,rgba(15,23,42,0.48) 48%,rgba(15,23,42,0.04) 76%);pointer-events:none;"></div>
              </div>
            </div>""",
        ),
        required_keywords=(
            ("56",),
            ("54",),
        ),
    ),
    VisionCase(
        case_id="tiny_dense_ui_crop",
        category="高密小字局部放大",
        prompt="右下角那块小字监控面板太小看不清，请帮我放大细看并读出显卡温度和风扇转速分别是多少？",
        html_frames=(
            """<div style="width:640px;height:420px;background:#f8fafc;position:relative;font-family:'Noto Sans CJK SC',sans-serif;box-sizing:border-box;padding:18px;">
              <div style="font-size:18px;color:#94a3b8;margin-bottom:10px;">系统总览空白工作区（主要指标在右下角小字监控块）</div>
              <div style="position:absolute;right:20px;bottom:18px;width:230px;background:#ffffff;border:1.5px solid #334155;border-radius:8px;padding:10px 12px;color:#0f172a;line-height:1.55;">
                <div style="font-size:11px;font-weight:800;border-bottom:1px solid #cbd5e1;padding-bottom:3px;margin-bottom:4px;">MI50 实时传感器</div>
                <div style="font-size:10px;">核心频率：1520 MHz · 显存占用：13.8 GiB</div>
                <div style="font-size:10px;font-weight:700;">显卡温度：62℃ · 风扇转速：1850 RPM</div>
                <div style="font-size:10px;">功耗墙：225W · 驱动状态：Vulkan1 正常</div>
              </div>
            </div>""",
        ),
        required_keywords=(
            ("62",),
            ("1850",),
        ),
    ),
)


def render_html_to_b64_png(html_fragment: str) -> str:
    doc = (
        "<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>"
        "<style>html,body{margin:0;padding:0;overflow:hidden;}</style></head>"
        f"<body>{html_fragment}</body></html>"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as hf:
        hf.write(doc)
        html_path = Path(hf.name)
    png_path = html_path.with_suffix(".png")
    try:
        subprocess.run(
            [
                CHROME_BIN,
                "--headless=new",
                "--no-sandbox",
                "--disable-gpu",
                "--hide-scrollbars",
                "--window-size=640,420",
                f"--screenshot={png_path}",
                html_path.as_uri(),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return base64.b64encode(png_path.read_bytes()).decode("ascii")
    finally:
        html_path.unlink(missing_ok=True)
        png_path.unlink(missing_ok=True)


def score_answer(answer: str, required_groups: tuple[tuple[str, ...], ...]) -> tuple[bool, list[str]]:
    missing: list[str] = []
    for group in required_groups:
        if not any(kw in answer for kw in group):
            missing.append("/".join(group))
    return (len(missing) == 0), missing


def run_eval(
    endpoint: str,
    model: str,
    max_tokens: int,
    timeout_s: float,
    *,
    no_think: bool = False,
    with_lenses: bool = False,
    record_rsi_db: str = "",
) -> dict[str, Any]:
    url = endpoint.rstrip("/") + "/chat/completions"
    results: list[dict[str, Any]] = []
    passed = 0

    store = None
    if with_lenses or record_rsi_db:
        repo_root = str(Path(__file__).resolve().parent.parent)
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from server.vision import VisionFrame
        from server.vision_lenses import apply_vision_lenses
        if record_rsi_db:
            from server.household_store import HouseholdStore
            store = HouseholdStore(Path(record_rsi_db))
    else:
        VisionFrame = None
        apply_vision_lenses = None

    for case in CASES:
        raw_b64_frames: list[str] = []
        vframes = []
        for idx, frag in enumerate(case.html_frames):
            b64 = render_html_to_b64_png(frag)
            raw_b64_frames.append(b64)
            if VisionFrame is not None:
                vframes.append(
                    VisionFrame(
                        b64=b64,
                        mime_type="image/png",
                        tag=f"frame_{idx + 1}",
                    )
                )

        lens_report = None
        prompt_text = case.prompt
        effective_no_think = no_think
        send_frames_b64: list[tuple[str, str]] = [("image/png", b) for b in raw_b64_frames]
        if with_lenses and apply_vision_lenses is not None:
            stats_rows = store.list_vision_lens_stats() if store is not None else []
            lens_report = apply_vision_lenses(case.prompt, vframes, stats_rows=stats_rows)
            if lens_report.prompt_augmentation:
                prompt_text = f"{case.prompt}\n\n{lens_report.prompt_augmentation}"
            if lens_report.enhanced_frames:
                send_frames_b64 = [(f.mime_type, f.b64) for f in lens_report.enhanced_frames]
            effective_no_think = not lens_report.enable_thinking

        content: list[dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}
            for mime, b64 in send_frames_b64
        ]
        content.append({"type": "text", "text": prompt_text})

        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": "你是精准可靠的视觉与空间助手，请用简洁清晰的中文直接回答。"},
                {"role": "user", "content": content},
            ],
            "max_tokens": max_tokens,
            "temperature": 0.1,
        }
        if effective_no_think:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        error = ""
        answer = ""
        usage: dict[str, Any] = {}
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            answer = str(((body.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
            usage = body.get("usage") or {}
        except Exception as exc:
            error = str(exc)
        elapsed_s = round(time.perf_counter() - t0, 2)
        total_ms = int(round(elapsed_s * 1000)) + (lens_report.preprocess_ms if lens_report is not None else 0)
        ok, missing = (False, ["error"]) if error else score_answer(answer, case.required_keywords)
        if ok:
            passed += 1
        if store is not None and lens_report is not None:
            store.record_vision_lens_outcome(
                scene_type=lens_report.scene_type,
                lens_combo=lens_report.lens_combo_key,
                success=ok,
                elapsed_ms=total_ms,
            )
        rec = {
            "case_id": case.case_id,
            "category": case.category,
            "frames": len(case.html_frames),
            "passed": ok,
            "missing": missing,
            "elapsed_s": elapsed_s,
            "preprocess_ms": lens_report.preprocess_ms if lens_report is not None else 0,
            "vision_scene": lens_report.scene_type if lens_report is not None else "",
            "vision_lenses": list(lens_report.lenses) if lens_report is not None else [],
            "vision_lens_badge": lens_report.lens_badge if lens_report is not None else "",
            "enable_thinking": not effective_no_think,
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "answer": answer[:220],
            "error": error,
        }
        results.append(rec)
        status = "PASS" if ok else "FAIL"
        lens_tag = f" | lenses={lens_report.lens_badge} ({lens_report.preprocess_ms}ms)" if lens_report is not None else ""
        print(f"[{status}] {case.case_id} ({case.category}, {len(case.html_frames)}f) {elapsed_s}s{lens_tag} | missing={missing}")
        print(f"       -> {answer[:140].replace(chr(10), ' ')}")

    summary = {
        "endpoint": endpoint,
        "model": model,
        "with_lenses": with_lenses,
        "passed": passed,
        "total": len(CASES),
        "pass_rate": round(passed / max(1, len(CASES)), 4),
        "avg_elapsed_s": round(sum(r["elapsed_s"] for r in results) / max(1, len(results)), 2),
        "results": results,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local embodied vision & spatial A/B benchmark")
    parser.add_argument("--endpoint", default="http://127.0.0.1:18082/v1")
    parser.add_argument("--model", default="qwen4")
    parser.add_argument("--max-tokens", type=int, default=220)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--no-think", action="store_true")
    parser.add_argument("--with-lenses", action="store_true", help="Enable CPU vision lenses + RSI policy")
    parser.add_argument("--record-rsi-db", default="", help="Optional SQLite DB path to record objective RSI outcomes")
    parser.add_argument("--out-json", default="")
    args = parser.parse_args()

    summary = run_eval(
        args.endpoint,
        args.model,
        args.max_tokens,
        args.timeout,
        no_think=args.no_think,
        with_lenses=args.with_lenses,
        record_rsi_db=args.record_rsi_db,
    )
    print(f"\nSUMMARY: {summary['passed']}/{summary['total']} ({summary['pass_rate']*100:.1f}%), avg={summary['avg_elapsed_s']}s")
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved report -> {args.out_json}")


if __name__ == "__main__":
    main()
