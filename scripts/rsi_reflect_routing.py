#!/usr/bin/env python3
"""Read-only offline RSI reflection & 2B policy-router LoRA dataset draft generator.

Reads `routing_logs` from `household.db`, summarizes routing quality / outcome feedback
(parent labels + implicit child interruptions + latency), exports a clean JSONL SFT/LoRA
draft, and optionally invokes an isolated read-only `codex exec` teacher (`gpt-6.3-astra`)
to critique flagged/slow/interrupted turns.

CONSTITUTIONAL CORE RULE:
  This script is strictly READ-ONLY with respect to code, prompts, safety rules, and DB.
  It only writes proposal artifacts under the chosen output directory for human review.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from server.config import SETTINGS
from server.household_store import HouseholdStore
from server.router import build_codex_exec_command, prepare_isolated_codex_home

DEFAULT_OUT_DIR = SETTINGS.runtime_dir / "probes" / "rsi_reflection"


def select_flagged_logs(logs: list[dict[str, Any]], *, slow_ms: int = 8000, limit: int = 25) -> list[dict[str, Any]]:
    """Prioritize parent-labeled, interrupted, guardrail-overridden, or slow turns for teacher review."""
    flagged: list[dict[str, Any]] = []
    for row in logs:
        total_ms = int(row.get("fast_elapsed_ms", 0)) + int(row.get("deep_elapsed_ms", 0))
        is_flagged = bool(
            row.get("feedback_label") in ("wrong_tier", "too_slow", "bad_reply")
            or row.get("interrupted")
            or row.get("guardrail_reason")
            or total_ms >= slow_ms
        )
        if is_flagged:
            flagged.append(row)
    return flagged[:limit]


def build_sft_draft_rows(logs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build baseline SFT/LoRA draft rows from positively confirmed turns (feedback_label == 'good')."""
    rows: list[dict[str, Any]] = []
    for item in logs:
        if item.get("feedback_label") != "good":
            continue
        tier = str(item.get("proposed_tier") or "fast_2b")
        route = "local" if tier == "fast_2b" else "cloud"
        rows.append(
            {
                "source_log_id": item["id"],
                "member_role": item.get("member_role", "child"),
                "input": item.get("user_text", ""),
                "target_json": {
                    "route": route,
                    "tier": tier,
                    "handoff_brief": item.get("handoff_brief", ""),
                },
                "verified_by": "parent_feedback_good",
            }
        )
    return rows


def compute_metrics(logs: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(logs)
    interrupted = sum(1 for r in logs if r.get("interrupted"))
    totals_ms = [int(r.get("fast_elapsed_ms", 0)) + int(r.get("deep_elapsed_ms", 0)) for r in logs]
    by_label: dict[str, int] = {}
    by_tier: dict[str, int] = {}
    by_backend: dict[str, int] = {}
    for r in logs:
        lbl = str(r.get("feedback_label") or "")
        if lbl:
            by_label[lbl] = by_label.get(lbl, 0) + 1
        t = str(r.get("proposed_tier") or "fast_2b")
        by_tier[t] = by_tier.get(t, 0) + 1
        b = str(r.get("resolved_backend") or "fast_2b")
        by_backend[b] = by_backend.get(b, 0) + 1
    p50 = int(statistics.median(totals_ms)) if totals_ms else 0
    p90 = int(sorted(totals_ms)[int(0.9 * (len(totals_ms) - 1))]) if totals_ms else 0
    return {
        "total_logs": total,
        "interrupted": interrupted,
        "interrupt_rate_pct": round(100.0 * interrupted / total, 1) if total else 0.0,
        "p50_total_ms": p50,
        "p90_total_ms": p90,
        "labels": by_label,
        "proposed_tiers": by_tier,
        "resolved_backends": by_backend,
    }


def run_codex_teacher_reflection(
    flagged: list[dict[str, Any]],
    *,
    model: str = "gpt-6.3-astra",
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Ask isolated read-only Codex teacher to propose ideal tiers, handoff_briefs, and eval cases."""
    compact_samples = [
        {
            "id": r["id"],
            "role": r["member_role"],
            "user_text": r["user_text"],
            "proposed_tier": r["proposed_tier"],
            "resolved_backend": r["resolved_backend"],
            "handoff_brief": r["handoff_brief"],
            "fast_ms": r["fast_elapsed_ms"],
            "deep_ms": r["deep_elapsed_ms"],
            "interrupted": r["interrupted"],
            "feedback_label": r["feedback_label"],
            "feedback_note": r["feedback_note"],
        }
        for r in flagged
    ]
    prompt = (
        "你是家庭陪伴机器人“小树”的离线 RSI 路由反思教师（严格只读，不修改任何安全红线或家长门控）。\n"
        "请复盘以下被标记、被打断或偏慢的路由样本，并严格输出一个 JSON 对象：\n"
        "{\n"
        '  "summary": "2-3句整体路由问题诊断",\n'
        '  "lora_samples": [\n'
        '    {"source_log_id": 1, "input": "原句", "ideal_tier": "fast_2b|local_qwen4|cloud_fast|cloud_flagship", "ideal_handoff_brief": "精炼摘要(fast_2b留空)", "reason": "简短理由"}\n'
        "  ],\n"
        '  "new_eval_cases": [\n'
        '    {"prompt": "新回归测试句", "expected_tier": "fast_2b|local_qwen4|cloud_fast|cloud_flagship", "why": "覆盖的薄弱点"}\n'
        "  ]\n"
        "}\n\n"
        "待复盘样本 JSON：\n"
        + json.dumps(compact_samples, ensure_ascii=False, indent=2)
    )

    isolated_home = prepare_isolated_codex_home(enable_family_mcp=False)
    env = dict(os.environ)
    env["HOME"] = str(isolated_home)
    env["CODEX_HOME"] = str(isolated_home)
    work_dir = SETTINGS.runtime_dir / "cache" / "codex_scratch"
    work_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w+", suffix=".txt", prefix="rsi_reflect_", dir=work_dir, delete=False) as tf:
        out_path = Path(tf.name)
    try:
        cmd = build_codex_exec_command(
            out_file=out_path,
            codex_bin=SETTINGS.codex_bin,
            model=model,
            reasoning_effort="low",
        )
        proc = subprocess.run(
            cmd,
            input=prompt.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(work_dir),
            env=env,
            timeout=timeout_s,
            check=False,
        )
        raw = out_path.read_text(encoding="utf-8").strip() if out_path.exists() else ""
        return {
            "ok": proc.returncode == 0 and bool(raw),
            "model": model,
            "returncode": proc.returncode,
            "raw_output": raw,
            "stderr_tail": proc.stderr.decode("utf-8", errors="replace")[-300:],
        }
    finally:
        out_path.unlink(missing_ok=True)


def run_reflection(
    *,
    db_path: Path,
    out_dir: Path,
    limit: int = 200,
    teacher: str = "none",
    model: str = "gpt-6.3-astra",
) -> dict[str, Any]:
    store = HouseholdStore(db_path)
    logs = store.list_routing_logs(limit=limit)
    metrics = compute_metrics(logs)
    flagged = select_flagged_logs(logs)
    sft_rows = build_sft_draft_rows(logs)

    out_dir.mkdir(parents=True, exist_ok=True)
    sft_path = out_dir / "sft_draft.jsonl"
    with sft_path.open("w", encoding="utf-8") as fh:
        for row in sft_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    teacher_result: dict[str, Any] | None = None
    if teacher == "codex" and flagged:
        teacher_result = run_codex_teacher_reflection(flagged, model=model)

    report = {
        "generated_at": int(time.time()),
        "db_path": str(db_path),
        "metrics": metrics,
        "flagged_count": len(flagged),
        "sft_draft_count": len(sft_rows),
        "sft_draft_path": str(sft_path),
        "flagged_preview": [
            {
                "id": r["id"],
                "user_text": r["user_text"][:80],
                "proposed_tier": r["proposed_tier"],
                "resolved_backend": r["resolved_backend"],
                "feedback_label": r["feedback_label"],
                "interrupted": r["interrupted"],
            }
            for r in flagged[:10]
        ],
        "teacher_reflection": teacher_result,
    }
    report_path = out_dir / "reflection_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only RSI routing reflection & LoRA draft exporter")
    parser.add_argument("--db", type=Path, default=SETTINGS.household_db_path, help="Path to household.db")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for proposal artifacts")
    parser.add_argument("--limit", type=int, default=200, help="Max recent routing_logs to inspect")
    parser.add_argument("--teacher", choices=("none", "codex"), default="none", help="Optional read-only teacher critique")
    parser.add_argument("--model", type=str, default=SETTINGS.codex_model or "gpt-6.3-astra", help="Codex teacher model")
    args = parser.parse_args()

    res = run_reflection(
        db_path=args.db,
        out_dir=args.out_dir,
        limit=args.limit,
        teacher=args.teacher,
        model=args.model,
    )
    print(json.dumps(res["metrics"], ensure_ascii=False))
    print(f"flagged={res['flagged_count']} sft_draft={res['sft_draft_count']} report={args.out_dir / 'reflection_report.json'}")


if __name__ == "__main__":
    main()
