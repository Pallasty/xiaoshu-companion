"""Household labelled dataset capture and threshold sweep for Smart Turn v3.2 calibration.

All audio stays strictly on local disk (`/4TNVMe3/xiaoshu-companion-runtime/datasets/smart_turn`).
Production turn detection remains `vad` by default until real household clips satisfy the
North-star `< 5%` false-cut gate with at least `min_per_class` samples per label.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from .asr import decode_audio_to_16k_float32, encode_float32_to_wav_bytes

DEFAULT_DATASET_DIR = Path(
    os.environ.get(
        "XIAOSHU_SMART_TURN_DATASET_DIR",
        "/4TNVMe3/xiaoshu-companion-runtime/datasets/smart_turn",
    )
)
VALID_LABELS = ("complete", "incomplete")
VALID_PROFILES = ("standard", "child_relaxed", "elder_slow")
DEFAULT_THRESHOLDS = tuple(round(0.30 + 0.05 * i, 2) for i in range(14))  # 0.30 .. 0.95


def save_labelled_sample(
    audio_bytes: bytes,
    *,
    label: str,
    profile: str = "child_relaxed",
    mime_type: str = "audio/wav",
    speaker_note: str = "",
    dataset_dir: Path = DEFAULT_DATASET_DIR,
) -> dict[str, Any]:
    """Decode and store a labelled 16 kHz mono WAV clip locally and append it to manifest.jsonl."""
    norm_label = str(label or "").strip().lower()
    norm_profile = str(profile or "child_relaxed").strip().lower()
    if norm_label not in VALID_LABELS:
        raise ValueError(f"label must be one of {VALID_LABELS}, got {label!r}")
    if norm_profile not in VALID_PROFILES:
        raise ValueError(f"profile must be one of {VALID_PROFILES}, got {profile!r}")

    samples, duration_s = decode_audio_to_16k_float32(audio_bytes, mime_type=mime_type)
    if duration_s < 0.3:
        raise ValueError(f"audio clip too short ({duration_s:.2f}s < 0.30s)")
    if duration_s > 30.0:
        raise ValueError(f"audio clip too long ({duration_s:.2f}s > 30.0s)")

    clips_dir = dataset_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    sample_id = f"{int(time.time())}_{norm_profile}_{norm_label}_{uuid.uuid4().hex[:6]}"
    rel_file = f"clips/{sample_id}.wav"
    wav_out = encode_float32_to_wav_bytes(samples.astype(np.float32), sample_rate=16000)
    (dataset_dir / rel_file).write_bytes(wav_out)

    record = {
        "id": sample_id,
        "file": rel_file,
        "label": norm_label,
        "profile": norm_profile,
        "duration_s": round(float(duration_s), 2),
        "speaker_note": str(speaker_note or "").strip()[:80],
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    manifest_path = dataset_dir / "manifest.jsonl"
    with manifest_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def load_manifest(dataset_dir: Path = DEFAULT_DATASET_DIR) -> list[dict[str, Any]]:
    manifest_path = dataset_dir / "manifest.jsonl"
    if not manifest_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if item.get("label") in VALID_LABELS and item.get("profile") in VALID_PROFILES:
            rows.append(item)
    return rows


def summarize_dataset(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    *,
    min_per_class: int = 10,
) -> dict[str, Any]:
    rows = load_manifest(dataset_dir)
    by_profile: dict[str, dict[str, Any]] = {}
    for prof in VALID_PROFILES:
        comp = sum(1 for r in rows if r["profile"] == prof and r["label"] == "complete")
        incomp = sum(1 for r in rows if r["profile"] == prof and r["label"] == "incomplete")
        by_profile[prof] = {
            "complete": comp,
            "incomplete": incomp,
            "total": comp + incomp,
            "ready_for_sweep": comp >= min_per_class and incomp >= min_per_class,
        }

    latest_sweep = None
    sweep_path = dataset_dir / "latest_sweep.json"
    if sweep_path.is_file():
        try:
            latest_sweep = json.loads(sweep_path.read_text(encoding="utf-8"))
        except Exception:
            latest_sweep = None

    return {
        "dataset_dir": str(dataset_dir),
        "total_samples": len(rows),
        "min_per_class": min_per_class,
        "by_profile": by_profile,
        "latest_sweep": latest_sweep,
    }


def _sweep_group(
    rows: list[dict[str, Any]],
    *,
    thresholds: tuple[float, ...],
    max_false_cut_rate: float,
    min_complete_recall: float,
    min_per_class: int,
) -> dict[str, Any]:
    completes = [float(r["p_complete"]) for r in rows if r["label"] == "complete"]
    incompletes = [float(r["p_complete"]) for r in rows if r["label"] == "incomplete"]
    n_comp = len(completes)
    n_incomp = len(incompletes)

    curve: list[dict[str, Any]] = []
    recommended: dict[str, Any] | None = None
    for thr in thresholds:
        false_cuts = sum(1 for p in incompletes if p >= thr)
        true_completes = sum(1 for p in completes if p >= thr)
        fc_rate = (false_cuts / n_incomp) if n_incomp else None
        recall = (true_completes / n_comp) if n_comp else None
        point = {
            "threshold": thr,
            "false_cuts": false_cuts,
            "incomplete_total": n_incomp,
            "false_cut_rate": round(fc_rate, 4) if fc_rate is not None else None,
            "true_completes": true_completes,
            "complete_total": n_comp,
            "complete_recall": round(recall, 4) if recall is not None else None,
        }
        curve.append(point)
        if (
            recommended is None
            and n_comp >= min_per_class
            and n_incomp >= min_per_class
            and fc_rate is not None
            and recall is not None
            and fc_rate <= max_false_cut_rate
            and recall >= min_complete_recall
        ):
            recommended = point

    if n_comp < min_per_class or n_incomp < min_per_class:
        status = "HOLD"
        reason = f"insufficient_samples (complete={n_comp}/{min_per_class}, incomplete={n_incomp}/{min_per_class})"
    elif recommended is None:
        status = "HOLD"
        reason = f"no_threshold_meets_false_cut_gate (<={max_false_cut_rate*100:.1f}% false_cut, >={min_complete_recall*100:.0f}% recall)"
    else:
        status = "PASS"
        reason = f"threshold={recommended['threshold']:.2f} meets gate"

    return {
        "status": status,
        "reason": reason,
        "complete_total": n_comp,
        "incomplete_total": n_incomp,
        "recommended": recommended,
        "curve": curve,
    }


def sweep_thresholds(
    scored_rows: list[dict[str, Any]],
    *,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
    max_false_cut_rate: float = 0.05,
    min_complete_recall: float = 0.80,
    min_per_class: int = 10,
) -> dict[str, Any]:
    """Evaluate Smart Turn probability cutoffs per profile against the `< 5%` false-cut gate."""
    per_profile: dict[str, Any] = {}
    for prof in VALID_PROFILES:
        subset = [r for r in scored_rows if r.get("profile") == prof]
        per_profile[prof] = _sweep_group(
            subset,
            thresholds=thresholds,
            max_false_cut_rate=max_false_cut_rate,
            min_complete_recall=min_complete_recall,
            min_per_class=min_per_class,
        )
    overall = _sweep_group(
        scored_rows,
        thresholds=thresholds,
        max_false_cut_rate=max_false_cut_rate,
        min_complete_recall=min_complete_recall,
        min_per_class=min_per_class,
    )
    return {
        "gate": {
            "max_false_cut_rate": max_false_cut_rate,
            "min_complete_recall": min_complete_recall,
            "min_per_class": min_per_class,
        },
        "overall": overall,
        "by_profile": per_profile,
    }
