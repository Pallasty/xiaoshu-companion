#!/usr/bin/env python3
"""Ingest labelled household utterances and sweep Smart Turn v3.2 thresholds.

Examples:
  # 1. Add a real labelled WAV clip from disk:
  python scripts/eval_smart_turn_household.py \
      --add-wav /path/to/clip.wav --label incomplete --profile child_relaxed --note "思考停顿"

  # 2. Score all clips in the household dataset and sweep complete_threshold:
  python scripts/eval_smart_turn_household.py --sweep
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from server import turn_detector as td  # noqa: E402
from server.asr import decode_audio_to_16k_float32  # noqa: E402
from server.turn_calibration import (  # noqa: E402
    DEFAULT_DATASET_DIR,
    VALID_LABELS,
    VALID_PROFILES,
    load_manifest,
    save_labelled_sample,
    sweep_thresholds,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--model", type=Path, default=td.DEFAULT_MODEL_PATH)
    parser.add_argument("--add-wav", type=Path, default=None, help="Ingest a WAV/audio clip into the local dataset")
    parser.add_argument("--label", choices=VALID_LABELS, default=None)
    parser.add_argument("--profile", choices=VALID_PROFILES, default="child_relaxed")
    parser.add_argument("--note", type=str, default="")
    parser.add_argument("--sweep", action="store_true", help="Score manifest clips and sweep thresholds")
    parser.add_argument("--max-false-cut", type=float, default=0.05)
    parser.add_argument("--min-recall", type=float, default=0.80)
    parser.add_argument("--min-per-class", type=int, default=10)
    args = parser.parse_args()

    if args.add_wav is not None:
        if not args.label:
            parser.error("--label is required with --add-wav")
        rec = save_labelled_sample(
            args.add_wav.read_bytes(),
            label=args.label,
            profile=args.profile,
            speaker_note=args.note,
            dataset_dir=args.dataset_dir,
        )
        print(f"Saved sample: {rec['id']} ({rec['profile']} / {rec['label']}, {rec['duration_s']}s)")
        if not args.sweep:
            return 0

    rows = load_manifest(args.dataset_dir)
    if not rows:
        print(f"No labelled samples found in {args.dataset_dir / 'manifest.jsonl'}.")
        return 0

    detector = td.SmartTurnOnnxDetector(args.model)
    scored = []
    latencies_ms = []
    for item in rows:
        wav_path = args.dataset_dir / item["file"]
        if not wav_path.is_file():
            continue
        samples, _ = decode_audio_to_16k_float32(wav_path.read_bytes(), mime_type="audio/wav")
        t0 = time.perf_counter()
        p_complete = float(detector.predict_complete_prob(samples))
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(lat_ms)
        scored.append({**item, "p_complete": round(p_complete, 4), "infer_ms": round(lat_ms, 1)})

    report = sweep_thresholds(
        scored,
        max_false_cut_rate=args.max_false_cut,
        min_complete_recall=args.min_recall,
        min_per_class=args.min_per_class,
    )
    report["scored_count"] = len(scored)
    report["model"] = str(args.model)
    report["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    report["scored_rows"] = scored

    out_path = args.dataset_dir / "latest_sweep.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Scored {len(scored)} clips -> {out_path}")
    for prof, res in report["by_profile"].items():
        rec = res["recommended"]
        rec_s = (
            f"thr={rec['threshold']:.2f} false_cut={rec['false_cuts']}/{rec['incomplete_total']} "
            f"recall={rec['true_completes']}/{rec['complete_total']}"
            if rec
            else res["reason"]
        )
        print(f"  [{prof:14s}] {res['status']:4s} | {rec_s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
