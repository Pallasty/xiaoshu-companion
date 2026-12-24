#!/usr/bin/env python3
"""Privacy-safe, in-memory household pause calibration CLI for Smart Turn (3E).

Usage:
    # Directory layout: <tmp_dir>/<profile>/{complete,incomplete}/*.wav
    python scripts/calibrate_turn_detector.py --input-dir /tmp/household_pauses

    # Manifest layout (JSON array or JSONL with path, profile, label[, pause_ms])
    python scripts/calibrate_turn_detector.py --manifest /tmp/household_pauses/manifest.jsonl

Privacy guarantees:
- Temporary household audio clips are decoded strictly in memory and released
  immediately after scalar probability scoring.
- Neither raw audio nor input file paths are copied, cached, or emitted into
  the output JSON report.
- Production `XIAOSHU_TURN_DETECTOR` remains `vad` (off) unless you explicitly
  opt in after receiving `recommend_enable: true` across required profiles.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from server.turn_calibration import (  # noqa: E402
    DEFAULT_THRESHOLD_GRID,
    MAX_ALLOWED_FALSE_INTERRUPT_RATE,
    AdmissionGateConfig,
    CalibrationInputError,
    CallableScorer,
    heuristic_energy_scorer,
    iter_samples_from_directory,
    iter_samples_from_manifest,
    resolve_calibrator_detector,
    run_calibration,
)
from server.turn_detector import DEFAULT_MODEL_PATH, TurnModelUnavailable  # noqa: E402


def _parse_float_list(raw: str) -> tuple[float, ...]:
    values = [float(item.strip()) for item in raw.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("threshold list cannot be empty")
    return tuple(values)


def _parse_profile_list(raw: str) -> tuple[str, ...]:
    values = [item.strip() for item in raw.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("profiles list cannot be empty")
    return tuple(values)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--input-dir",
        type=Path,
        help="Temporary directory laid out as <dir>/<profile>/{complete,incomplete}/*.wav",
    )
    src.add_argument(
        "--manifest",
        type=Path,
        help="JSON array or JSONL manifest describing temporary clips (path, profile, label[, pause_ms])",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to smart-turn-v3.2-cpu.onnx (default: runtime models path)",
    )
    parser.add_argument(
        "--scorer",
        choices=("auto", "onnx", "energy"),
        default="auto",
        help="auto: use ONNX when weights exist else error; onnx: require ONNX; energy: pure-function dry-run scorer",
    )
    parser.add_argument(
        "--min-samples-per-label",
        type=int,
        default=20,
        help="Minimum clips required for EACH of complete and incomplete per profile (default: 20)",
    )
    parser.add_argument(
        "--max-false-interrupt-rate",
        type=float,
        default=MAX_ALLOWED_FALSE_INTERRUPT_RATE,
        help="Strict upper bound for false_interrupt_rate (must be < this value; default: 0.05)",
    )
    parser.add_argument(
        "--min-complete-recall",
        type=float,
        default=0.80,
        help="Minimum complete_recall floor to reject degenerate thresholds (default: 0.80)",
    )
    parser.add_argument(
        "--thresholds",
        type=_parse_float_list,
        default=DEFAULT_THRESHOLD_GRID,
        help="Comma-separated complete_threshold grid values in (0, 1)",
    )
    parser.add_argument(
        "--profiles",
        type=_parse_profile_list,
        default=None,
        help="Optional comma-separated required profiles (subset of child_relaxed,standard,elder_slow)",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional output path for aggregate statistics JSON (never writes raw audio)",
    )
    parser.add_argument(
        "--strict-exit",
        action="store_true",
        help="Exit with code 2 when recommend_enable is False",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        if args.scorer == "energy":
            detector, model_info = resolve_calibrator_detector(
                scorer=CallableScorer(heuristic_energy_scorer, name="heuristic_energy_dry_run")
            )
        else:
            detector, model_info = resolve_calibrator_detector(
                model_path=args.model,
                allow_energy_fallback=False,
            )
    except TurnModelUnavailable as exc:
        print(
            f"[turn-calibration] Smart Turn ONNX model unavailable ({exc.reason}): {exc}. "
            "Use --scorer energy only for weight-free dry-runs.",
            file=sys.stderr,
        )
        return 1

    gate = AdmissionGateConfig(
        min_complete_samples=args.min_samples_per_label,
        min_incomplete_samples=args.min_samples_per_label,
        max_false_interrupt_rate=args.max_false_interrupt_rate,
        min_complete_recall=args.min_complete_recall,
    )

    try:
        samples = (
            iter_samples_from_directory(args.input_dir)
            if args.input_dir is not None
            else iter_samples_from_manifest(args.manifest)
        )
        report = run_calibration(
            samples,
            detector=detector,
            model_info=model_info,
            threshold_grid=args.thresholds,
            gate=gate,
            required_profiles=args.profiles,
        )
    except CalibrationInputError as exc:
        print(f"[turn-calibration] Invalid input: {exc}", file=sys.stderr)
        return 1

    payload = report.to_json(indent=2)
    print(payload)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(payload + "\n", encoding="utf-8")

    print(
        "[turn-calibration] Privacy reminder: raw audio was scored strictly in memory and never persisted. "
        "Please delete your temporary recording directory once you have reviewed the aggregate JSON.",
        file=sys.stderr,
    )
    if args.strict_exit and not report.recommend_enable:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
