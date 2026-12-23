#!/usr/bin/env python3
"""CPU benchmark and sanity check for the Smart Turn detector (W2).

Usage:
    python scripts/bench_turn_detector.py [--clips DIR] [--model PATH] [--reps N] [--json-out PATH]

What it reports:
  * model identity: SHA-256 and the BSD-2 licence note for the weights;
  * P50 / P95 inference latency on CPU (1 thread) over real child-speech clips;
  * RSS delta from loading the model;
  * endpoint sanity: P(complete) for each clip ending cleanly versus the same
    clip cut mid-sentence. The cut label is heuristic (a 55% cut usually lands
    mid-clause), so treat the accuracy as a smoke signal, not a metric;
  * log-mel parity against transformers' WhisperFeatureExtractor when that
    package is importable (it is not in the runtime venv; run from a scratch
    venv with `pip install transformers numpy`).

Nothing here touches the MI50, the production DB, or systemd services.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import wave
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from server import turn_detector as td  # noqa: E402

DEFAULT_CLIPS = Path("/4TNVMe3/xiaoshu-companion-runtime/bench_20261223/asr_clips")
TRAILING_SILENCE_S = 0.8
MID_CUT_FRACTION = 0.55
SMART_TURN_LICENCE = "BSD-2-Clause (pipecat-ai/smart-turn-v3)"


def _rss_kb() -> int:
    with open("/proc/self/status", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    return 0


def read_wav_mono_16k(path: Path) -> np.ndarray:
    from scipy.signal import resample_poly

    with wave.open(str(path)) as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        rate = handle.getframerate()
        raw = handle.readframes(handle.getnframes())
    if width != 2:
        raise ValueError(f"{path.name}: expected 16-bit PCM, got {8 * width}-bit")
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    if rate != td.SAMPLE_RATE:
        from math import gcd

        g = gcd(rate, td.SAMPLE_RATE)
        samples = resample_poly(samples, td.SAMPLE_RATE // g, rate // g).astype(np.float32)
    return samples


def build_cases(clips_dir: Path) -> list[dict[str, object]]:
    cases: list[dict[str, object]] = []
    silence = np.zeros(int(TRAILING_SILENCE_S * td.SAMPLE_RATE), dtype=np.float32)
    for wav in sorted(clips_dir.glob("*.wav")):
        speech = read_wav_mono_16k(wav)
        cut = speech[: int(speech.size * MID_CUT_FRACTION)]
        cases.append({"id": wav.stem, "label": "complete", "audio": np.concatenate([speech, silence])})
        cases.append({"id": wav.stem, "label": "mid_cut", "audio": np.concatenate([cut, silence])})
    return cases


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(pct / 100.0 * (len(ordered) - 1))))
    return ordered[index]


def run_parity(sample: np.ndarray) -> dict[str, object] | None:
    try:
        from transformers import WhisperFeatureExtractor
    except ImportError:
        return None
    extractor = WhisperFeatureExtractor(
        feature_size=td.N_MELS,
        sampling_rate=td.SAMPLE_RATE,
        hop_length=td.HOP_LENGTH,
        chunk_length=td.WINDOW_SECONDS,
        n_fft=td.N_FFT,
    )
    window = td.last_window(sample)
    reference = extractor(window, sampling_rate=td.SAMPLE_RATE, do_normalize=True, return_tensors="np")
    ref = reference["input_features"][0]
    ours = td.log_mel_features(sample)
    return {"max_abs_diff": float(np.abs(ours - ref).max()), "shape": list(ours.shape)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clips", type=Path, default=DEFAULT_CLIPS)
    parser.add_argument("--model", type=Path, default=td.DEFAULT_MODEL_PATH)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    report: dict[str, object] = {
        "model": str(args.model),
        "model_sha256": td.sha256_file(args.model) if args.model.is_file() else None,
        "expected_sha256": td.SMART_TURN_V32_SHA256,
        "licence": SMART_TURN_LICENCE,
    }

    rss_before = _rss_kb()
    detector = td.SmartTurnOnnxDetector(args.model)
    report["rss_delta_mb_after_load"] = round((_rss_kb() - rss_before) / 1024.0, 1)

    cases = build_cases(args.clips)
    report["clips"] = len(cases) // 2

    detector.predict_probability(cases[0]["audio"])  # warm-up, excluded from timing
    latencies: list[float] = []
    rows: list[dict[str, object]] = []
    for case in cases:
        audio = case["audio"]
        probs: list[float] = []
        for _ in range(args.reps):
            start = time.perf_counter()
            prob = detector.predict_probability(audio)
            latencies.append((time.perf_counter() - start) * 1000.0)
            probs.append(prob)
        rows.append(
            {
                "id": case["id"],
                "label": case["label"],
                "duration_s": round(audio.size / td.SAMPLE_RATE, 2),
                "p_complete": round(statistics.median(probs), 4),
            }
        )

    report["latency_ms"] = {
        "p50": round(percentile(latencies, 50), 1),
        "p95": round(percentile(latencies, 95), 1),
        "samples": len(latencies),
    }
    complete_rows = [r for r in rows if r["label"] == "complete"]
    cut_rows = [r for r in rows if r["label"] == "mid_cut"]
    report["smoke"] = {
        "complete_above_threshold": sum(float(r["p_complete"]) >= td.COMPLETE_THRESHOLD for r in complete_rows),
        "complete_total": len(complete_rows),
        "mid_cut_below_threshold": sum(float(r["p_complete"]) < td.COMPLETE_THRESHOLD for r in cut_rows),
        "mid_cut_total": len(cut_rows),
        "note": "mid_cut labels are heuristic; use as a smoke signal only",
    }
    report["rows"] = rows

    parity_input = cases[0]["audio"]
    parity = run_parity(parity_input)
    report["feature_parity_vs_transformers"] = parity or "skipped (transformers not importable)"

    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
