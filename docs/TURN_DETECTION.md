# Turn detection (Smart Turn, W2)

Status: **implemented and tested, not enabled by default.** The voice pipeline
still uses VAD-only endpointing. Enabling Smart Turn is gated on a labelled
recording set and the W-INT integration step (see "Open risks").

## What it does

Plain VAD ends a turn after a fixed silence. That cuts children and elders off
mid-thought. Smart Turn reads the last 8 seconds of audio and returns the
probability that the speaker has finished. The controller combines that
probability with timing rules:

- The model is consulted once per pause, after `min_silence_ms` of silence.
- If the probability is at or above `complete_threshold` (0.5), the turn ends.
- If not, the controller waits. Resumed speech cancels the pending endpoint.
- If the pause reaches `max_wait_ms`, the turn is force-ended. This is the
  `stop_secs` fallback from pipecat.
- If the model is missing, fails its checks, or raises at runtime, endpointing
  degrades to VAD-only behaviour. It never raises into the voice loop.

## Files

| Path | Role |
| --- | --- |
| `server/turn_detector.py` | numpy log-mel front-end, `SmartTurnOnnxDetector`, `build_turn_detector`, `TurnProfile` / `PROFILES`, `AdaptiveTurnController` |
| `tests/test_turn_detector.py` | 32 tests: features, model wrapper, fallback, controller policy; real-model check runs only when weights exist |
| `scripts/bench_turn_detector.py` | CPU latency, RSS delta, endpoint smoke check, transformers parity |

`server/app.py`, `server/asr.py`, `web/*`, and `server/config.py` are untouched.

## Configuration

| Env var | Default | Meaning |
| --- | --- | --- |
| `XIAOSHU_TURN_DETECTOR` | `vad` | `smart_turn` opts in. Anything else keeps VAD-only. |
| `XIAOSHU_TURN_MODEL` | `/4TNVMe3/xiaoshu-companion-runtime/models/turn-v1/smart-turn-v3.2-cpu.onnx` | Weights path. Not in git. |

Profiles (starting values, to be tuned on household audio):

| Profile | `min_silence_ms` | `max_wait_ms` | Use |
| --- | --- | --- | --- |
| `standard` | 200 | 1500 | adults |
| `child_relaxed` | 300 | 2500 | children, who pause mid-thought |
| `elder_slow` | 400 | 3000 | elders |

## Model

- File: `smart-turn-v3.2-cpu.onnx` (pipecat-ai Smart Turn v3.2, CPU export).
- License: BSD-2-Clause. The weights are not committed.
- SHA-256 pinned in code: `2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f`.
  A mismatch is rejected before the session loads.
- Input `input_features`: float32 `(1, 80, 800)`, Whisper-style log-mel of the
  last 8 s at 16 kHz.
- Output `logits`: float32 `(1, 1)`. The values fall in [0, 1] and are used
  directly as P(complete). A load-time self-check and a runtime range check
  both enforce this. An out-of-range value raises, so the controller falls back
  instead of acting on a changed output.

## Front-end

The log-mel path is numpy-only, so it needs no transformers or torch. It
matches `transformers.WhisperFeatureExtractor(do_normalize=True)` with max
absolute difference 1.8e-7 on random input (checked with the bench script's
parity function in a scratch venv that has transformers installed).

Note: transformers defaults to `do_normalize=False`. Smart Turn's reference
features are zero-mean / unit-variance normalised first, so the normalisation
must be on.

## Measured (CPU, 1 thread, 8 clips from `bench_20261223/asr_clips`)

Raw results are in `/4TNVMe3/xiaoshu-companion-runtime/bench_20261223/turn_w2_bench.json`.

- Latency per decision: P50 225 ms, P95 248 ms. This runs once per pause,
  not per frame.
- RSS delta after load: about 74 MB.
- Endpoint smoke check (heuristic labels): 7 of 8 clean endings score at or
  above 0.5. 7 of 8 mid-sentence cuts (55% of the clip) also score at or above
  0.5. A tail-type diagnostic showed the zero-silence versus noise-silence
  choice does not explain this.

## Open risks

1. **Discrimination is not proven on our speech.** On the smoke set the model
   calls most mid-sentence cuts "complete". If the labels hold, a 0.5 threshold
   would end turns early, which is the failure Smart Turn is meant to prevent.
   The `max_wait_ms` fallback limits the damage but does not fix it.
2. The smoke set is 8 clips and the cut labels are heuristic. It is not a
   metric.
3. The current bench clips are short (4 to 7 s). Real household turns are longer
   and noisier.

## Next steps (not W2's job)

1. Record a labelled set of household utterances: complete versus
   mid-thought, by profile, with real room noise.
2. Sweep `complete_threshold` and `max_wait_ms` on that set, and report
   false-cut rate per profile against the North-star target (< 5% false
   interrupts).
3. W-INT: wire `AdaptiveTurnController` behind `XIAOSHU_TURN_DETECTOR` in the
   voice pipeline, with the upstream VAD feeding `is_speech`.
