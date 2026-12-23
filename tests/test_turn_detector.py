"""W2 Smart Turn endpointing: features, model wrapper, fallback and controller policy.

Model-backed checks skip when the weights are not on disk, so the suite stays
green on a machine without the runtime models directory.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from server import turn_detector as td

SR = td.SAMPLE_RATE


def _tone(seconds: float, amp: float = 0.3, freq: float = 220.0) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SR), dtype=np.float32)


class ScriptedModel:
    """Returns a fixed sequence of probabilities, one per call."""

    def __init__(self, probabilities: list[float]) -> None:
        self._values = list(probabilities)
        self.calls = 0

    def predict_probability(self, audio: np.ndarray) -> float:
        self.calls += 1
        value = self._values.pop(0) if len(self._values) > 1 else self._values[0]
        return value


class RaisingModel:
    def predict_probability(self, audio: np.ndarray) -> float:
        raise td.TurnModelError("boom")


class StubSession:
    """Mimics the parts of onnxruntime.InferenceSession that the wrapper uses."""

    class _Input:
        name = "input_features"

    def __init__(self, output: float | list[float]) -> None:
        self._output = output
        self.seen_shapes: list[tuple[int, ...]] = []

    def get_inputs(self) -> list[_Input]:
        return [self._Input()]

    def run(self, _names, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        feats = feeds["input_features"]
        self.seen_shapes.append(tuple(feats.shape))
        return [np.array([[self._output]], dtype=np.float32)]


def _feed_all(ctrl: td.AdaptiveTurnController, audio: np.ndarray, frame_ms: int = 30) -> list[td.TurnEvent]:
    step = SR * frame_ms // 1000
    events: list[td.TurnEvent] = []
    for start in range(0, audio.size, step):
        events.extend(ctrl.feed(audio[start : start + step]))
    return events


def _completions(events: list[td.TurnEvent]) -> list[td.TurnEvent]:
    return [e for e in events if e.kind == "turn_complete"]


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seconds", [0.0, 0.5, 8.0, 12.0])
def test_log_mel_shape_and_dtype_for_any_length(seconds: float) -> None:
    audio = _tone(seconds) if seconds else np.zeros(0, dtype=np.float32)
    feats = td.log_mel_features(audio)
    assert feats.shape == (td.N_MELS, td.N_FRAMES)
    assert feats.dtype == np.float32
    assert np.isfinite(feats).all()


def test_log_mel_is_bounded_to_eight_decibel_range() -> None:
    feats = td.log_mel_features(_tone(3.0))
    assert float(feats.max() - feats.min()) <= 2.0 + 1e-5


def test_last_window_keeps_the_most_recent_eight_seconds() -> None:
    audio = np.concatenate([np.full(SR * 4, 0.9, np.float32), np.full(SR * 8, 0.1, np.float32)])
    window = td.last_window(audio)
    assert window.size == td.WINDOW_SAMPLES
    assert np.allclose(window, 0.1)


def test_last_window_left_pads_short_audio_so_speech_ends_the_window() -> None:
    window = td.last_window(np.full(SR, 0.5, np.float32))
    assert window.size == td.WINDOW_SAMPLES
    assert np.all(window[: td.WINDOW_SAMPLES - SR] == 0.0)
    assert np.allclose(window[-SR:], 0.5)


def test_sanitize_defends_against_nan_inf_and_out_of_range() -> None:
    dirty = np.array([np.nan, np.inf, -np.inf, 3.0, -3.0, 0.2], dtype=np.float32)
    clean = td.sanitize_frame(dirty)
    assert clean.dtype == np.float32
    assert np.isfinite(clean).all()
    assert clean.min() >= -1.0 and clean.max() <= 1.0


def test_sanitize_rejects_multichannel_shapes() -> None:
    with pytest.raises(ValueError):
        td.sanitize_frame(np.zeros((160, 2), dtype=np.float32))


def test_empty_and_nan_audio_still_produce_valid_features() -> None:
    assert td.log_mel_features(np.zeros(0, np.float32)).shape == (80, 800)
    assert np.isfinite(td.log_mel_features(np.full(1600, np.nan, np.float32))).all()


# ---------------------------------------------------------------------------
# Model wrapper and fallback
# ---------------------------------------------------------------------------


def test_stub_session_branch_returns_probability_and_feeds_fixed_shape() -> None:
    session = StubSession(0.87)
    detector = td.SmartTurnOnnxDetector.from_session(session)
    assert detector.predict_probability(_tone(1.0)) == pytest.approx(0.87)
    assert session.seen_shapes[-1] == (1, td.N_MELS, td.N_FRAMES)


def test_stub_session_accepts_float_noise_and_rejects_bad_outputs() -> None:
    detector = td.SmartTurnOnnxDetector.from_session(StubSession(1.0 + 1e-6))
    assert detector.predict_probability(_tone(0.5)) == 1.0
    drifted = td.SmartTurnOnnxDetector.from_session(StubSession(0.9))
    drifted._session._output = 1.7  # graph stops emitting probabilities after load
    with pytest.raises(td.TurnModelError):
        drifted.predict_probability(_tone(0.5))


def test_non_finite_probe_maps_to_unavailable() -> None:
    with pytest.raises(td.TurnModelUnavailable) as info:
        td.SmartTurnOnnxDetector.from_session(StubSession(float("nan")))
    assert info.value.reason == "probe_failed"


def test_out_of_range_graph_fails_self_check() -> None:
    with pytest.raises(td.TurnModelUnavailable) as info:
        td.SmartTurnOnnxDetector.from_session(StubSession(4.2))
    assert info.value.reason == "output_out_of_range"


def test_missing_weights_report_missing_reason(tmp_path: Path) -> None:
    with pytest.raises(td.TurnModelUnavailable) as info:
        td.SmartTurnOnnxDetector(tmp_path / "absent.onnx")
    assert info.value.reason == "missing"


def test_sha_mismatch_is_rejected_before_loading(tmp_path: Path) -> None:
    fake = tmp_path / "smart-turn.onnx"
    fake.write_bytes(b"not the real model")
    with pytest.raises(td.TurnModelUnavailable) as info:
        td.SmartTurnOnnxDetector(fake)
    assert info.value.reason == "sha256_mismatch"


def test_default_mode_is_vad_and_never_touches_the_model() -> None:
    assert td.build_turn_detector({}) == (None, "vad")
    assert td.build_turn_detector({td.TURN_MODE_ENV: "vad"}) == (None, "vad")


def test_requested_smart_turn_without_weights_degrades_to_vad(tmp_path: Path) -> None:
    env = {td.TURN_MODE_ENV: "smart_turn", td.TURN_MODEL_ENV: str(tmp_path / "none.onnx")}
    model, status = td.build_turn_detector(env)
    assert model is None
    assert status == "vad_fallback:missing"


def test_sha256_helper_matches_hashlib(tmp_path: Path) -> None:
    import hashlib

    data = os.urandom(3_000_000)
    path = tmp_path / "blob.bin"
    path.write_bytes(data)
    assert td.sha256_file(path) == hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# Profiles
# ---------------------------------------------------------------------------


def test_profile_rejects_max_wait_shorter_than_min_silence() -> None:
    with pytest.raises(ValueError):
        td.TurnProfile("bad", min_silence_ms=500, max_wait_ms=100)


def test_profiles_give_slower_users_more_room() -> None:
    std, child, elder = td.PROFILES["standard"], td.PROFILES["child_relaxed"], td.PROFILES["elder_slow"]
    assert child.max_wait_ms > std.max_wait_ms
    assert elder.max_wait_ms > child.max_wait_ms
    assert elder.min_silence_ms >= std.min_silence_ms


# ---------------------------------------------------------------------------
# Controller policy
# ---------------------------------------------------------------------------


def test_complete_turn_ends_at_min_silence_without_waiting_for_max() -> None:
    profile = td.TurnProfile("t", min_silence_ms=200, max_wait_ms=1500)
    model = ScriptedModel([0.95])
    ctrl = td.AdaptiveTurnController(profile=profile, detector=model)
    events = _feed_all(ctrl, np.concatenate([_tone(1.0), _silence(3.0)]))
    done = _completions(events)
    assert len(done) == 1
    assert done[0].reason == "smart_turn_complete"
    assert done[0].probability == pytest.approx(0.95)
    assert model.calls == 1
    assert done[0].audio is not None
    assert SR * 1.0 <= done[0].audio.size <= SR * 1.3  # 1 s speech + ~200 ms endpoint silence


def test_incomplete_turn_waits_then_forces_end_at_max_wait() -> None:
    profile = td.TurnProfile("t", min_silence_ms=200, max_wait_ms=1000)
    model = ScriptedModel([0.1])
    ctrl = td.AdaptiveTurnController(profile=profile, detector=model)
    events = _feed_all(ctrl, np.concatenate([_tone(1.0), _silence(2.0)]))
    done = _completions(events)
    assert len(done) == 1
    assert done[0].reason == "max_wait"
    assert done[0].probability == pytest.approx(0.1)
    assert model.calls == 1


def test_resumed_speech_cancels_the_pending_endpoint() -> None:
    profile = td.TurnProfile("t", min_silence_ms=200, max_wait_ms=2000)
    model = ScriptedModel([0.1, 0.95])
    ctrl = td.AdaptiveTurnController(profile=profile, detector=model)
    audio = np.concatenate([_tone(1.0), _silence(0.4), _tone(0.8), _silence(0.5)])
    done = _completions(_feed_all(ctrl, audio))
    assert len(done) == 1
    assert done[0].reason == "smart_turn_complete"
    assert model.calls == 2  # consulted once per pause, not once per frame
    assert done[0].audio is not None
    assert done[0].audio.size >= SR * 2.2  # both phrases kept in one turn


def test_very_short_blip_is_discarded_not_sent_to_the_model() -> None:
    profile = td.TurnProfile("t", min_silence_ms=200, max_wait_ms=1500, min_utterance_ms=300)
    model = ScriptedModel([0.99])
    ctrl = td.AdaptiveTurnController(profile=profile, detector=model)
    events = _feed_all(ctrl, np.concatenate([_tone(0.1), _silence(1.0)]))
    assert [e.kind for e in events if e.kind != "speech_start"] == ["turn_discarded"]
    assert model.calls == 0


def test_detector_exception_falls_back_to_ending_on_silence() -> None:
    profile = td.TurnProfile("t", min_silence_ms=200, max_wait_ms=1500)
    ctrl = td.AdaptiveTurnController(profile=profile, detector=RaisingModel())
    done = _completions(_feed_all(ctrl, np.concatenate([_tone(1.0), _silence(1.0)])))
    assert len(done) == 1
    assert done[0].reason == "detector_error"
    assert done[0].probability is None


def test_no_detector_means_plain_vad_endpointing() -> None:
    profile = td.TurnProfile("t", min_silence_ms=200, max_wait_ms=1500)
    ctrl = td.AdaptiveTurnController(profile=profile, detector=None)
    done = _completions(_feed_all(ctrl, np.concatenate([_tone(1.0), _silence(1.0)])))
    assert len(done) == 1
    assert done[0].reason == "vad_only"


def test_max_utterance_forces_completion_during_continuous_speech() -> None:
    profile = td.TurnProfile("t", min_silence_ms=200, max_wait_ms=1500)
    ctrl = td.AdaptiveTurnController(profile=profile, detector=None, max_utterance_s=2.0)
    done = _completions(_feed_all(ctrl, _tone(3.0)))
    assert len(done) == 1
    assert done[0].reason == "max_utterance"


def test_explicit_is_speech_flag_overrides_energy_gate() -> None:
    profile = td.TurnProfile("t", min_silence_ms=200, max_wait_ms=1500)
    ctrl = td.AdaptiveTurnController(profile=profile, detector=None)
    frame = np.full(480, 0.001, np.float32)  # quiet but declared speech by upstream VAD
    events = []
    for _ in range(40):
        events.extend(ctrl.feed(frame, is_speech=True))
    assert [e.kind for e in events] == ["speech_start"]


def test_controller_rejects_non_16k_audio() -> None:
    with pytest.raises(ValueError):
        td.AdaptiveTurnController(sample_rate=48_000)


def test_controller_tolerates_nan_frames_mid_utterance() -> None:
    profile = td.TurnProfile("t", min_silence_ms=200, max_wait_ms=1500)
    ctrl = td.AdaptiveTurnController(profile=profile, detector=None)
    noisy = _tone(0.5).copy()
    noisy[::97] = np.nan
    done = _completions(_feed_all(ctrl, np.concatenate([noisy, _silence(1.0)])))
    assert len(done) == 1 and np.isfinite(done[0].audio).all()


# ---------------------------------------------------------------------------
# Real model (skipped when weights are absent)
# ---------------------------------------------------------------------------

_REAL_MODEL = Path(os.environ.get(td.TURN_MODEL_ENV, str(td.DEFAULT_MODEL_PATH)))


@pytest.mark.skipif(not _REAL_MODEL.is_file(), reason="Smart Turn weights not installed")
def test_real_model_outputs_probability_in_unit_interval() -> None:
    detector = td.SmartTurnOnnxDetector(_REAL_MODEL)
    for audio in (_silence(1.0), _tone(2.0), np.zeros(0, np.float32)):
        prob = detector.predict_probability(audio)
        assert 0.0 <= prob <= 1.0
