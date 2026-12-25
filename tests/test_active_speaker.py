"""Isolated unit and real-ONNX tests for Wave 4A LR-ASD living-room active speaker module."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from server.active_speaker import (
    DEFAULT_MODEL_DIR,
    GRANTS_ADMIN_OR_L2,
    GRANTS_PERSONAL_MEMORY,
    LRASD_MODEL_SHA256,
    T1_HINT_ONLY,
    ActiveSpeakerDecision,
    ActiveSpeakerUnavailable,
    CallableActiveSpeakerScorer,
    FaceTrackCandidate,
    LivingRoomSpeakerResolver,
    LrAsdOnnxScorer,
    align_audio_visual,
    allows_t1_speaker_hint,
    extract_mfcc_13,
    grants_admin_or_l2,
    grants_personal_memory_lock,
    prepare_mouth_crop,
    verify_lrasd_model_dir,
)


def _voiced_audio(seconds: float = 0.6, freq_hz: float = 220.0) -> np.ndarray:
    t = np.arange(int(round(seconds * 16000)), dtype=np.float32) / 16000.0
    return (0.25 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def _gray_frames(n: int, value: float) -> list[np.ndarray]:
    return [np.full((112, 112), value, dtype=np.float32) for _ in range(n)]


def test_extract_mfcc_13_shape_and_finiteness() -> None:
    audio = _voiced_audio(0.5)
    mfcc = extract_mfcc_13(audio)
    assert mfcc.dtype == np.float32
    assert mfcc.ndim == 2
    assert mfcc.shape[1] == 13
    assert mfcc.shape[0] >= 48
    assert np.isfinite(mfcc).all()

    empty = extract_mfcc_13(np.zeros(0, dtype=np.float32))
    assert empty.shape == (0, 13)


def test_prepare_mouth_crop_accepts_bgr_and_box_rejects_invalid() -> None:
    frame = np.full((240, 320, 3), 120, dtype=np.uint8)
    crop = prepare_mouth_crop(frame, face_box=(60, 40, 120, 120))
    assert crop is not None
    assert crop.shape == (112, 112)
    assert crop.dtype == np.float32

    assert prepare_mouth_crop(np.zeros((2, 2, 3), dtype=np.uint8)) is None
    assert prepare_mouth_crop(frame, face_box=(10, 10, 1, 1)) is None
    assert prepare_mouth_crop(frame, face_box=(float("nan"), 0, 50, 50)) is None


def test_align_audio_visual_trims_to_4x_ratio() -> None:
    mfcc = np.zeros((35, 13), dtype=np.float32)  # floor(35 / 4) = 8 video frames
    vis = np.zeros((10, 112, 112), dtype=np.float32)
    a, v, t_steps = align_audio_visual(mfcc, vis)
    assert t_steps == 8
    assert a.shape == (32, 13)
    assert v.shape == (8, 112, 112)


def test_missing_or_corrupted_weights_fail_closed_degraded(tmp_path: Path) -> None:
    ok, _, reason = verify_lrasd_model_dir(tmp_path / "does_not_exist")
    assert ok is False
    assert reason.startswith("model_dir_missing:")

    # Missing files in existing dir
    ok, _, reason = verify_lrasd_model_dir(tmp_path)
    assert ok is False
    assert reason.startswith("model_missing:")

    # Corrupted hash on one file
    for fname in LRASD_MODEL_SHA256:
        (tmp_path / fname).write_bytes(b"corrupted-onnx-bytes")
    ok, _, reason = verify_lrasd_model_dir(tmp_path)
    assert ok is False
    assert reason.startswith("model_sha256_mismatch:")

    with pytest.raises(ActiveSpeakerUnavailable):
        LrAsdOnnxScorer(model_dir=tmp_path)

    resolver = LivingRoomSpeakerResolver(model_dir=tmp_path)
    assert resolver.ready is False
    dec = resolver.resolve(
        _voiced_audio(0.5),
        [FaceTrackCandidate(track_id="t1", frames=_gray_frames(10, 100.0), member_id="child")],
    )
    assert dec.ok is False
    assert dec.degraded is True
    assert dec.active_track_id is None
    assert dec.suggested_member_id is None
    assert allows_t1_speaker_hint(dec) is False


def test_multi_person_living_room_picks_active_speaker_and_enforces_t1_ceiling() -> None:
    # Scorer maps mean pixel brightness -> higher means active mouth motion
    scorer = CallableActiveSpeakerScorer(
        lambda _a, v: np.full((v.shape[0],), float(np.mean(v)) / 100.0 - 1.0, dtype=np.float32)
    )
    resolver = LivingRoomSpeakerResolver(scorer=scorer, active_threshold=0.2, ambiguity_margin=0.25)

    decision = resolver.resolve(
        _voiced_audio(0.6),
        [
            FaceTrackCandidate(
                track_id="face_parent",
                frames=_gray_frames(12, 80.0),  # asd = -0.2
                member_id="parent",
                liveness_passed=True,
                voiceprint_similarity=0.20,
            ),
            FaceTrackCandidate(
                track_id="face_child",
                frames=_gray_frames(12, 180.0),  # asd = +0.8
                member_id="child",
                liveness_passed=True,
                voiceprint_similarity=0.85,
            ),
        ],
    )
    assert decision.ok is True
    assert decision.degraded is False
    assert decision.active_track_id == "face_child"
    assert decision.suggested_member_id == "child"
    assert decision.reason == "active_speaker_resolved"
    assert allows_t1_speaker_hint(decision) is True

    # Hard authorization ceiling invariants
    assert GRANTS_PERSONAL_MEMORY is False
    assert GRANTS_ADMIN_OR_L2 is False
    assert T1_HINT_ONLY is True
    assert decision.grants_personal_memory is False
    assert decision.grants_admin_or_l2 is False
    assert grants_personal_memory_lock(decision) is False
    assert grants_admin_or_l2(decision) is False

    # Privacy & serialization invariants: zero raw media
    payload = decision.to_dict()
    encoded = json.dumps(payload, ensure_ascii=False)
    assert payload["authorization"] == {
        "t1_hint_only": True,
        "grants_personal_memory": False,
        "grants_admin_or_l2": False,
    }
    assert payload["privacy"] == {"raw_media_persisted": False, "in_memory_only": True}
    assert "ndarray" not in encoded


def test_liveness_failed_candidate_hard_rejected_even_with_highest_asd_score() -> None:
    scorer = CallableActiveSpeakerScorer(
        lambda _a, v: np.full((v.shape[0],), float(np.mean(v)) / 50.0, dtype=np.float32)
    )
    resolver = LivingRoomSpeakerResolver(scorer=scorer, active_threshold=0.2)

    # Replay/spoof face has brightest score (250 -> 5.0), but failed 3B MiniFASNet liveness!
    dec = resolver.resolve(
        _voiced_audio(0.6),
        [
            FaceTrackCandidate(
                track_id="spoof_replay",
                frames=_gray_frames(10, 250.0),
                member_id="parent",
                liveness_passed=False,
            ),
            FaceTrackCandidate(
                track_id="live_child",
                frames=_gray_frames(10, 60.0),  # 1.2 > 0.2
                member_id="child",
                liveness_passed=True,
            ),
        ],
    )
    assert dec.ok is True
    assert dec.active_track_id == "live_child"
    assert dec.suggested_member_id == "child"
    spoof_row = [c for c in dec.candidates if c.track_id == "spoof_replay"][0]
    assert spoof_row.rejected_reason == "liveness_failed"
    assert spoof_row.asd_score is None

    # When ALL candidates fail liveness, must fail closed to None
    all_spoof = resolver.resolve(
        _voiced_audio(0.6),
        [
            FaceTrackCandidate(
                track_id="spoof_only",
                frames=_gray_frames(10, 250.0),
                member_id="parent",
                liveness_passed=False,
            )
        ],
    )
    assert all_spoof.active_track_id is None
    assert all_spoof.suggested_member_id is None
    assert all_spoof.reason == "all_candidates_failed_liveness"
    assert allows_t1_speaker_hint(all_spoof) is False


def test_silent_audio_and_ambiguous_multi_speaker_fail_closed() -> None:
    scorer = CallableActiveSpeakerScorer(
        lambda _a, v: np.full((v.shape[0],), 1.0, dtype=np.float32)
    )
    resolver = LivingRoomSpeakerResolver(scorer=scorer, active_threshold=0.2, ambiguity_margin=0.25)

    # Silent audio counterexample
    silent_dec = resolver.resolve(
        np.zeros(16000, dtype=np.float32),
        [FaceTrackCandidate(track_id="t1", frames=_gray_frames(10, 120.0), member_id="child")],
    )
    assert silent_dec.ok is True
    assert silent_dec.active_track_id is None
    assert silent_dec.reason == "audio_silent"

    # Ambiguous close tie between two live people -> must NOT guess
    tie_dec = resolver.resolve(
        _voiced_audio(0.6),
        [
            FaceTrackCandidate(track_id="t1", frames=_gray_frames(10, 120.0), member_id="child"),
            FaceTrackCandidate(track_id="t2", frames=_gray_frames(10, 120.0), member_id="parent"),
        ],
    )
    assert tie_dec.ok is True
    assert tie_dec.active_track_id is None
    assert tie_dec.suggested_member_id is None
    assert tie_dec.reason == "ambiguous_multi_speaker"


def test_voiceprint_conflict_penalizes_and_cannot_promote_silent_face() -> None:
    # Candidate A has positive visual score (+0.5) but voiceprint conflict;
    # Candidate B has positive visual score (+0.5) and concordant voiceprint.
    scorer = CallableActiveSpeakerScorer(
        lambda _a, v: np.full((v.shape[0],), float(np.mean(v)) / 100.0 - 1.0, dtype=np.float32)
    )
    resolver = LivingRoomSpeakerResolver(scorer=scorer, active_threshold=0.3, ambiguity_margin=0.2)

    dec = resolver.resolve(
        _voiced_audio(0.6),
        [
            FaceTrackCandidate(
                track_id="conflict_face",
                frames=_gray_frames(10, 150.0),  # asd = +0.5 -> penalized below threshold
                member_id="parent",
                voiceprint_conflict=True,
            ),
            FaceTrackCandidate(
                track_id="concordant_face",
                frames=_gray_frames(10, 150.0),  # asd = +0.5 + vp boost
                member_id="child",
                voiceprint_similarity=0.88,
            ),
        ],
    )
    assert dec.active_track_id == "concordant_face"
    assert dec.suggested_member_id == "child"

    # Silent / closed-mouth face (-0.5) must NOT be promoted even with 0.99 voiceprint
    closed_mouth = resolver.resolve(
        _voiced_audio(0.6),
        [
            FaceTrackCandidate(
                track_id="closed_mouth",
                frames=_gray_frames(10, 50.0),  # asd = -0.5
                member_id="child",
                voiceprint_similarity=0.99,
            )
        ],
    )
    assert closed_mouth.active_track_id is None
    assert closed_mouth.reason == "no_active_speaker_above_threshold"


def test_decision_rejects_authority_escalation_at_construction() -> None:
    with pytest.raises(ValueError):
        ActiveSpeakerDecision(
            ok=True,
            degraded=False,
            active_track_id="t1",
            suggested_member_id="parent",
            confidence=0.99,
            reason="active_speaker_resolved",
            elapsed_ms=1.0,
            candidates=(),
            grants_personal_memory=True,
        )
    with pytest.raises(ValueError):
        ActiveSpeakerDecision(
            ok=True,
            degraded=False,
            active_track_id="t1",
            suggested_member_id="parent",
            confidence=0.99,
            reason="active_speaker_resolved",
            elapsed_ms=1.0,
            candidates=(),
            grants_admin_or_l2=True,
        )


def test_real_lrasd_onnx_cpu_inference_if_weights_present() -> None:
    ok, _, _ = verify_lrasd_model_dir(DEFAULT_MODEL_DIR)
    if not ok:
        pytest.skip("MIT LR-ASD ONNX weights not fetched in runtime models dir")

    scorer = LrAsdOnnxScorer(model_dir=DEFAULT_MODEL_DIR)
    resolver = LivingRoomSpeakerResolver(scorer=scorer)
    audio = _voiced_audio(0.6)
    rng = np.random.default_rng(42)
    frames_a = [rng.integers(0, 255, size=(112, 112), dtype=np.uint8).astype(np.float32) for _ in range(10)]
    frames_b = _gray_frames(10, 128.0)

    dec = resolver.resolve(
        audio,
        [
            FaceTrackCandidate(track_id="t_a", frames=frames_a, member_id="child", liveness_passed=True),
            FaceTrackCandidate(track_id="t_b", frames=frames_b, member_id="parent", liveness_passed=True),
        ],
    )
    assert dec.ok is True
    assert dec.degraded is False
    assert len(dec.candidates) == 2
    assert all(c.asd_score is not None and np.isfinite(c.asd_score) for c in dec.candidates)
    assert dec.grants_personal_memory is False
    assert dec.grants_admin_or_l2 is False
    snap = scorer.latency_snapshot()
    assert snap.samples == 2
    assert snap.p50_ms is not None and snap.p50_ms > 0.0
