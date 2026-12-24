"""Synthetic liveness checks only. No camera, no real faces, no production grants."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from server import liveness as lv

REAL_MODEL = lv.DEFAULT_MODEL_PATH


class _Node:
    def __init__(self, name: str) -> None:
        self.name = name


class ScriptedSession:
    """Returns a fixed sequence of 3-class logits, one row per call."""

    def __init__(self, logits: list[list[float]]) -> None:
        self._logits = [list(row) for row in logits]
        self.calls = 0
        self.last_tensor: np.ndarray | None = None

    def get_inputs(self) -> list[_Node]:
        return [_Node("input")]

    def run(self, _outputs: object, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        tensor = feeds["input"]
        assert tensor.shape == (1, 3, 80, 80)
        assert tensor.dtype == np.float32
        self.last_tensor = np.array(tensor, copy=True)
        row = self._logits[min(self.calls, len(self._logits) - 1)]
        self.calls += 1
        return [np.asarray([row], dtype=np.float32)]


class RaisingSession:
    def get_inputs(self) -> list[_Node]:
        return [_Node("input")]

    def run(self, _outputs: object, _feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        raise RuntimeError("synthetic boom")


def _frame(fill: int = 90) -> np.ndarray:
    image = np.full((240, 320, 3), fill, dtype=np.uint8)
    image[40:200, 80:240] = (40, 90, 160)
    return image


def _box() -> list[float]:
    return [80.0, 40.0, 160.0, 160.0]


def _blank() -> np.ndarray:
    return np.zeros((240, 320, 3), dtype=np.uint8)


def _print_heuristic() -> np.ndarray:
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    yy, xx = np.mgrid[0:240, 0:320]
    cell = ((xx // 6) + (yy // 6)) % 2
    image[..., 0] = (cell * 180 + 40).astype(np.uint8)
    image[..., 1] = (cell * 140 + 50).astype(np.uint8)
    image[..., 2] = (cell * 90 + 30).astype(np.uint8)
    return image


def _replay_heuristic() -> np.ndarray:
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    image[:, 0::3, 2] = 210
    image[:, 1::3, 1] = 210
    image[:, 2::3, 0] = 210
    return image


def _checker(session: object, **kwargs: object) -> lv.LivenessChecker:
    return lv.LivenessChecker(session=session, expected_sha256=None, **kwargs)


def test_live_pass_does_not_grant_memory_or_admin() -> None:
    checker = _checker(ScriptedSession([[-4.0, 6.0, -4.0]]))
    result = checker.check(_frame(), _box())
    assert result.passed is True
    assert result.label == "live"
    assert result.reason == "ok"
    assert result.score >= lv.LIVE_THRESHOLD
    assert lv.allows_t1_member_hint(result) is True
    assert lv.grants_personal_memory_lock(result) is False
    assert lv.grants_admin_or_l2(result) is False
    assert lv.GRANTS_PERSONAL_MEMORY is False
    assert lv.GRANTS_ADMIN_OR_L2 is False


def test_low_score_is_rejected() -> None:
    # Softmax live probability stays below 0.50 even though live is barely largest.
    checker = _checker(ScriptedSession([[0.20, 0.25, 0.10]]), threshold=0.50)
    result = checker.check(_frame(), _box())
    assert result.passed is False
    assert result.reason == "low_score"
    assert result.score < 0.50
    assert lv.allows_t1_member_hint(result) is False
    assert lv.grants_personal_memory_lock(result) is False


def test_print_and_replay_labels_fail_closed() -> None:
    printed = _checker(ScriptedSession([[5.0, -1.0, -1.0]])).check(_print_heuristic(), _box())
    replayed = _checker(ScriptedSession([[-1.0, -1.0, 5.0]])).check(_replay_heuristic(), _box())
    assert printed.passed is False and printed.label == "print" and printed.reason == "print"
    assert replayed.passed is False and replayed.label == "replay" and replayed.reason == "replay"
    assert lv.allows_t1_member_hint(printed) is False
    assert lv.allows_t1_member_hint(replayed) is False


def test_blank_and_invalid_inputs_fail_closed() -> None:
    checker = _checker(ScriptedSession([[-1.0, -1.0, 4.0]]))
    blank = checker.check(_blank(), _box())
    assert blank.passed is False
    bad_image = checker.check(np.zeros((10, 10), dtype=np.uint8), _box())
    bad_box = checker.check(_frame(), [1, 2, 0, 8])
    assert bad_image.reason == "invalid_image" and bad_image.passed is False
    assert bad_box.reason == "invalid_box" and bad_box.passed is False


def test_missing_model_fails_closed(tmp_path: Path) -> None:
    checker = lv.LivenessChecker(tmp_path / "missing.onnx")
    result = checker.check(_frame(), _box())
    assert result.passed is False
    assert result.reason == "missing_model"
    assert lv.allows_t1_member_hint(result) is False


def test_hash_mismatch_fails_closed(tmp_path: Path) -> None:
    fake = tmp_path / "minifasnet_v2.onnx"
    fake.write_bytes(b"not-a-real-onnx-model")
    checker = lv.LivenessChecker(fake, expected_sha256=lv.MODEL_SHA256)
    result = checker.check(_frame(), _box())
    assert result.passed is False
    assert result.reason == "sha256_mismatch"


def test_inference_exception_fails_closed() -> None:
    result = _checker(RaisingSession()).check(_frame(), _box())
    assert result.passed is False
    assert result.reason == "inference_error"


def test_any_failed_face_rejects_the_whole_frame() -> None:
    session = ScriptedSession([[-4.0, 6.0, -4.0], [5.0, -2.0, -2.0]])
    checker = _checker(session)
    result = checker.check_frame(_frame(), [_box(), [20.0, 20.0, 90.0, 90.0]])
    assert result.passed is False
    assert result.reason == "multi_face_reject"
    assert result.label == "print"
    assert session.calls == 2
    empty = checker.check_frame(_frame(), [])
    assert empty.passed is False and empty.reason == "no_face"


def test_preprocess_keeps_bgr_float_0_255() -> None:
    """Upstream MiniFASNet ToTensor keeps 0-255; dividing by 255 is a silent break."""
    session = ScriptedSession([[-4.0, 6.0, -4.0]])
    result = _checker(session).check(_frame(), _box())
    assert result.passed is True
    assert session.last_tensor is not None
    assert float(session.last_tensor.max()) > 1.5
    assert float(session.last_tensor.max()) <= 255.0
    assert float(session.last_tensor.min()) >= 0.0


def test_latency_snapshot_records_p50_p95() -> None:
    checker = _checker(ScriptedSession([[-4.0, 6.0, -4.0]]))
    for _ in range(8):
        checker.check(_frame(), _box())
    snap = checker.latency()
    assert snap.samples == 8
    assert snap.p50_ms is not None and snap.p50_ms >= 0
    assert snap.p95_ms is not None and snap.p95_ms >= snap.p50_ms


def test_module_check_liveness_signature_fail_closed_without_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(lv.MODEL_ENV, str(tmp_path / "absent.onnx"))
    lv.reset_checker()
    try:
        result = lv.check_liveness(_frame(), _box())
        assert result.passed is False
        assert result.reason == "missing_model"
        assert set(result.__dataclass_fields__) == {
            "passed",
            "label",
            "score",
            "elapsed_ms",
            "reason",
        }
    finally:
        lv.reset_checker()


@pytest.mark.skipif(not REAL_MODEL.is_file(), reason="MiniFASNet weights are not on disk")
def test_real_model_hash_blank_and_cpu_latency() -> None:
    assert lv.sha256_file(REAL_MODEL) == lv.MODEL_SHA256
    checker = lv.LivenessChecker(REAL_MODEL)
    blank = checker.check(_blank(), _box())
    printed = checker.check(_print_heuristic(), _box())
    replayed = checker.check(_replay_heuristic(), _box())
    noise = checker.check(np.random.default_rng(0).integers(0, 256, (240, 320, 3), dtype=np.uint8), _box())
    # Heuristic samples are not calibrated attacks; they only have to stay fail-closed
    # on blank frames and never grant authority. Print/replay rejection is asserted
    # with scripted logits above.
    assert blank.passed is False
    for result in (blank, printed, replayed, noise):
        assert result.label in lv.LABELS
        assert result.elapsed_ms >= 0
        assert lv.grants_personal_memory_lock(result) is False
        assert lv.grants_admin_or_l2(result) is False
        if not result.passed:
            assert lv.allows_t1_member_hint(result) is False
    for _ in range(20):
        checker.check(_frame(), _box())
    snap = checker.latency()
    assert snap.p50_ms is not None and snap.p95_ms is not None
    # Extra liveness cost should stay well under the 20 ms budget on this CPU.
    assert snap.p95_ms < 20.0
