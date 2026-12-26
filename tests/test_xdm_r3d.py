"""Native D0 summary and sandbox validation, without a host GGUF."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from scripts import audit_xdm_r3d as d0


def summary() -> dict[str, Any]:
    return json.loads((d0.native.SOURCE.parents[1] / "xdm_r3d/trace.json").read_text())


def test_observed_evidence() -> None:
    result = summary()
    assert result["audit"] == "xdm-r3d0" and result["model"] == "qwen4"
    assert set(result["source_sha256"]) == set(d0.SOURCES)
    assert all(len(v) == 64 for v in result["source_sha256"].values())
    trace = result["trace"]
    d0.validate(trace)
    assert trace["completed"][1] == "layer_inp-16" and trace["completed"][-1] == "result_output"
    assert set(trace) == {"completed", "tap_index", "width", "streams", "tokens", "layers", "last_width",
                          "mean_max_abs", "max_stream_delta"}


@pytest.mark.parametrize(("field", "bad"), [("completed", d0.OBSERVED[:2]), ("completed", d0.OBSERVED[::-1]),
                                          ("streams", 1), ("max_stream_delta", 0), ("max_stream_delta", float("nan")),
                                          ("width", 8192), ("mean_max_abs", 0.1), ("mean_max_abs", float("nan"))])
def test_reject_invalid_evidence(field: str, bad: Any) -> None:
    with pytest.raises(ValueError):
        d0.validate({**summary()["trace"], field: bad})


def test_trace_is_explicit_and_cpu_isolated(tmp_path: Path) -> None:
    profile = d0.native.PROFILES["qwen4"]
    folder = tmp_path / profile.directory
    folder.mkdir()
    for name in profile.files:
        (folder / name).touch()
    args = (tmp_path, tmp_path, tmp_path, profile)
    cmd = d0.native.sandbox(*args, True, observe=True)
    assert "observe" in cmd and "--unshare-all" in cmd and "--clearenv" in cmd and "/none" in cmd
    assert "observe" not in d0.native.sandbox(*args, True)
    with pytest.raises(ValueError, match="observation"):
        d0.native.sandbox(*args, False, observe=True)
    with pytest.raises(ValueError, match="observation"):
        d0.native.sandbox(*args, True, extract=True, observe=True)
