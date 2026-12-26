"""Test the offline audit contract without real models, a compiler or live services."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from scripts import audit_xdm_r3 as r3


def evidence(name: str) -> dict[str, Any]:
    audit = json.loads(r3.SOURCE.with_name("cpu_audit.json").read_text(encoding="utf-8"))
    assert audit["mode"] == "prefill" and set(audit["models"]) == set(r3.PROFILES)
    return audit["models"][name]


@pytest.mark.parametrize("name", r3.PROFILES)
def test_published_evidence_and_metadata_only(name: str) -> None:
    report = evidence(name)
    r3.validate(report, r3.PROFILES[name], True)
    prefill = report.pop("prefill")
    assert all(isinstance(v, (int, float)) for k, v in prefill.items() if k != "architecture")
    for shard in report["shards"]:
        assert set(shard["tensor_bytes"]) == set(shard["tensors"])
        assert 0 < sum(shard["tensor_bytes"].values()) <= shard["bytes"]
    r3.validate(report, r3.PROFILES[name], False)
    with pytest.raises(KeyError):
        r3.validate(report, r3.PROFILES[name], True)


def test_iq3_is_checked_from_tensors_not_the_gguf_label() -> None:
    muse = evidence("muse")
    shard = muse["shards"][0]
    assert shard["file_type"] == 14
    assert shard["tensor_bytes"]["iq3_xxs"] > sum(shard["tensor_bytes"].values()) / 2
    shard["file_type"] = 23
    shard["tensor_bytes"]["iq3_xxs"] = 1
    with pytest.raises(ValueError, match="predominantly"):
        r3.validate(muse, r3.PROFILES["muse"], False)
    del shard["tensor_bytes"]["iq3_xxs"]
    with pytest.raises(ValueError, match="IQ3"):
        r3.validate(muse, r3.PROFILES["muse"], False)


@pytest.mark.parametrize("field,value", [
    ("architecture", "other"), ("snapshot_bytes", 0), ("tap_index", 99), ("last_width", 0),
    ("logits_width", 0), ("tap_width", 0), ("prefix_tokens", 0), ("last_max_abs", 0.1),
    ("tap_max_abs", float("nan")), ("logits_max_abs", float("inf")), ("last_max_abs", -1),
])
def test_invalid_prefill_rejected(field: str, value: float | str) -> None:
    report = evidence("muse")
    report["prefill"][field] = value
    with pytest.raises(ValueError):
        r3.validate(report, r3.PROFILES["muse"], True)


def test_two_shards_read_only_in_cpu_sandbox(tmp_path: Path) -> None:
    profile = r3.PROFILES["qwen4"]
    directory = tmp_path / profile.directory
    directory.mkdir()
    first, second = (directory / name for name in profile.files)
    first.touch()
    with pytest.raises(FileNotFoundError):
        r3.sandbox(tmp_path, tmp_path, tmp_path, profile, False)
    actual = directory / "ngram.gguf"
    actual.touch()
    second.symlink_to(actual)
    for prefill in (False, True):
        cmd = r3.sandbox(tmp_path, tmp_path, tmp_path, profile, prefill)
        assert {"--unshare-all", "--clearenv", "--dev", "--die-with-parent"} <= set(cmd)
        assert "--bind" not in cmd and "/dev/dri" not in cmd and "/home" not in cmd
        pos = cmd.index(str(actual))
        assert cmd[pos - 1] == "--ro-bind" and cmd[pos + 1] == f"/models/{second.name}"
        assert cmd[-4:] == ["prefill" if prefill else "inspect", "qwen4exp",
                            f"/models/{first.name}", f"/models/{second.name}"]
    second.unlink()
    second.symlink_to(Path(__file__).resolve())
    with pytest.raises(ValueError, match="inside"):
        r3.sandbox(tmp_path, tmp_path, tmp_path, profile, True)
