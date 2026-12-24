"""Unit tests for Qwen3-ASR HTTP primary backend and SenseVoiceSmall CPU fallback."""

from __future__ import annotations

import io
import json
import time
import urllib.error
import wave
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from server.asr import LocalAsrEngine, encode_float32_to_wav_bytes


def _make_sine_wav(duration_s: float = 1.0, sample_rate: int = 16000) -> bytes:
    t = np.linspace(0, duration_s, int(duration_s * sample_rate), endpoint=False, dtype=np.float32)
    samples = 0.25 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)
    return encode_float32_to_wav_bytes(samples, sample_rate=sample_rate)


class _FakeHttpResp:
    def __init__(self, body: dict, status: int = 200) -> None:
        self._raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.status = status

    def read(self) -> bytes:
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _FakeSenseVoice:
    def __init__(self, text: str = "兜底识别结果") -> None:
        self._text = text
        self.calls = 0

    def create_stream(self):
        stream = MagicMock()
        stream.result = MagicMock(text=self._text, lang="<|zh|>", emotion="<|NEUTRAL|>")
        return stream

    def decode_stream(self, stream) -> None:
        self.calls += 1


def test_encode_float32_to_wav_bytes_roundtrip() -> None:
    wav = _make_sine_wav(0.5)
    assert wav[:4] == b"RIFF"
    with wave.open(io.BytesIO(wav), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert wf.getnframes() == 8000


def test_qwen3_http_primary_success() -> None:
    eng = LocalAsrEngine(backend="qwen3_http", qwen3_asr_url="http://127.0.0.1:18084/v1/audio/transcriptions")
    wav = _make_sine_wav(1.0)
    captured = {}

    def _fake_urlopen(req, timeout=None):
        captured["url"] = req.full_url
        captured["ctype"] = req.get_header("Content-type")
        captured["body"] = req.data
        captured["timeout"] = timeout
        return _FakeHttpResp({"text": "请帮我打开Cursor和Codex。", "language": "zh"})

    with patch("server.asr.urllib.request.urlopen", side_effect=_fake_urlopen):
        res = eng._transcribe_sync(wav, "audio/wav")

    assert res.engine == "qwen3_asr"
    assert res.text == "请帮我打开Cursor和Codex。"
    assert res.language == "zh"
    assert res.duration_s == pytest.approx(1.0, abs=0.05)
    assert "multipart/form-data" in captured["ctype"]
    assert b"RIFF" in captured["body"]


def test_qwen3_http_failure_falls_back_to_sensevoice_with_cooldown() -> None:
    eng = LocalAsrEngine(backend="qwen3_http", qwen3_asr_url="http://127.0.0.1:18084/v1/audio/transcriptions")
    fake_sv = _FakeSenseVoice("小树你好")
    eng._sensevoice = fake_sv
    eng._active_engine = "sensevoice"
    wav = _make_sine_wav(1.0)

    http_mock = MagicMock(side_effect=urllib.error.URLError("connection refused"))
    with patch("server.asr.urllib.request.urlopen", http_mock):
        res1 = eng._transcribe_sync(wav, "audio/wav")
        res2 = eng._transcribe_sync(wav, "audio/wav")

    assert res1.engine == "sensevoice"
    assert res1.text == "小树你好"
    assert res2.engine == "sensevoice"
    assert fake_sv.calls == 2
    # Second request skips HTTP during cooldown window instead of waiting on connect error again.
    assert http_mock.call_count == 1

    # Once cooldown expires, HTTP recovers automatically.
    eng._http_cooldown_until = time.monotonic() - 1.0
    with patch("server.asr.urllib.request.urlopen", return_value=_FakeHttpResp({"text": "已恢复", "language": "zh"})):
        res3 = eng._transcribe_sync(wav, "audio/wav")
    assert res3.engine == "qwen3_asr"
    assert res3.text == "已恢复"


def test_qwen3_http_duration_guard_routes_long_audio_to_cpu() -> None:
    eng = LocalAsrEngine(
        backend="qwen3_http",
        qwen3_asr_url="http://127.0.0.1:18084/v1/audio/transcriptions",
        qwen3_asr_max_duration_s=2.0,
    )
    fake_sv = _FakeSenseVoice("超长录音走CPU")
    eng._sensevoice = fake_sv
    eng._active_engine = "sensevoice"
    long_wav = _make_sine_wav(2.5)

    http_mock = MagicMock()
    with patch("server.asr.urllib.request.urlopen", http_mock):
        res = eng._transcribe_sync(long_wav, "audio/wav")

    assert res.engine == "sensevoice"
    assert res.text == "超长录音走CPU"
    assert http_mock.call_count == 0


def test_preview_stays_on_sensevoice_and_never_hits_qwen3_http() -> None:
    eng = LocalAsrEngine(backend="qwen3_http", qwen3_asr_url="http://127.0.0.1:18084/v1/audio/transcriptions")
    fake_sv = _FakeSenseVoice("预览字幕")
    eng._sensevoice = fake_sv
    eng._active_engine = "sensevoice"
    wav = _make_sine_wav(1.2)

    http_mock = MagicMock(return_value=_FakeHttpResp({"text": "不该走这里", "language": "zh"}))
    with patch("server.asr.urllib.request.urlopen", http_mock):
        preview = eng._transcribe_sync(wav, "audio/wav", preview=True)
        final = eng._transcribe_sync(wav, "audio/wav")

    assert preview.engine == "sensevoice"
    assert preview.text == "预览字幕"
    assert fake_sv.calls == 1
    assert final.engine == "qwen3_asr"
    assert final.text == "不该走这里"
    assert http_mock.call_count == 1
