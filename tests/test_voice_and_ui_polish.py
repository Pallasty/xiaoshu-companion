"""Focused unit tests for voice normalization, sentence chunking, TTS trimming/caching, and pipelining."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

from server.app import RUNTIME, SessionRecord, _stream_tts_reply
from server.safety import sanitize_spoken_reply, split_sentences_for_tts
from server.tts import (
    SAMPLE_RATE,
    LocalMandarinTtsEngine,
    split_text_for_phoneme_limit,
    trim_and_pad_audio,
)


def test_spoken_normalization_emojis_links_units_and_pauses():
    raw = (
        "你好呀🌱😊！今天是 2026-05-08，现在 08:30，气温 26℃（明天 -3°C），"
        "降雨概率 25%！详见 [科普小百科](https://example.com/sky) 和 https://foo.bar/x ，"
        "~~旧内容~~ …… 其实——阳光很神奇..."
    )
    clean = sanitize_spoken_reply(raw, max_chars=300)
    assert "🌱" not in clean and "😊" not in clean
    assert "https://" not in clean
    assert "科普小百科" in clean
    assert "~" not in clean
    assert "2026年5月8日" in clean
    assert "8点30分" in clean
    assert "26摄氏度" in clean
    assert "零下3摄氏度" in clean
    assert "百分之25" in clean
    assert "……" not in clean and "..." not in clean and "——" not in clean
    assert clean.endswith("。")


def test_smart_sentence_merging_and_safe_splitting():
    # Very short consecutive sentences should merge into one natural utterance.
    short_chunks = split_sentences_for_tts("好的！我们开始吧。")
    assert short_chunks == ["好的！我们开始吧。"]

    # Long multi-clause text should never exceed the 40-char default limit.
    long_text = (
        "太阳其实是一颗距离地球非常非常遥远的巨大恒星，"
        "它每天都在不停地发出耀眼的光和温暖的热量，"
        "让地球上的小草和小树能够快乐地长大。"
        "如果没有太阳的话地球就会变得又冷又黑而且没有任何植物可以生长下去"
    )
    chunks = split_sentences_for_tts(long_text)
    assert len(chunks) >= 3
    assert all(1 <= len(c) <= 40 for c in chunks)


def test_trim_and_pad_audio_silence_and_punctuation_pauses():
    sr = SAMPLE_RATE
    # 1.0s leading silence + 0.2s voiced tone + 1.0s trailing silence
    silence = np.zeros(sr, dtype=np.float32)
    t = np.linspace(0, 0.2, int(sr * 0.2), endpoint=False, dtype=np.float32)
    tone = (0.3 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    raw = np.concatenate([silence, tone, silence])

    comma_out = trim_and_pad_audio(raw, text="太阳出来啦，", sample_rate=sr)
    period_out = trim_and_pad_audio(raw, text="太阳出来啦。", sample_rate=sr)

    # Excessive 2.0s silence should be trimmed down dramatically.
    assert len(comma_out) < len(raw) * 0.4
    assert len(period_out) < len(raw) * 0.5

    # Period trailing pause (~300ms) should be ~150ms longer than comma (~150ms).
    diff_ms = (len(period_out) - len(comma_out)) * 1000.0 / sr
    assert 130.0 <= diff_ms <= 170.0


def test_phoneme_limit_splitting_prevents_silent_truncation():
    left, right = split_text_for_phoneme_limit("第一段内容，第二段内容。")
    assert left == "第一段内容，"
    assert right == "第二段内容。"

    engine = LocalMandarinTtsEngine(phrase_cache_maxsize=8)
    engine._session = MagicMock()
    engine._styles = {"zf_xiaoxiao": np.zeros((512, 1, 256), dtype=np.float32)}
    engine._vocab = {"a": 1}

    # Mock G2P returning >400 phonemes for text longer than 10 chars, and <=200 for shorter splits.
    engine._g2p = lambda txt: ("a" * (len(txt) * 30), None)
    calls: list[int] = []

    def fake_run(token_ids, voice, pace):
        calls.append(len(token_ids))
        return np.full(int(SAMPLE_RATE * 0.05), 0.2, dtype=np.float32)

    engine._run_kokoro_tokens = fake_run  # type: ignore[method-assign]
    audio = engine._synthesize_samples_sync("一二三四五六七八九十，一二三四五六七八九十。", "zf_xiaoxiao", 1.0)
    assert len(calls) >= 2
    assert all(n <= 402 for n in calls)
    assert audio.size > 0


def test_tts_phrase_lru_cache_hits_eviction_and_length_cap():
    engine = LocalMandarinTtsEngine(phrase_cache_maxsize=2)
    engine._session = MagicMock()
    engine._styles = {
        "zf_xiaoxiao": np.zeros((512, 1, 256), dtype=np.float32),
        "zf_xiaobei": np.zeros((512, 1, 256), dtype=np.float32),
    }
    engine._vocab = {"a": 1}
    engine._g2p = lambda txt: ("aaa", None)

    synth_count = 0

    def fake_run(token_ids, voice, pace):
        nonlocal synth_count
        synth_count += 1
        return np.full(int(SAMPLE_RATE * 0.05), 0.25, dtype=np.float32)

    engine._run_kokoro_tokens = fake_run  # type: ignore[method-assign]

    wav1, _ = asyncio.run(engine.synthesize("好的，马上开始！", voice="zf_xiaoxiao", speed=1.0))
    wav2, ms2 = asyncio.run(engine.synthesize("好的，马上开始！", voice="zf_xiaoxiao", speed=1.0))
    assert wav1 == wav2
    assert ms2 == 0
    assert synth_count == 1

    # Different voice misses cache.
    asyncio.run(engine.synthesize("好的，马上开始！", voice="zf_xiaobei", speed=1.0))
    assert synth_count == 2

    # Third distinct short phrase evicts oldest LRU entry (maxsize=2).
    asyncio.run(engine.synthesize("小树听到了！", voice="zf_xiaoxiao", speed=1.0))
    assert synth_count == 3
    asyncio.run(engine.synthesize("好的，马上开始！", voice="zf_xiaoxiao", speed=1.0))
    assert synth_count == 4

    # Long phrase (>40 chars) is not cached.
    long_phrase = "这是一句超过四十个字的长句子用于验证语音短语缓存不会缓存过长的句子以免浪费内存空间。"
    assert len(long_phrase) > 40
    asyncio.run(engine.synthesize(long_phrase, voice="zf_xiaoxiao", speed=1.0))
    asyncio.run(engine.synthesize(long_phrase, voice="zf_xiaoxiao", speed=1.0))
    assert synth_count == 6


def test_stream_tts_reply_pipelines_and_emits_speaking_after_first_chunk():
    sent: list[dict] = []

    class DummyWS:
        async def send_json(self, payload):
            sent.append(payload)

    session = SessionRecord(session_id="s1", turn_seq=3)
    fake_wav = b"RIFF0000WAVE"
    text = (
        "第一句话在这里用来测试超过四十个字的分段效果让系统生成两个语音块。"
        "第二句话紧随其后用来验证预合成和字幕同步字段。"
    )

    with patch.object(RUNTIME.tts, "synthesize", AsyncMock(return_value=(fake_wav, 42))) as mock_synth:
        asyncio.run(_stream_tts_reply(DummyWS(), session, 3, text, "curious"))

    assert mock_synth.await_count >= 2
    assert sent[0]["type"] == "state"
    assert sent[0]["state"] == "speaking"
    assert sent[0]["emotion"] == "curious"
    audio_events = [e for e in sent if e["type"] == "audio_chunk"]
    assert len(audio_events) >= 2
    assert all(e["text"] and e["emotion"] == "curious" for e in audio_events)
