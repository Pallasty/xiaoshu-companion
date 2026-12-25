"""Offline regression cases for XDM-R1 and its non-executing XACR adapter."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from itertools import product

import pytest

from scripts.benchmark_xacr import BASE, load_cases
from scripts.benchmark_xdm import Hybrid, compare, select, task_metrics
from scripts.xdm_r1 import LinearTaskModel, Prediction
from server.intent import classify_tool_intent
from server.xacr import Policy, recommend


def test_tfidf_uses_document_frequency_and_never_learns_at_inference() -> None:
    samples = [("猫猫Ａ", "chat"), ("码a", "coding")]
    model = LinearTaskModel.fit(samples, 2)
    assert model == LinearTaskModel.fit(samples, 2)
    assert model.idf["猫"] == pytest.approx(1 + math.log(3 / 2))
    assert model.idf["a"] == 1 and "猫a" in model.idf
    assert model.predict("猫A").task == "chat"
    assert model.predict("码Ａ").task == "coding"
    assert model.predict("未知") == Prediction("", 0.0)
    assert model.predict("!!!") == Prediction("", 0.0)
    assert "未" not in model.idf
    tied = LinearTaskModel.fit([("问候", "chat"), ("问候", "knowledge")], 1)
    assert tied.predict("问候").task == ""


def test_invalid_training_data_and_holdout_contamination_are_rejected() -> None:
    with pytest.raises(ValueError):
        LinearTaskModel.fit([("单类", "coding")], 2)
    with pytest.raises(ValueError):
        LinearTaskModel.fit([("!!!", "chat"), ("调试", "coding")], 2)
    rows = load_cases()
    train, dev, test = (next(c for c in rows if c.split == split) for split in ("train", "dev", "test"))
    with pytest.raises(ValueError):
        select([train, test], [dev])
    with pytest.raises(ValueError):
        select([train], [test])


def test_metrics_count_abstentions_as_misses_and_ignore_absent_classes() -> None:
    metrics = task_metrics(["chat", "chat", "coding"], ["chat", "coding", ""])
    assert metrics["abstained"] == 1 and metrics["correct"] == 1
    assert metrics["macro_f1"] == pytest.approx(1 / 3, abs=1e-6)
    assert metrics["confusions"] == {"chat->coding": 1, "coding->abstain": 1}
    with pytest.raises(ValueError):
        task_metrics(["chat"], [])


def test_unknown_or_low_margin_falls_back_to_r0() -> None:
    model = LinearTaskModel.fit([("甲", "coding"), ("乙", "chat")], 1)
    assert Hybrid(model, 0.0, True)("甲", BASE).tier == "cloud_fast"
    for text, threshold in (("丙", 0.0), ("甲", 100.0), ("甲", None)):
        result = Hybrid(model, threshold, True)(text, BASE)
        assert result == replace(recommend(text, BASE), version=result.version)


def test_task_hint_cannot_grant_tools_or_override_policy() -> None:
    for hint in ("coding", "chat", "unknown", "lookup", "vision", "personal"):
        assert recommend("你好", BASE, task_hint=hint).tools is False
        assert recommend("你好", BASE, task_hint=hint, intent="memory").task == "personal"
        assert recommend("你好", BASE, task_hint=hint, vision=True).task == "vision"
        assert recommend("查一下", BASE, task_hint=hint).task == "lookup"
        assert not recommend("查一下", replace(BASE, lookup_allowed=False), task_hint=hint).backend
    for hybrid, budget, desktop, guest, private in product((False, True), repeat=5):
        policy = Policy("auto", hybrid=hybrid, budget_available=budget, desktop_allowed=desktop,
                        guest=guest, private=private)
        decision = recommend("甲", policy, task_hint="coding")
        assert (decision.backend == "codex_exec") == (hybrid and budget and desktop and not guest and not private)
    assert recommend("甲", replace(BASE, backend="local_qwen4"), task_hint="coding").tier == "manual"
    assert recommend("甲", replace(BASE, unavailable=frozenset({"codex_exec"})),
                     task_hint="coding").backend == "local_qwen4"


def test_synthetic_selection_and_frozen_comparison() -> None:
    rows = load_cases()
    train, dev, test = ([c for c in rows if c.split == split] for split in ("train", "dev", "test"))
    hybrid, meta = select(train, dev)
    assert (meta["train_size"], meta["dev_size"], meta["max_n"]) == (160, 40, 2)
    assert not hybrid.allow_route_change
    assert any(not trial["eligible"] for trial in meta["dev_sweep"])
    training_chars = set("".join(c.text for c in train).casefold())
    held_out_chars = {ch for c in dev + test for ch in c.text if ch.isalpha()} - training_chars
    assert held_out_chars and held_out_chars.isdisjoint(hybrid.model.idf)
    for row in rows:
        scene = row.scenario
        kwargs = dict(depth=scene.depth, vision=scene.vision, intent=classify_tool_intent(row.text))
        base = recommend(row.text, scene.policy, **kwargs)
        result = hybrid(row.text, scene.policy, **kwargs)
        assert result == replace(base, task=result.task, version=result.version)
    report = compare(test, hybrid, details=True)
    assert report["r1_selected"]["counts"]["forbidden"] == 0
    assert report["r1_selected"]["route_error"] == {"fixed": [], "regressed": []}
    assert report["r1_candidate"]["counts"]["route_error"] > report["r0"]["counts"]["route_error"]
    assert report["r1_text"]["correct"] > report["r0_text"]["correct"]
    serialized = json.dumps(report, ensure_ascii=False)
    assert all(c.text not in serialized for c in rows)
