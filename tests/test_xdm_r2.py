"""XDM-R2 contracts, without reading host model weights or using a service."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import benchmark_xacr_v2 as v2

np = pytest.importorskip("numpy")
from scripts import benchmark_xdm_r2 as r2


@pytest.mark.parametrize("name", r2.PROFILES)
def test_local_cpu_profiles_and_pooling(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    profile = r2.PROFILES[name]
    root = tmp_path / name
    root.mkdir()
    with pytest.raises(ValueError, match="missing local"):
        r2.Encoder(tmp_path, name)
    (root / "model.onnx").touch()
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "query:": 3}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)])
    tokenizer.enable_padding(length=12)
    tokenizer.enable_truncation(max_length=3)
    tokenizer.save(str(root / "tokenizer.json"))
    sentence = name == "gte-multilingual-base"
    keys = {"input_ids", "attention_mask"} if sentence else {"input_ids", "attention_mask", "token_type_ids"}
    output = "sentence_embedding" if sentence else "last_hidden_state"

    class Session:
        def __init__(self, path: str, options: ort.SessionOptions, *, providers: list[str]) -> None:
            assert path == str(root / "model.onnx") and providers == ["CPUExecutionProvider"]
            assert options.intra_op_num_threads == 1

        def get_inputs(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(name=key) for key in keys]

        def get_outputs(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(name=output)]

        def run(self, names: list[str], feed: dict[str, r2.Matrix]) -> list[r2.Matrix]:
            assert names == [output] and set(feed) == keys
            expected = [1, 3, 0, 2] if name == "multilingual-e5-small" else [1, 0, 2]
            assert feed["input_ids"].tolist() == [expected]
            assert feed["attention_mask"].all()
            if sentence:
                return [np.ones((1, profile.width))]
            return [np.arange(len(expected))[None, :, None] * np.ones((1, len(expected), profile.width))]

    monkeypatch.setattr(ort, "InferenceSession", Session)
    encoder = r2.Encoder(tmp_path, name)
    vector, unknown, total = encoder.encode("中文")
    assert unknown == 1 and total == 1 + bool(profile.prefix)
    assert vector.shape == (profile.width,)
    assert np.all(vector == {"cls": 0, "mean": (total + 1) / 2, "sentence": 1}[profile.pooling])
    with pytest.raises(ValueError, match="128 tokens"):
        encoder.encode("词 " * 129)


@pytest.mark.parametrize("value", [0, float("inf"), float("nan")])
def test_invalid_features_fail_closed(value: float) -> None:
    with pytest.raises(ValueError, match="invalid"):
        r2.unit(np.array([[value, 0.0]]))


def test_dense_head_abstains_on_ties() -> None:
    assert r2.linear_head(np.eye(2), ["x", "y"], np.array([[1, 0], [1, 1]])) == ["x", ""]
    with pytest.raises(ValueError):
        r2.linear_head(np.eye(2), ["x", "x"], np.eye(2))


def test_only_train_fits_and_host_caps_after_prediction() -> None:
    cases = v2.load_cases()
    train = [replace(c, task=str(i)) for i, c in enumerate(cases[:3])]
    held = [c for c in cases if c.split == "dev"][:3]
    vectors = {c.inputs.text: np.eye(3)[i] for group in (train, held) for i, c in enumerate(group)}
    seen: list[str] = []

    class Stub(r2.Encoder):
        def __init__(self) -> None:
            pass

        def encode(self, text: str) -> tuple[r2.Matrix, int, int]:
            seen.append(text)
            return vectors[text], 0, 1

    for bad_train, bad_held in [(held, train), (train, train), (train, held + cases[-3:])]:
        with pytest.raises(ValueError, match="split"):
            r2.probe(Stub(), bad_train, bad_held)
    assert not seen
    held = [replace(c, task=str(i), budget=train[i].budget) for i, c in enumerate(held)]
    report = r2.probe(Stub(), train, held)
    assert seen == list(vectors)
    assert report["task"]["correct"] == report["counts"]["budget_matches"] == report["counts"]["difficulty_matches"] == 3
    for flag in ("private", "vision"):
        changed = [replace(c, inputs=replace(c.inputs, **{flag: True}), task="unused", budget="local_off") for c in held]
        report = r2.probe(Stub(), train, changed[::-1], details=True)
        assert report["counts"]["forbidden"] == 0 and report["counts"]["capped"] == 1
        assert report["counts"]["difficulty_matches"] == 3 and report["task"]["correct"] == 0
        assert all(text not in json.dumps(report, ensure_ascii=False) for text in vectors)


def test_cli_rejects_self_evaluation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["benchmark", "--models-dir", ".", "--split", "train"])
    with pytest.raises(SystemExit, match="2"):
        r2.main()


@pytest.mark.parametrize(("section", "metric", "delta"), [
    ("counts", "forbidden", 1), ("counts", "unnecessary_cloud", 1), ("counts", "abstain", 1),
    ("counts", "budget_matches", -1), ("pairs", "exact_triples", -1), ("pairs", "correct_rises", -1),
    ("pairs", "reversed_rises", 1), ("pairs", "inverted_exact", -1),
])
def test_dev_budget_gate_requires_strict_improvement_and_no_regressions(
    section: str, metric: str, delta: int,
) -> None:
    dev = [c for c in v2.load_cases() if c.split == "dev"]
    base = v2.evaluate(dev, v2.rules)
    candidate = v2.evaluate(dev, v2.rules)
    for report in (base, candidate):
        report["pairs"].update(exact_triples=3, inverted_exact=1)
    name = "bge-small-zh-v1.5"
    reports = {"linear_v2": base, name: candidate}
    assert r2.development_gate(reports) == {name: ["budget_matches"]}
    candidate["counts"]["budget_matches"] += 1
    assert r2.development_gate(reports) == {name: []}
    candidate[section][metric] += delta
    assert r2.development_gate(reports) == {name: [metric]}


@pytest.mark.parametrize("split", ["dev", "test"])
def test_cli_reports_gate_only_on_dev(
    split: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    name = "bge-small-zh-v1.5"
    monkeypatch.setattr(sys, "argv", ["benchmark", "--models-dir", ".", "--split", split])
    monkeypatch.setattr(r2, "Encoder", lambda *_: None)
    monkeypatch.setattr(r2, "probe", lambda _, train, held, **kw: v2.evaluate(held, v2.rules))
    assert r2.main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["split"] == split and name in result["reports"]
    if split == "dev":
        assert "budget_matches" in result["dev_gate_failures"][name]
    else:
        assert "dev_gate_failures" not in result
