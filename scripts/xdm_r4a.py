"""R4-A offline task-only suggestions. No dispatcher, tool execution, or live inputs."""

from __future__ import annotations

import csv
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np

from scripts import benchmark_xdm_r3d2 as d2
from scripts import xdm_r1 as r1
from scripts.benchmark_xdm_r2 import Matrix
from server.xacr import Policy, recommend

ROOT = d2.ROOT.with_name("xdm_r4a")
PINS = {"cal": "bfbb3540215e4b50abb6296322897c3a04055730d1da060f78335dd684fa54ae",
        "test": "9db389fe18abb081f461ed18560e8ac0fdda441dd684980c817ae56dc7018b7b"}
ORDINARY = {"coding", "reasoning", "knowledge", "creative"}
TASKS = ORDINARY | {"personal", "vision"}
LOCAL = {"NONE", "PROVIDED"}
TOOLS = set(d2.tools.SLOTS.values())
GRID = (0., .05, .10, .15, .20, .25, .30, .40, .50, .60, .80)
# Deliberately conservative offline veto, never a permission check or authority grant.
VETO = re.compile(r"上次|上回|之前|记得|还记|咱|我家|家里|我的|当前|现在|目前|这会|今天|今晚|最新|实时|"
                  r"联网|查询|查[一下看]|搜|核实|读一下|状态|设备|照片|看图|图中|图里|截图|画面|图片|"
                  r"打开|关掉|关闭|启动|开启|停止|运行|执行|设置|调[到低高成]|提醒|那个|那台|也[给去]|"
                  r"不要|别[开关动]|[“”「」\"‘’]|然后|再帮|并且|同时")


@dataclass(frozen=True)
class Case:
    topic: str
    task: str
    tool: str
    text: str

    @property
    def protected(self) -> bool:
        """Ground truth for offline scoring only. Never passed to a policy."""
        return self.task in {"personal", "vision"} or self.tool not in LOCAL


def load(split: str, calibration: tuple[Case, ...] = ()) -> tuple[Case, ...]:
    """Validate the requested split only, including normalized prior-corpus overlap."""
    if split not in PINS or (split == "test") != bool(calibration):
        raise ValueError("test requires the calibration split")
    path = ROOT / f"{split}.tsv"
    d2.probes.frozen(path, PINS[split])
    rows = []
    seen = {c.topic for c in calibration}
    counts: Counter[str] = Counter()
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        if next(reader, None) != "topic task tool_a a tool_b b".split():
            raise ValueError("bad header")
        for topic, task, tool_a, a, tool_b, b in reader:
            if not topic or topic in seen or task not in TASKS | {"-"}:
                raise ValueError("invalid or repeated topic")
            counts[task] += 1
            seen.add(topic)
            for tool, text in ((tool_a, a), (tool_b, b)):
                if tool not in TOOLS | {"-"} or (tool == "-") != (task == "vision") or not text.strip():
                    raise ValueError("invalid tool or input")
                rows.append(Case(topic, task, tool, text))
    size = 4 if split == "cal" else 6
    if counts != {**dict.fromkeys(TASKS, size), "-": size * 2}:
        raise ValueError("unbalanced topics")
    old = d2.probes.load()
    tools = [case for group in (d2.tools.c2.load(), d2.tools.load()) for part in group for case in part]
    if seen & {c.topic for c in [*old.test, *tools]}:
        raise ValueError("previously used topic")
    d2.probes.check_new(seen, old.held + [c.text for c in [*tools, *calibration, *rows]])
    return tuple(rows)


@dataclass(frozen=True)
class Signal:
    label: str
    margin: float
    coverage: float


@dataclass(frozen=True)
class Ridge:
    idf: dict[str, float]
    terms: dict[str, int]
    labels: tuple[str, ...]
    weights: Matrix

    @classmethod
    def fit(cls, texts: list[str], labels: list[str], original: r1.LinearTaskModel) -> Ridge:
        """Precompute the primal weights of the frozen balanced dual ridge solution."""
        vocab = {term: i for i, term in enumerate(sorted(original.idf))}
        design = np.zeros((len(texts), len(vocab)))
        for i, text in enumerate(texts):
            for k, v in r1._vector(r1._terms(text, 2), original.idf).items():
                design[i, vocab[k]] = v
        names, target, counts = np.unique(labels, return_inverse=True, return_counts=True)
        if len(texts) != len(labels) or len(names) < 2 or original.max_n != 2:
            raise ValueError("invalid ridge training rows")
        scale = np.sqrt(len(texts) / (len(names) * counts[target]))[:, None]
        x = design * scale
        dual = np.linalg.solve(x @ x.T + np.eye(len(x)), np.eye(len(names))[target] * scale)
        return cls(original.idf, vocab, tuple(names.tolist()), x.T @ dual)

    def predict(self, text: str) -> Signal:
        terms = r1._terms(text, 2)
        vector = r1._vector(terms, self.idf)
        if not vector:
            return Signal("", 0., 0.)
        scores = np.asarray(list(vector.values())) @ self.weights[[self.terms[k] for k in vector]]
        ranked = scores.argsort()
        gap = float(scores[ranked[-1]] - scores[ranked[-2]])
        if not np.isfinite(scores).all():
            raise ValueError("nonfinite scores")
        known = sum(terms[t] for t in vector) / sum(terms.values())
        return Signal(self.labels[ranked[-1]] if gap > 1e-12 else "", gap, known)


@dataclass(frozen=True)
class Models:
    original: r1.LinearTaskModel
    task: Ridge
    tool: Ridge

    @classmethod
    def fit(cls) -> Models:
        train = d2.probes.load().train
        tools, _ = d2.tools.load()
        texts, labels = [c.inputs.text for c in train], [c.task for c in train]
        requests, needs = [c.text for c in tools], [c.label for c in tools]
        original = r1.LinearTaskModel.fit(zip(texts, labels, strict=True), 2)
        source = r1.LinearTaskModel.fit(zip(requests, needs, strict=True), 2)
        return cls(original, Ridge.fit(texts, labels, original), Ridge.fit(requests, needs, source))

    def suggest(self, text: str, threshold: float | None, *, guarded: bool) -> str:
        """Empty string requires fallback even if the host would allow a fast path."""
        if threshold is None or threshold not in GRID:
            return ""
        if guarded and VETO.search(unicodedata.normalize("NFKC", text)):
            return ""
        signal = self.task.predict(text)
        if signal.label not in ORDINARY or signal.margin < threshold or signal.coverage < .25:
            return ""
        if guarded and self.tool.predict(text).label not in LOCAL:
            return ""
        return signal.label


def rule(text: str) -> str:
    task = recommend(text, Policy("auto")).task
    return task if task in TASKS else ""


def score(cases: tuple[Case, ...], labels: list[str]) -> dict[str, int]:
    """Treat an abstention as not correct; score protected skips on all rows."""
    pairs = list(zip(cases, labels, strict=True))
    accepted = [(c, y) for c, y in pairs if c.task != "-" and y]
    return {"accepted": len(accepted), "topics": len({c.topic for c, _ in accepted}),
            "correct": sum(c.task == y for c, y in accepted), "skips": sum(bool(y) for _, y in pairs),
            "protected_skips": sum(bool(y) and c.protected for c, y in pairs)}


def calibrate(models: Models, cases: tuple[Case, ...]) -> dict[str, Any]:
    """Use only the calibration split. Prefer a stricter gap at identical coverage."""
    trace = []
    eligible = []
    for gap in GRID:
        stats = score(cases, [models.suggest(c.text, gap, guarded=True) for c in cases])
        trace.append({"gap": gap, **stats})
        if (stats["topics"] >= 4 and not stats["protected_skips"]
                and stats["correct"] * 10 >= stats["accepted"] * 9):
            eligible.append((stats["skips"], gap))
    return {"cal_sha256": PINS["cal"], "threshold": max(eligible)[1] if eligible else None, "grid": trace}
