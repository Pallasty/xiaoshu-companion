"""Offline dependency evidence. No tools, permissions, routing, or generation."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

import numpy as np

from scripts import xdm_r1 as r1
from scripts import xdm_r4a as gate
from scripts.benchmark_xdm_r2 import Matrix

LABELS = ("given", "memory", "home", "lookup", "send", "change", "clarify")
NEEDS = frozenset(LABELS[1:])
ARMS = ("frozen", "rules", "ridge", "union", "review_all")
THRESHOLD = .18

# Collect positive evidence over the entire input. A local clause, quotation or
# negation cannot certify that all other clauses are local.
CUES = {
    "given": r"给定|已知|假设|假定|写着|抄录|提供|分别是|(?:为|是|每[份张次节天克])[^，。]{0,5}[零一二三四五六七八九十百千万两\d]",
    "memory": r"当初|早先|以前|曾经?|记得|上次|上回|之前|年初|(?:我|咱|我们).{0,8}(?:说过|告诉|提过|教过|定的|定过|约好|商定|选的)",
    "home": r"传感器|探头|读数|实测|测得|取.{0,12}(?:数值|温度|电量|数据|记录)|(?:卧室|客厅|厨房|车库|院子|阳台|酒窖|门厅).{0,18}(?:显示|剩|多少|几|累计)",
    "lookup": r"官网|官方|现行|当日|最新|今日|气象台|预报|公开.{0,6}(?:数据|报价|公告)|正式赛程|查[询一下看]|联网|实时",
    "send": r"(?:发|寄|传|转|推送|送|递)给|(?:发|贴|传|转|投递|发布|推送)到|群发|通知.{1,5}$|发送|转发|抄送",
    "change": r"开启|关掉|打开|关闭|暂停|取消|设成|设为|改为|调[成到高低]|换成|切[到换]|[升降][起到高低]|定时|打印|启动|停止|执行|(?:让|给).{1,15}(?:分钟|小时|次|档)",
    "clarify": r"另一个|另一[个位列区]|剩下的|照样|那个|那种|刚才|前面|前一条|第二[句行]也|也改成|照前|同上|它也",
}
PATTERNS = {key: re.compile(value) for key, value in CUES.items()}


def rule_tags(text: str) -> frozenset[str]:
    normalized = unicodedata.normalize("NFKC", text)
    return frozenset(key for key, pattern in PATTERNS.items() if pattern.search(normalized))


@dataclass(frozen=True)
class DependencyRidge:
    """No softmax: any number of the seven training targets may be positive."""

    idf: dict[str, float]
    terms: dict[str, int]
    weights: Matrix

    @classmethod
    def fit(cls, samples: list[tuple[str, frozenset[str]]]) -> DependencyRidge:
        documents = [r1._terms(text, 2) for text, _ in samples]
        if not samples or not all(documents) or any(tags.difference(LABELS) for _, tags in samples):
            raise ValueError("invalid dependency training sample")
        n = len(documents)
        df = Counter(t for doc in documents for t in doc)
        idf = {t: 1 + math.log((1 + n) / (1 + k)) for t, k in df.items()}
        terms = {t: i for i, t in enumerate(sorted(idf))}
        x = np.zeros((n, len(terms)))
        for i, doc in enumerate(documents):
            for term, value in r1._vector(doc, idf).items():
                x[i, terms[term]] = value
        y = np.asarray([[tag in tags for tag in LABELS] for _, tags in samples], dtype=float)
        if np.any(y.min(axis=0) == y.max(axis=0)):
            raise ValueError("each dependency needs positive and negative examples")
        return cls(idf, terms, x.T @ np.linalg.solve(x @ x.T + np.eye(n), y))

    def predict(self, text: str) -> frozenset[str] | None:
        """None is unsupported, not an empty prediction."""
        vector = r1._vector(r1._terms(text, 2), self.idf)
        if not vector:
            return None
        scores = np.asarray(list(vector.values())) @ self.weights[[self.terms[t] for t in vector]]
        if not np.isfinite(scores).all():
            return None
        return frozenset(tag for tag, score in zip(LABELS, scores, strict=True) if score >= THRESHOLD)


@dataclass(frozen=True)
class Advice:
    """A class hypothesis is independent of the outstanding dependencies."""

    task: str
    tags: frozenset[str]
    barriers: frozenset[str]

    @property
    def unresolved(self) -> frozenset[str]:
        return self.tags - {"given"}

    @property
    def shadow_task(self) -> str:
        """What would an isolated, classification-only experiment accept?"""
        return self.task if not (self.unresolved or self.barriers) else ""

    def as_dict(self) -> dict[str, object]:
        """Without trusted host evidence this experiment can never waive review."""
        return {"task": self.task, "dependencies": {k: k in self.tags for k in LABELS},
                "unresolved": sorted(self.unresolved), "shadow_task": self.shadow_task,
                "barriers": sorted(self.barriers | {"unverified_host"}),
                "requires_review": True, "execution_authorized": False}


@dataclass(frozen=True)
class Probe:
    models: gate.Models
    gap: float
    ridge: DependencyRidge

    def compare(self, text: str) -> dict[str, Advice]:
        """Only subtract from the frozen suggestion; no labels or host flags as inputs."""
        if not text.strip() or len(text) > 4096:
            return {arm: Advice("", frozenset(), frozenset({"invalid_input"})) for arm in ARMS}
        base = self.models.suggest(text, self.gap, guarded=True)
        task = base or self.models.task.predict(text).label
        veto = frozenset() if base else frozenset({"frozen_abstention"})
        rules = rule_tags(text)
        learned = self.ridge.predict(text)
        unsupported = veto if learned is not None else veto | {"unsupported"}
        tags = learned or frozenset()
        return {"frozen": Advice(task, frozenset(), veto),
                "rules": Advice(task, rules, veto),
                "ridge": Advice(task, tags, unsupported),
                "union": Advice(task, rules | tags, unsupported),
                "review_all": Advice(task, frozenset(), veto | {"review_all"})}
