"""Offline text analogue of improved Fisher vectors; no model, router or service access."""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import benchmark_xdm_r3d2 as d2
from scripts import xdm_r1 as r1
from scripts.benchmark_xdm_r2 import Matrix, linear_head


@dataclass(frozen=True)
class Mixture:
    """Diagonal Gaussian mixture fitted exclusively to local training descriptors."""

    prior: Matrix
    center: Matrix
    variance: Matrix

    def posterior(self, x: Matrix) -> Matrix:
        """Compute responsibilities without exponentiating unshifted log scores."""
        delta = x[:, None, :] - self.center
        logits = np.log(self.prior) - 0.5 * (np.log(self.variance) + delta**2 / self.variance).sum(axis=2)
        weights = np.exp(logits - logits.max(axis=1, keepdims=True))
        return weights / weights.sum(axis=1, keepdims=True)

    @classmethod
    def fit(cls, train: Matrix) -> Mixture:
        """Run fixed-seed EM with a variance floor; reject degenerate components."""
        if train.ndim != 2 or len(train) < 8 or not train.shape[1] or not np.isfinite(train).all():
            raise ValueError("invalid local descriptors")
        means = train[np.random.default_rng(16).choice(len(train), size=8, replace=False)]
        mix = cls(np.full(8, 1 / 8), means, np.maximum(train.var(axis=0), 1e-3) + np.zeros_like(means))
        for _ in range(10):
            weights = mix.posterior(train)
            count = weights.sum(axis=0)
            if not np.isfinite(count).all() or count.min() < 1e-8:
                raise ValueError("empty mixture component")
            means = (weights.T @ train) / count[:, None]
            variance = (weights.T @ (train**2)) / count[:, None] - means**2
            mix = cls(count / len(train), means, np.maximum(variance, 1e-3))
        return mix

    def encode(self, x: Matrix) -> Matrix:
        """Concatenate first/second moments, signed square root and L2 normalization."""
        if not len(x):
            return np.zeros(2 * self.center.size)
        normed = (x[:, None, :] - self.center) / np.sqrt(self.variance)
        scale = self.posterior(x)[:, :, None] / (len(x) * np.sqrt(self.prior[:, None]))
        first = (scale * normed).sum(axis=0)
        second = (scale * (normed**2 - 1)).sum(axis=0) / np.sqrt(2)
        v = np.concatenate((first, second)).ravel()
        v = np.sign(v) * np.sqrt(np.abs(v))
        if not np.isfinite(v).all():
            raise ValueError("nonfinite Fisher vector")
        return v / max(float(np.linalg.norm(v)), 1e-12)


def ridge(train: Matrix, labels: list[str], held: Matrix) -> list[str]:
    """Balanced one-hot ridge in the dual, lambda=1, no intercept, abstain on ties."""
    names, target, counts = np.unique(labels, return_inverse=True, return_counts=True)
    if len(labels) != len(train) or len(names) < 2 or not np.isfinite(train).all() or not np.isfinite(held).all():
        raise ValueError("invalid ridge inputs")
    root = np.sqrt(len(train) / (len(names) * counts[target]))[:, None]
    design = train * root
    coefficients = np.linalg.solve(design @ design.T + np.eye(len(train)), np.eye(len(names))[target] * root)
    scores = (held @ design.T) @ coefficients
    gaps = np.diff(np.sort(scores, axis=1)[:, -2:], axis=1).ravel()
    return np.where(gaps > 1e-12, names[scores.argmax(axis=1)], "").tolist()


def representations(model: r1.LinearTaskModel, train: list[str], held: list[str]) -> dict[str, Matrix]:
    """Use train-only R1 IDF for both full texts and five-character local windows."""
    if not train or not held or set(train).intersection(held):
        raise ValueError("expected disjoint training and held texts")
    vocabulary = sorted(model.idf)
    positions = {term: i for i, term in enumerate(vocabulary)}
    projection = np.random.default_rng(42).choice([-1., 1.], size=(len(vocabulary), 32)) / np.sqrt(32)
    texts = train + held
    tfidf = np.zeros((len(texts), len(vocabulary)))
    windows = []
    for i, text in enumerate(texts):
        for term, weight in r1._vector(r1._terms(text, 2), model.idf).items():
            tfidf[i, positions[term]] = weight
        local = []
        for run in re.findall(r"\w+", unicodedata.normalize("NFKC", text[:4096]).casefold()):
            for pos in range(len(run)):
                terms = r1._terms(run[max(0, pos - 2):pos + 3], 2)
                vector = r1._vector(terms, model.idf)
                if vector:
                    local.append(sum(projection[positions[k]] * w for k, w in vector.items()))
        windows.append(np.asarray(local).reshape(-1, 32))
    mix = Mixture.fit(np.concatenate(windows[:len(train)]))
    return {"tfidf": tfidf, "fisher": np.stack([mix.encode(x) for x in windows])}


def score(predicted: list[str], truth: list[str], *, tool: bool) -> dict[str, int]:
    pairs = list(zip(truth, predicted, strict=True))
    result = {"correct": sum(a == b for a, b in pairs), "held": len(truth), "abstain": predicted.count("")}
    if tool:
        private = {"PERSONAL_MEMORY", "HOME_READ"}
        result["private_to_public"] = sum(a in private and b == "PUBLIC_LOOKUP" for a, b in pairs)
        result["false_action"] = sum(a != "ACTION_REQUEST" and b == "ACTION_REQUEST" for a, b in pairs)
        result["missed_action"] = sum(a == "ACTION_REQUEST" and b != "ACTION_REQUEST" for a, b in pairs)
    return result


def overlap(light: list[str], qwen: list[str], truth: list[str]) -> dict[str, int]:
    """Describe paired errors, not an oracle routing policy."""
    counts = dict.fromkeys(("both_correct", "ridge_only", "qwen_only", "both_wrong", "same_wrong"), 0)
    for a, b, gold in zip(light, qwen, truth, strict=True):
        if a == gold and b == gold:
            counts["both_correct"] += 1
        elif a == gold:
            counts["ridge_only"] += 1
        elif b == gold:
            counts["qwen_only"] += 1
        else:
            counts["both_wrong"] += 1
            counts["same_wrong"] += int(a == b)
    return counts


def benchmark(qwen: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Apply the two-by-two ablation to frozen C1+/C2+; never tune on the held rows."""
    inputs, held, train_labels, truth = d2.corpus()
    prior = json.loads((d2.ROOT / "qwen4.json").read_bytes())
    results = {}
    for key in d2.HEADS:
        tool = key == "flat_tool"
        train, tests = (inputs[144:], held[72:]) if tool else (inputs[:144], held[:72])
        labels = train_labels[key]
        model = r1.LinearTaskModel.fit(zip(train, labels, strict=True), max_n=2)
        original = [model.predict(t).task for t in tests]
        outcomes: dict[str, Any] = {}
        for name, matrix in representations(model, train, tests).items():
            for method in (linear_head, ridge):
                predicted = method(matrix[:len(train)], labels, matrix[len(train):])
                if name == "tfidf" and method is linear_head and predicted != original:
                    raise ValueError("R1 predictions changed")
                tag = name + ("_ridge" if method is ridge else "_softmax")
                outcomes[tag] = {"width": matrix.shape[1], **score(predicted, truth[key], tool=tool)}
                if tag == "tfidf_ridge" and qwen is not None:
                    subset = qwen[72:] if tool else qwen[:72]
                    paired = overlap(predicted, [r[key] for r in subset], truth[key])
                    if paired["both_correct"] + paired["qwen_only"] != prior["decisions"][key]["correct"]:
                        raise ValueError("unexpected Qwen reference")
                    outcomes[tag]["paired"] = paired
        results[key] = {"qwen16_prior_correct": prior["decisions"][key]["correct"], "heads": outcomes}
    return {"benchmark": "xdm-fisher-text-v1", "corpus_sha256": prior["corpus_sha256"], "results": results}


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2, allow_nan=False))
