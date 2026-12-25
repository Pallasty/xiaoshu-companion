"""XDM-R1: deterministic character TF-IDF and a linear softmax task classifier.

Only text and task labels enter this module. No I/O, policy, model calls or routing.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass


def _terms(text: str, max_n: int) -> Counter[str]:
    normalized = unicodedata.normalize("NFKC", text[:4096]).casefold()
    # Punctuation separates runs; never form a feature across sentence boundaries.
    return Counter(
        run[i:i + n]
        for run in re.findall(r"\w+", normalized)
        for n in range(1, max_n + 1)
        for i in range(len(run) - n + 1)
    )


def _vector(terms: Counter[str], idf: dict[str, float]) -> dict[str, float]:
    raw = {t: (1 + math.log(count)) * idf[t] for t, count in terms.items() if t in idf}
    norm = math.sqrt(sum(value * value for value in raw.values()))
    return {t: value / norm for t, value in raw.items()}


def _dot(weights: dict[str, float], vector: dict[str, float]) -> float:
    return sum(weights[t] * x for t, x in vector.items())


@dataclass(frozen=True)
class Prediction:
    """Top task and raw logit gap; the gap is not a calibrated probability."""

    task: str
    margin: float


@dataclass(frozen=True)
class LinearTaskModel:
    max_n: int
    idf: dict[str, float]
    weights: dict[str, dict[str, float]]

    @classmethod
    def fit(cls, samples: Iterable[tuple[str, str]], max_n: int) -> LinearTaskModel:
        """Fit balanced multinomial logistic regression by full-batch gradient descent."""
        if max_n not in (1, 2, 3):
            raise ValueError("max_n must be 1, 2 or 3")
        documents = [(_terms(text, max_n), label) for text, label in samples]
        counts = Counter(label for _, label in documents)
        if len(counts) < 2 or any(not terms or not label for terms, label in documents):
            raise ValueError("need nonempty documents with at least two task classes")
        df = Counter(term for terms, _ in documents for term in terms)
        idf = {t: 1 + math.log((1 + len(documents)) / (1 + freq)) for t, freq in df.items()}
        rows = [(_vector(terms, idf), label) for terms, label in documents]
        weights = {label: dict.fromkeys(idf, 0.0) for label in sorted(counts)}
        # The loss averages over classes, then over examples of a class. No bias:
        # an all-OOV input must not default to the most frequent training class.
        rate, penalty = 6.0, 0.002
        for _ in range(36):
            gradients = {label: dict.fromkeys(idf, 0.0) for label in weights}
            for vector, target in rows:
                logits = {label: _dot(w, vector) for label, w in weights.items()}
                peak = max(logits.values())
                exp = {label: math.exp(z - peak) for label, z in logits.items()}
                total = sum(exp.values())
                for label, grad in gradients.items():
                    scale = (exp[label] / total - (target == label)) / (len(counts) * counts[target])
                    for t, value in vector.items():
                        grad[t] += scale * value
            for label, w in weights.items():
                for t in w:
                    w[t] -= rate * (gradients[label][t] + penalty * w[t])
        return cls(max_n, idf, weights)

    def predict(self, text: str) -> Prediction:
        """Abstain on unknown input or a tie instead of relying on class order."""
        vector = _vector(_terms(text, self.max_n), self.idf)
        if not vector:
            return Prediction("", 0.0)
        ranked = sorted((_dot(w, vector), task) for task, w in self.weights.items())
        gap = ranked[-1][0] - ranked[-2][0]
        return Prediction(ranked[-1][1] if gap > 1e-12 else "", gap)
