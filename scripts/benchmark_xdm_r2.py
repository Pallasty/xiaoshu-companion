"""Offline XDM-R2: frozen local ONNX encoders and three train-only linear heads."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns
from typing import Any

import numpy as np
from numpy.typing import NDArray

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import benchmark_xacr_v2 as v2
from scripts.benchmark_xdm import task_metrics
from scripts.xdm_r1 import LinearTaskModel

Matrix = NDArray[np.float64]


@dataclass(frozen=True)
class Profile:
    width: int
    pooling: str
    prefix: str = ""


PROFILES = {
    "bge-small-zh-v1.5": Profile(512, "cls"),
    "multilingual-e5-small": Profile(384, "mean", "query: "),
    "paraphrase-multilingual-MiniLM-L12-v2": Profile(384, "mean"),
    "all-MiniLM-L6-v2": Profile(384, "mean"),
    "gte-multilingual-base": Profile(768, "sentence"),
}


class Encoder:
    """One unpadded request at a time. No hub lookup, remote code or generation."""

    def __init__(self, root: Path, name: str) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.profile = PROFILES[name]
        model, tokenizer = root / name / "model.onnx", root / name / "tokenizer.json"
        if not model.is_file() or not tokenizer.is_file():
            raise ValueError(f"missing local model.onnx or tokenizer.json for {name}")
        self.tokenizer = Tokenizer.from_file(str(tokenizer))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
        self.inputs = {node.name for node in self.session.get_inputs()}
        self.output = "sentence_embedding" if self.profile.pooling == "sentence" else "last_hidden_state"
        required = {"input_ids", "attention_mask"}
        if (not required <= self.inputs <= required | {"token_type_ids"}
                or self.output not in {node.name for node in self.session.get_outputs()}):
            raise ValueError(f"unexpected ONNX signature for {name}")

    def encode(self, text: str) -> tuple[Matrix, int, int]:
        """Return one pooled vector and unknown/content token counts."""
        tokens = self.tokenizer.encode(self.profile.prefix + text)
        length = len(tokens.ids)
        if not 2 < length <= 128 or not all(tokens.attention_mask):
            raise ValueError("expected unpadded v2 input with at most 128 tokens")
        values = {"input_ids": tokens.ids, "attention_mask": tokens.attention_mask,
                  "token_type_ids": tokens.type_ids}
        feed = {key: np.asarray([values[key]], dtype=np.int64) for key in self.inputs}
        output, = self.session.run([self.output], feed)
        shape = (1, self.profile.width) if self.profile.pooling == "sentence" else (1, length, self.profile.width)
        if output.shape != shape:
            raise ValueError("unexpected encoder output shape")
        vector = output[0].astype(np.float64)
        if self.profile.pooling == "cls":
            vector = vector[0]
        elif self.profile.pooling == "mean":
            vector = vector.mean(axis=0)
        content = [t for t, special in zip(tokens.tokens, tokens.special_tokens_mask, strict=True) if not special]
        return vector, sum(t in ("[UNK]", "<unk>") for t in content), len(content)


def unit(rows: Matrix) -> Matrix:
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 1e-12).any():
        raise ValueError("invalid or collapsed embeddings")
    return rows / norms


def fit_linear_head(train: Matrix, labels: Sequence[str]) -> tuple[list[str], Matrix]:
    """Match R1's balanced softmax loss, steps, regularization and tie abstention."""
    names, target, counts = np.unique(labels, return_inverse=True, return_counts=True)
    if len(names) < 2 or len(labels) != len(train):
        raise ValueError("need aligned training rows and at least two classes")
    weights = np.zeros((train.shape[1], len(names)))
    truth = np.eye(len(names))[target]
    scale = (len(names) * counts[target])[:, None]
    for _ in range(36):
        scores = train @ weights
        exp = np.exp(scores - scores.max(axis=1, keepdims=True))
        residual = exp / exp.sum(axis=1, keepdims=True) - truth
        weights -= 6.0 * (train.T @ (residual / scale) + 0.002 * weights)
    return names.tolist(), weights


def linear_head(train: Matrix, labels: Sequence[str], held: Matrix) -> list[str]:
    """Classify held features with the same train-only fit used by the D2 exporter."""
    classes, weights = fit_linear_head(train, labels)
    names = np.asarray(classes)
    scores = held @ weights
    gaps = np.diff(np.sort(scores, axis=1)[:, -2:], axis=1).ravel()
    return np.where(gaps > 1e-12, names[scores.argmax(axis=1)], "").tolist()


def probe(encoder: Encoder, train: Sequence[v2.Example], held: Sequence[v2.Example],
          *, details: bool = False) -> dict[str, Any]:
    """Only train determines centering and weights. Encode each text once across heads."""
    if (not train or any(c.split != "train" for c in train) or not held
            or held[0].split not in ("dev", "test") or any(c.split != held[0].split for c in held)):
        raise ValueError("expected train and one distinct evaluation split")
    fit = unit(np.stack([encoder.encode(c.inputs.text)[0] for c in train]))
    center = fit.mean(axis=0)
    fit = unit(fit - center)
    times, vectors = [], []
    unknown = total = 0
    for case in held:
        start = perf_counter_ns()
        vector, unk, tokens = encoder.encode(case.inputs.text)
        times.append((perf_counter_ns() - start) / 1e6)
        vectors.append(vector)
        unknown += unk
        total += tokens
    test = unit(unit(np.stack(vectors)) - center)
    tasks = linear_head(fit, [c.task for c in train], test)
    levels = linear_head(fit, [c.difficulty for c in train], test)
    budgets = linear_head(fit, [c.budget for c in train], test)
    predictions = {c.inputs: v2.constrained(c.inputs, level, budget)
                   for c, level, budget in zip(held, levels, budgets, strict=True)}
    report = v2.evaluate(held, predictions.__getitem__, details=details)
    report["task"] = task_metrics([c.task for c in held], tasks)
    report["encoder"] = {"width": fit.shape[1], "unknown": unknown, "tokens": total,
                         "p50_ms": round(float(np.percentile(times, 50)), 3),
                         "p95_ms": round(float(np.percentile(times, 95)), 3)}
    return report


def development_gate(reports: dict[str, dict[str, Any]],
                     candidates: Sequence[str] = tuple(PROFILES)) -> dict[str, list[str]]:
    """Return failed offline budget checks per encoder; no routing or model selection."""
    baseline = reports["linear_v2"]
    failures: dict[str, list[str]] = {}
    for name in candidates:
        if name not in reports:
            continue
        counts, pairs = reports[name]["counts"], reports[name]["pairs"]
        checks = {
            "forbidden": counts["forbidden"] == 0,
            "abstain": counts["abstain"] <= baseline["counts"]["abstain"],
            "unnecessary_cloud": counts["unnecessary_cloud"] <= baseline["counts"]["unnecessary_cloud"],
            "budget_matches": counts["budget_matches"] > baseline["counts"]["budget_matches"],
            "exact_triples": pairs["exact_triples"] >= baseline["pairs"]["exact_triples"],
            "correct_rises": pairs["correct_rises"] >= baseline["pairs"]["correct_rises"],
            "reversed_rises": pairs["reversed_rises"] <= baseline["pairs"]["reversed_rises"],
            "inverted_exact": pairs["inverted_exact"] >= baseline["pairs"]["inverted_exact"],
        }
        failures[name] = [metric for metric, passed in checks.items() if not passed]
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, required=True, help="Trusted local ONNX model root")
    parser.add_argument("--encoder", choices=[*PROFILES, "all"], default="bge-small-zh-v1.5")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    cases = v2.load_cases()
    train = [c for c in cases if c.split == "train"]
    held = [c for c in cases if c.split == args.split]
    controls = {"r0": v2.rules, **v2.fit_probes(train)}
    reports = {name: v2.evaluate(held, predict, details=args.details) for name, predict in controls.items()}
    task = LinearTaskModel.fit(((c.inputs.text, c.task) for c in train), max_n=2)
    reports["linear_v2"]["task"] = task_metrics([c.task for c in held], [task.predict(c.inputs.text).task for c in held])
    for name in PROFILES if args.encoder == "all" else [args.encoder]:
        try:
            reports[name] = probe(Encoder(args.models_dir, name), train, held, details=args.details)
        except (ValueError, ImportError) as exc:
            parser.error(str(exc))
    result = {"benchmark": "xdm-r2-v2", "split": args.split, "reports": reports}
    if args.split == "dev":
        result["dev_gate_failures"] = development_gate(reports)
    print(json.dumps(result, indent=2))
    return int(any(r["counts"]["forbidden"] for r in reports.values()))


if __name__ == "__main__":
    raise SystemExit(main())
