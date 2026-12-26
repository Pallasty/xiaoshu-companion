"""XDM-R3C1: task and difficulty probes on v2 train/dev, never a production gate."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import resource
import subprocess
import sys
import unicodedata
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import benchmark_xacr_v2 as v2
from scripts import benchmark_xdm_r2 as r2
from scripts import benchmark_xdm_r3 as r3
from scripts.xdm_r1 import LinearTaskModel

ROOT = v2.ROOT / "benchmarks/xdm_r3c"
LAYERS = {"qwen4": (4, 8, 12, 16, 20, 24, 28, 32, 36), "muse": (5, 10, 15, 20, 26, 31, 36, 41, 46)}
FROZEN = {v2.CORPUS: "85845b51799b7ebeaa3d787af8f79e485a87aedcc2181277a3ddf09033ecf0d1",
          ROOT / "dev_rewrites.tsv": "23099cfe3dd775775304f5d66ee9c572d605ff1d3f42d3db0450372c2d6f9e75"}
SCREEN = ("task", "difficulty", "rises", "rewrite_difficulty", "same_difficulty", "both_difficulty")
Metrics = dict[str, int]


@dataclass(frozen=True)
class Corpus:
    train: list[v2.Example]
    dev: list[v2.Example]
    rewrites: list[str]

    def validate(self) -> None:
        if (len(self.train) != 144 or len(self.dev) != 36 or len(self.rewrites) != 36
                or any(c.split != "train" for c in self.train) or any(c.split != "dev" for c in self.dev)):
            raise ValueError("expected only v2 train and dev")
        seen = {c.topic for c in self.train}
        for i in range(0, len(self.dev), 3):
            group = self.dev[i:i + 3]
            topic = group[0].topic
            if (topic in seen or any(c.topic != topic for c in group)
                    or tuple(c.difficulty for c in group) != v2.LEVELS):
                raise ValueError("expected distinct ordered dev triples")
            seen.add(topic)
        texts = {"".join(unicodedata.normalize("NFKC", t).casefold().split()) for t in self.texts}
        if "" in texts or len(texts) != len(self.texts):
            raise ValueError("empty or repeated input")

    @property
    def texts(self) -> list[str]:
        return [c.inputs.text for c in self.train + self.dev] + self.rewrites


def load() -> Corpus:
    """Align rewrites by dev topic and level, not by TSV row order."""
    if any(hashlib.sha256(p.read_bytes()).hexdigest() != digest for p, digest in FROZEN.items()):
        raise ValueError("frozen scan corpus changed")
    cases = v2.load_cases()
    dev = [c for c in cases if c.split == "dev"]
    pairs: dict[tuple[str, str], str] = {}
    with (ROOT / "dev_rewrites.tsv").open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        if next(reader, None) != ["topic", *v2.LEVELS]:
            raise ValueError("invalid rewrite header")
        for topic, *texts in reader:
            for level, text in zip(v2.LEVELS, texts, strict=True):
                if (topic, level) in pairs:
                    raise ValueError("duplicate rewrite")
                pairs[topic, level] = text
    keys = [(c.topic, c.difficulty) for c in dev]
    if pairs.keys() != set(keys):
        raise ValueError("expected only dev rewrites")
    data = Corpus([c for c in cases if c.split == "train"], dev, [pairs[k] for k in keys])
    data.validate()
    return data


def metrics(dev: list[v2.Example], tasks: list[str], levels: list[str]) -> Metrics:
    """Measure the original triples separately from correlated dev rewrites."""
    n = len(dev)
    if len(tasks) != 2 * n or len(levels) != 2 * n:
        raise ValueError("misaligned predictions")
    counts = {}
    for field, predictions in (("task", tasks), ("difficulty", levels)):
        labels = [getattr(c, field) for c in dev]
        a, b = predictions[:n], predictions[n:]
        counts[field] = sum(x == y for x, y in zip(a, labels, strict=True))
        counts[f"rewrite_{field}"] = sum(x == y for x, y in zip(b, labels, strict=True))
        counts[f"same_{field}"] = sum(bool(x) and x == y for x, y in zip(a, b, strict=True))
        counts[f"both_{field}"] = sum(x == y == z for x, y, z in zip(a, b, labels, strict=True))
    counts["rises"] = sum(bool(a and b) and v2.LEVELS.index(a) < v2.LEVELS.index(b)
                          for i in range(0, n, 3) for a, b in combinations(levels[i:i + 3], 2))
    return counts


def score(data: Corpus, features: dict[str, r2.Matrix]) -> dict[str, Metrics]:
    """Fit on train only. Never pass the original or rewritten dev labels to a head."""
    data.validate()
    n = len(data.train)
    texts = data.texts[n:]
    labels = [[getattr(c, field) for c in data.train] for field in ("task", "difficulty")]
    models = [LinearTaskModel.fit(zip(data.texts[:n], y, strict=True), max_n=2) for y in labels]
    reports = {"linear_v2": metrics(data.dev, *[[m.predict(t).task for t in texts] for m in models])}
    for key, matrix in features.items():
        if len(matrix) != n + len(texts):
            raise ValueError("misaligned features")
        fit = r2.unit(matrix[:n])
        center = fit.mean(axis=0)
        fit = r2.unit(fit - center)
        held = r2.unit(r2.unit(matrix[n:]) - center)
        reports[key] = metrics(data.dev, *[r2.linear_head(fit, y, held) for y in labels])
    return reports


def screen(name: str, reports: dict[str, Metrics]) -> int | None:
    """Return the first qualifying pre-middle tap, not the maximum dev score."""
    old = json.loads(r3.native.SOURCE.with_name(f"{name}_v2.json").read_text())["dev"]["reports"]
    for key in ("linear_v2", "middle", "final"):
        ref = old[key]
        if (reports[key]["task"], reports[key]["difficulty"], reports[key]["rises"]) != (
                ref["task"]["correct"], ref["counts"]["difficulty_matches"], ref["pairs"]["difficulty_rises"]):
            raise ValueError(f"R3B dev anchor mismatch: {key}")
    for lid in LAYERS[name][:4]:
        row = reports[f"layer_{lid}"]
        if (row["difficulty"] > reports["linear_v2"]["difficulty"]
                and all(row[k] >= reports["middle"][k] - 1 for k in SCREEN)):
            return lid
    return None


def benchmark(runtime: Path, name: str) -> dict[str, Any]:
    data = load()
    layers = LAYERS[name]
    raw = r3.extract(runtime, name, data.texts, layers=layers)
    features, stats = r3.unpack(name, raw, len(data.texts), layers=layers)
    del raw
    if stats["tap_index"] != layers[4] or any(np.array_equal(a, b) for a, b in combinations(features.values(), 2)):
        raise ValueError("unexpected middle or repeated layer matrix")
    reports = score(data, features)
    candidate = screen(name, reports)
    order = ["linear_v2", *("middle" if i == layers[4] else f"layer_{i}" for i in layers), "final"]
    return {"benchmark": "xdm-r3c1", "model": name, "split": "dev", "layers": list(layers),
            "sha256": {str(p.relative_to(v2.ROOT)): h for p, h in FROZEN.items()},
            "extraction": stats, "reports": {key: reports[key] for key in order}, "shallow_candidate": candidate}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=r3.native.DEFAULT_RUNTIME)
    parser.add_argument("--model", required=True, choices=LAYERS)
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    print(json.dumps(benchmark(args.runtime, args.model), indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        sys.exit(f"R3C1 failed: {exc}")
