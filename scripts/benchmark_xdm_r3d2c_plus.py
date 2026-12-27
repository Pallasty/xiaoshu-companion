"""D2C+: measure PLE page requests and bounded hints on the isolated CPU graph."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import resource
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import benchmark_xdm_fisher as fisher
from scripts import benchmark_xdm_r3d2c as base
from scripts.benchmark_xdm_r3d2c import Record, d1, d2, native

ROOT = base.ROOT.with_name("xdm_r3d2c_plus")
MODES = ("native", "off", "cap", "warm")
ORDER = (*MODES, *reversed(MODES))
LONG = [
    "小舒，按时间顺序整理这份清单，不执行操作：周三整理书房，周一买牛奶，周五去博物馆。请用中文列出。",
    "Review this short note in English, without searching: the wind dropped at dawn, then the sun came out. Rewrite it in a calm tone and explain the changes in two sentences.",
    "根据给定材料做比较：甲车每小时行驶六十公里，乙车每小时行驶八十公里，两车同时出发，三小时后相距多少？",
    "Please summarize this schedule, no actions: morning train to the lake, afternoon walk, evening concert. 把上面的日程整理成一段中英双语摘要。",
]


def command(cpu: Path, models: Path, bundle: Path) -> list[str]:
    pin = json.loads((base.ROOT / "qwen4.json").read_bytes())["heads_sha256"]
    native.build(cpu / "src", cpu / "build/bin", cpu / "classifier", probe=base.ROOT / "measure.cpp",
                 libraries=("-lcrypto",))
    return d2.command(cpu, models, bundle, pin)


def run_arm(cmd: list[str], mode: str) -> Record:
    if mode not in MODES:
        raise ValueError("unknown working-set mode")
    options = {"XDM_PREFIX_16": "1", "XDM_D2C_SKIP": "1", "XDM_D2C_DEMAND": "1", "XDM_WS": mode}
    index = cmd.index("--chdir")
    args = cmd[:index] + [arg for k, v in options.items() for arg in ("--setenv", k, v)] + cmd[index:]
    texts = d2.corpus()[1]
    request = {"texts": [d1.PROMPTS[1]] + texts + texts[:1] + LONG * 2,
               "audit": d1.PROMPTS + d1.PROMPTS[:1], "shards": d2.SHARDS}
    print(f"D2C+: {mode}", file=sys.stderr, flush=True)
    proc = subprocess.run(args, input=json.dumps(request), text=True, capture_output=True, timeout=1200)
    lines = proc.stderr.splitlines()
    if proc.returncode:
        raise RuntimeError(f"worker failed {proc.returncode}: {lines[-2:]}")
    result = json.loads(proc.stdout)
    result["pages"] = [[int(x) for x in line.split()[1:]] for line in lines if line.startswith("XDM_WS ")]
    return result


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def page_stats(mode: str, pages: list[list[int]], tokens: list[int]) -> Record:
    """Count requested pages (including rows spanning two pages), not physical I/O."""
    if mode not in MODES or len(pages) != 134 or len(tokens) != 130:
        raise ValueError("missing PLE trace")
    previous = seen = 0
    shape = None
    for sample, n in zip(pages, tokens + [2, 16, 36, 2], strict=True):
        count, page, width, rows, unique, total, needed, fresh, cumulative, hints = sample
        if (count != n or not 1 <= n <= 64 or rows <= 0 or rows % n or page <= 0 or width <= 0
                or not 1 <= unique <= rows or not max(unique, seen) <= total <= seen + unique
                or not 0 <= fresh <= needed or cumulative != previous + fresh or not 1 <= needed <= cumulative
                or unique * width > needed * page or needed > unique * (1 + math.ceil(width / page))):
            raise ValueError("invalid PLE coverage or cumulative counter")
        current = (page, width, rows // n)
        if shape is not None and current != shape:
            raise ValueError("changing PLE shape")
        shape, previous, seen = current, cumulative, total
        expected = {"off": 0, "cap": min(64, fresh)}.get(mode, needed)
        if hints != expected:
            raise ValueError("hint budget mismatch")
    if any(pages[i][7] or pages[i][5] != pages[i-1][5] for i in (121, 126, 127, 128, 129)):
        raise ValueError("replay requested previously unseen pages")
    timed = pages[:130]
    return {"page_bytes": page, "row_bytes": width, "heads": rows // n,
            "lookups": sum(p[3] for p in timed), "unique_rows": timed[-1][5],
            "page_requests": sum(p[6] for p in timed), "unique_pages": timed[-1][8],
            "hint_pages": sum(p[9] for p in timed), "curve_pages": [timed[i-1][8] for i in (1, 61, 121, 126, 130)],
            "trace_sha256": digest([p[:-1] for p in pages])}


def validate(data: Record, mode: str, truth: dict[str, list[str]], prior: Record) -> tuple[Record, Record]:
    """Compare the frozen D2C observations first, then check longer prompts and replays."""
    if len(data["rows"]) != 130 or len(data["decisions"]) != 130:
        raise ValueError("bad working-set sample count")
    original = {**data, "rows": data["rows"][:122], "decisions": data["decisions"][:122]}
    if digest(base.evidence(original, truth)) != prior["paired_sha256"]:
        raise ValueError("changed D2C evidence")
    extra = []
    for row, label in zip(data["rows"][122:], data["decisions"][122:], strict=True):
        if (not base.DIGEST.fullmatch(row["feature"]) or label["execution_authorized"] is not False
                or set(label) != {*d2.HEADS, "execution_authorized", "scores"} or set(label["scores"]) != set(d2.HEADS)
                or not 0 < row["ms"] < math.inf or not 17 <= row["tokens"] <= 64):
            raise ValueError("invalid extended result")
        for k, size in zip(d2.HEADS, (6, 3, 7), strict=True):
            if len(label["scores"][k]) != size or not all(map(math.isfinite, label["scores"][k])):
                raise ValueError("invalid extended scores")
        extra.append((row["tokens"], row["feature"], label))
    if extra[:4] != extra[4:]:
        raise ValueError("long replay mismatch")
    stats = page_stats(mode, data["pages"], [r["tokens"] for r in data["rows"]])
    names = hashlib.sha256("\n".join(sorted(data["weights"])).encode()).hexdigest()
    inventory = json.loads((d2.ROOT / "qwen4.json").read_bytes())["inventory"]
    if names != inventory["source_names_sha256"] or sum(data["weights"].values()) != inventory["keep_bytes"]:
        raise ValueError("unexpected bindings")
    metrics = base.metrics("select_demand", original, data["weights"])
    if not 0 <= data["warm_ms"] < math.inf or (data["warm_ms"] > 0) != (mode == "warm"):
        raise ValueError("wrong preheat mode")
    curve = data["curve"]
    points = ("0", "1", "61", "121", "126", "130")
    if set(curve) != set(points):
        raise ValueError("missing memory sample")
    for point in curve.values():
        if not (0 < point["pss_kib"] <= point["rss_kib"] and 0 <= point["ple_kib"] <= point["rss_kib"]):
            raise ValueError("invalid residency")
    for counter in ("minor", "major"):
        stages = [data["loaded"][counter], curve["0"][counter], curve["1"][counter], data["after"][counter]]
        if stages != sorted(stages):
            raise ValueError("inconsistent warmup faults")
        metrics[counter + "_after_load"] = [b - a for a, b in zip(stages, stages[1:])]
    metrics.update({"warm_ms": round(data["warm_ms"], 3), "hint_pages": stats.pop("hint_pages"),
                    "long_ms": [round(r["ms"], 3) for r in data["rows"][122:]],
                    "curve": {k: [curve[i][k] for i in points] for k in ("pss_kib", "rss_kib", "ple_kib")}})
    stats.update({"long_tokens": [r[0] for r in extra[:4]], "extended_sha256": digest(extra)})
    return stats, metrics


def candidates(rounds: list[Record]) -> list[str]:
    """Only screen for replication; never authorize deployment."""
    if len(rounds) != 2 or any(set(r) != set(MODES) for r in rounds):
        raise ValueError("missing round or arm")
    result = []
    for mode in MODES[1:]:
        for record in rounds:
            gaps = [record[mode][k] - record["native"][k] for k in ("peak_kib", "first_prefill_ms", "p95_ms")]
            if not (max(gaps) <= 0 and min(gaps) < 0):
                break
        else:
            result.append(mode)
    return result


def report(runs: list[tuple[str, Record]]) -> Record:
    prior = json.loads((base.ROOT / "qwen4.json").read_bytes())
    if tuple(mode for mode, _ in runs) != ORDER:
        raise ValueError("invalid run order")
    truth = d2.corpus()[3]
    rounds: list[Record] = [{}, {}]
    baseline = None
    for i, (mode, run) in enumerate(runs):
        stats, result = validate(run, mode, truth, prior)
        if baseline is not None and stats != baseline:
            raise ValueError("unpaired working set or extended predictions")
        baseline = stats
        rounds[i // len(MODES)][mode] = result
    light = fisher.benchmark(runs[0][1]["decisions"][1:121])
    overlap = {k: item["heads"]["tfidf_ridge"].pop("paired") for k, item in light["results"].items()}
    if light != json.loads((ROOT / "fisher.json").read_bytes()):
        raise ValueError("light baseline changed")
    return {"benchmark": "xdm-r3d2c-plus", "d2c_sha256": prior["paired_sha256"], "stats": baseline,
            "paired_light": overlap,
            "milestones": [0, 1, 61, 121, 126, 130], "rounds": rounds, "replicate_only": candidates(rounds)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=native.DEFAULT_RUNTIME)
    parser.add_argument("--heads", type=Path, default=d2.ROOT / "heads.local.json")
    args = parser.parse_args()
    root = args.runtime.resolve()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory(prefix="xdm-ple-") as tmp:
        cpu = Path(tmp) / "cpu"
        subprocess.run(["bash", d1.ROOT / "build.sh", root / "src/llama.cpp", cpu, "d2c-plus"],
                       stdout=sys.stderr, check=True, timeout=1800)
        cmd = command(cpu, root / "models", args.heads)
        base.verify(cmd, args.heads, json.loads((base.ROOT / "qwen4.json").read_bytes())["heads_sha256"])
        result = report([(mode, run_arm(cmd, mode)) for mode in ORDER])
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
