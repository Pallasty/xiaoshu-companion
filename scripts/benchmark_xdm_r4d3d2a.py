"""D3D2A offline self-check, plan preview, explicit local capture, or strict replay."""

from __future__ import annotations

import argparse
import json
import os
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

from scripts.benchmark_xdm_r4c3dag import ROOT
from scripts.collect_xdm_r4d3d2a import capture, local_qwen4, plan, score
from scripts.xdm_r4d3d2a import BOOKS, PINS, Case, Pair, partitions, schedule


def _controls(cases: tuple[Case, ...], pairs: tuple[Pair, ...], split: str) -> dict[str, int]:
    """End-to-end synthetic traces exercise both orientations; no HTTP or real timing results."""
    by_prompt = {c.task.prompt: c for c in cases}
    totals = {}
    for expected in ("gain", "regression"):
        def send(body: dict[str, Any]) -> dict[str, Any]:
            case = by_prompt[body["messages"][0]["content"]]
            on = body["chat_template_kwargs"]["enable_thinking"]
            content = case.good if on == (expected == "gain") else case.bad
            message = {"role": "assistant", "content": "<think></think>" + content if on else content}
            return {"model": "qwen4", "choices": [{"message": message, "finish_reason": "stop"}]}

        lines = capture(pairs, split, "synthetic", "0" * 32, send)
        result = score(pairs, split, "synthetic", lines)
        if result["cells"][expected] != len(pairs):
            raise ValueError(f"control mismatch: {split} {expected}")
        totals[expected] = result["cells"][expected]
    return totals


def report() -> dict[str, Any]:
    data = partitions()
    summary = {}
    for split, cases in data.items():
        pairs = schedule(data, split)
        summary[split] = {**plan(pairs, split), "sources": len({c.source for c in cases}),
                          "families": dict(Counter(c.task.family for c in cases)),
                          "first": dict(Counter(p.first for p in pairs)),
                          "verified_controls": _controls(cases, pairs, split)}
    pilot = schedule(data, "pilot")
    return {"mode": "synthetic_transport_only", "contract_pass": True, "pins": PINS,
            "partitions": summary, "pilot_subset": plan(pilot, "pilot"),
            "unique_tasks": sum(len(cases) for cases in data.values())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for option in ("--plan", "--collect", "--replay"):
        mode.add_argument(option, choices=(*BOOKS, "pilot"))
    parser.add_argument("--build", help="operator-supplied model/server/template version")
    parser.add_argument("--trace", type=Path, help="private JSONL outside the repository")
    parser.add_argument("--allow-local-qwen4", action="store_true")
    args = parser.parse_args()
    if bool(args.collect) != args.allow_local_qwen4:
        parser.error("only --collect requires --allow-local-qwen4")
    if args.collect or args.replay:
        if not args.build or not args.trace:
            parser.error("--build and --trace are required for capture and replay")
        if args.trace.resolve().is_relative_to(ROOT.resolve()):
            parser.error("keep traces outside the project")
    elif args.build is not None or args.trace is not None:
        parser.error("unexpected trace options")

    split = args.plan or args.collect or args.replay
    if not split:
        output = report()
    else:
        pairs = schedule(partitions(), split)
        output = plan(pairs, split)
        try:
            if args.collect:
                run = uuid.uuid4().hex
                lines = capture(pairs, split, args.build, run, local_qwen4)
                fd = os.open(args.trace, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as stream:
                    for line in lines:
                        print(line, file=stream, flush=True)
                output.update(run=run, build=args.build)
            elif args.replay:
                with args.trace.open(encoding="utf-8") as stream:
                    output = score(pairs, split, args.build, stream)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    print(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
