"""Opt-in loopback-only D3D2B2D collection. Default action just previews the plan."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from scripts.benchmark_xdm_r4c3dag import ROOT
from scripts.collect_xdm_r4d3d2a import Transport, local_qwen4
from scripts.xdm_r4d3d_trace import capture_steps
from scripts.xdm_r4d3d2b2d import PINS, Case, design, payload


def manifest(cases: tuple[Case, ...]) -> dict[str, Any]:
    requests = [(arm, payload(c, arm)) for c in cases for arm in c.arms]
    raw = json.dumps([PINS, requests], sort_keys=True).encode()
    return {"plan": hashlib.sha256(raw).hexdigest(), "tasks": len(cases), "calls": len(requests)}


def capture(cases: tuple[Case, ...], build: str, send: Transport) -> Iterator[str]:
    """Single pass; no retries and no exception text or intermediate reasoning saved."""
    steps = ((c.task.task_id, arm, payload(c, arm)) for c in cases for arm in c.arms)
    yield from capture_steps(steps, manifest(cases)["plan"], build, send)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path, help="new private JSONL outside repository")
    parser.add_argument("--build")
    parser.add_argument("--allow-local-qwen4", action="store_true")
    args = parser.parse_args()
    cases = design()
    info = manifest(cases)
    if args.collect is None:
        if args.allow_local_qwen4 or args.build is not None:
            parser.error("capture options require --collect")
    else:
        if (not args.allow_local_qwen4 or not re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", args.build or "")
                or args.collect.resolve().is_relative_to(ROOT.resolve())):
            parser.error("capture requires local consent, a build identifier and an external trace")
        fd = os.open(args.collect, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as trace:
            for line in capture(cases, args.build, local_qwen4):
                print(line, file=trace, flush=True)
                info["run"] = json.loads(line)["run"]
        info["build"] = args.build
    print(json.dumps(info, sort_keys=True))


if __name__ == "__main__":
    main()
