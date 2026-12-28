"""Opt-in loopback-only D3D2B2D collection. Default action just previews the plan."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from scripts.benchmark_xdm_r4c3dag import ROOT
from scripts.collect_xdm_r4d3d2a import Transport, _parse, local_qwen4
from scripts.xdm_r4d3d2b2d import PINS, Case, design, payload


def manifest(cases: tuple[Case, ...]) -> dict[str, Any]:
    requests = [(arm, payload(c, arm)) for c in cases for arm in c.arms]
    raw = json.dumps([PINS, requests], sort_keys=True).encode()
    return {"plan": hashlib.sha256(raw).hexdigest(), "tasks": len(cases), "calls": len(requests)}


def capture(cases: tuple[Case, ...], build: str, send: Transport) -> Iterator[str]:
    """Single pass; no retries and no exception text or intermediate reasoning saved."""
    run, fingerprint = uuid.uuid4().hex, manifest(cases)["plan"]
    seq = 0
    for case in cases:
        for arm in case.arms:
            request = payload(case, arm)
            answer = inputs = outputs = None
            start = time.monotonic_ns()
            try:
                reason, answer, inputs, outputs = _parse(send(request))
            except TimeoutError:
                reason = "timeout"
            except (OSError, http.client.HTTPException):
                reason = "transport"
            except ValueError:
                reason = "response"
            elapsed = max(1, (time.monotonic_ns() - start + 999_999) // 1_000_000)
            yield json.dumps({"run": run, "build": build, "plan": fingerprint, "seq": seq,
                              "task": case.task.task_id, "arm": arm, "reason": reason, "answer": answer,
                              "latency_ms": elapsed, "prompt_tokens": inputs, "completion_tokens": outputs},
                             ensure_ascii=False)
            seq += 1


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
