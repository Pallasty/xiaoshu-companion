"""Shared single-pass private trace format for D3D2 pressure and evaluation runs."""

from __future__ import annotations

import http.client
import json
import re
import time
import uuid
from collections.abc import Iterable, Iterator
from itertools import zip_longest
from typing import Any

from scripts.collect_xdm_r4d3d2a import OUTCOMES, Transport, _final, _parse, _tokens
from scripts.xdm_r4d3d1 import _decode

FIELDS = {"run", "build", "plan", "seq", "task", "arm", "reason", "answer", "latency_ms",
          "prompt_tokens", "completion_tokens"}


def capture_steps(steps: Iterable[tuple[str, str, dict[str, Any]]], fingerprint: str,
                  build: str, send: Transport) -> Iterator[str]:
    """One attempt per planned step, retaining only the final JSON and telemetry."""
    run = uuid.uuid4().hex
    for seq, (task_id, arm, request) in enumerate(steps):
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
                          "task": task_id, "arm": arm, "reason": reason, "answer": answer,
                          "latency_ms": elapsed, "prompt_tokens": inputs, "completion_tokens": outputs},
                         ensure_ascii=False)


def validated(steps: Iterable[tuple[str, str]], fingerprint: str, lines: Iterable[str],
              build: str) -> Iterator[dict[str, Any]]:
    """Exhaust before publishing: reject missing, extra, reordered or mixed records."""
    run = None
    for i, (step, text) in enumerate(zip_longest(steps, lines)):
        if step is None or text is None:
            raise ValueError("wrong trace length")
        row = _decode(text, 131072)
        if type(row) is not dict or row.keys() != FIELDS:
            raise ValueError("invalid trace fields")
        if i == 0:
            run = row["run"]
            if type(run) is not str or not re.fullmatch("[0-9a-f]{32}", run):
                raise ValueError("invalid run")
        if (row["run"] != run or row["build"] != build or row["plan"] != fingerprint
                or type(row["seq"]) is not int or row["seq"] != i or (row["task"], row["arm"]) != step):
            raise ValueError("trace binding mismatch")
        if type(row["latency_ms"]) is not int or row["latency_ms"] <= 0:
            raise ValueError("invalid duration")
        _tokens(row["prompt_tokens"])
        _tokens(row["completion_tokens"])
        reason, answer = row["reason"], row["answer"]
        if (type(reason) is not str or reason not in OUTCOMES
                or (OUTCOMES[reason] != "ok" and answer is not None)
                or (reason == "invalid_json" and answer != "")
                or (reason == "final" and (type(answer) is not str or _final(answer) != (reason, answer)))):
            raise ValueError("answer/status mismatch")
        yield row
