"""Serial D3D2A capture and strict replay. No server startup or fallback backend."""

from __future__ import annotations

import hashlib
import http.client
import json
import re
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict
from typing import Any

from scripts.xdm_r4d3d1 import Observation, _decode, replay
from scripts.xdm_r4d3d2a import PINS, Pair

Transport = Callable[[dict[str, Any]], dict[str, Any]]
OPTIONS = {"model": "qwen4", "stream": False, "temperature": 0, "seed": 43042,
           "max_tokens": 1024, "cache_prompt": False}
TIMEOUT = 120
OUTCOMES = {"final": "ok", "invalid_json": "ok", "truncated": "error", "boundary": "error",
            "transport": "error", "response": "error", "timeout": "timeout"}


def request(prompt: str, effort: str) -> dict[str, Any]:
    if effort not in ("off", "on"):
        raise ValueError("unknown effort")
    body = {**OPTIONS, "messages": [{"role": "user", "content": prompt}],
            "chat_template_kwargs": {"enable_thinking": effort == "on"}}
    if effort == "off":
        body["reasoning_effort"] = "off"
        body["chat_template_kwargs"]["reasoning_effort"] = "off"
    return body


def local_qwen4(body: dict[str, Any]) -> dict[str, Any]:
    """Direct fixed loopback; no proxy, redirects, auth, tools or retry."""
    conn = http.client.HTTPConnection("127.0.0.1", 18082, timeout=TIMEOUT)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body).encode(),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise OSError("local HTTP failure")
        raw = response.read(262_145)
        if len(raw) > 262_144:
            raise ValueError("oversize response")
        return _decode(raw.decode("utf-8"), 262_144)
    finally:
        conn.close()


def _tokens(value: Any) -> int | None:
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError("invalid token count")
    return value


def _final(content: str) -> tuple[str, str | None]:
    text = content.strip()
    if text.startswith("<think>"):
        prefix, end, text = text.partition("</think>")
        if not end or prefix.count("<think>") != 1:
            return "boundary", None
        text = text.strip()
    if "<think>" in text or "</think>" in text:
        return "boundary", None
    try:
        _decode(text, 16_384)
        text.encode("utf-8")
    except ValueError:
        # No raw prose, reasoning, or repaired JSON is written to the trace.
        return "invalid_json", ""
    return "final", text


def _parse(response: dict[str, Any]) -> tuple[str, str | None, int | None, int | None]:
    if type(response) is not dict or response.get("model") != OPTIONS["model"]:
        raise ValueError("unexpected model")
    choices, usage = response.get("choices"), response.get("usage", {})
    if type(choices) is not list or len(choices) != 1 or type(choices[0]) is not dict or type(usage) is not dict:
        raise ValueError("invalid response")
    output = _tokens(usage.get("completion_tokens"))
    inputs = _tokens(usage.get("prompt_tokens"))
    choice = choices[0]
    if choice.get("finish_reason") == "length":
        return "truncated", None, inputs, output
    msg = choice.get("message")
    if (choice.get("finish_reason") != "stop" or type(msg) is not dict or msg.get("role") != "assistant"
            or msg.get("tool_calls") or msg.get("function_call") or type(msg.get("content")) is not str):
        raise ValueError("unexpected completion")
    reason, answer = _final(msg["content"])
    return reason, answer, inputs, output


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def plan(pairs: tuple[Pair, ...], split: str) -> dict[str, Any]:
    order = [(p.task.task_id, e) for p in pairs for e in p.efforts]
    profile = [request("", e) for e in ("off", "on")]
    return {"schema": "xdm-d3d2a-v1", "partition": split, "calls": len(order),
            "order_sha256": _digest(order), "profile_sha256": _digest([TIMEOUT, profile, PINS])}


def _batch(pairs: tuple[Pair, ...], split: str, build: str, run: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9_.-]{1,96}", build) or not re.fullmatch(r"[0-9a-f]{32}", run):
        raise ValueError("invalid build or run id")
    return _digest([plan(pairs, split), build, run])


def capture(pairs: tuple[Pair, ...], split: str, build: str, run: str, send: Transport) -> Iterator[str]:
    """Emit one line per attempt, even on timeout; never log exceptions or retry."""
    batch = _batch(pairs, split, build, run)
    for i, pair in enumerate(pairs):
        for j, effort in enumerate(pair.efforts):
            body = request(pair.task.prompt, effort)
            answer = inputs = output = None
            started = time.monotonic_ns()
            try:
                reason, answer, inputs, output = _parse(send(body))
            except TimeoutError:
                reason = "timeout"
            except (OSError, http.client.HTTPException):
                reason = "transport"
            except ValueError:
                reason = "response"
            ms = max(1, (time.monotonic_ns() - started + 999_999) // 1_000_000)
            obs = Observation(pair.task.task_id, batch, effort, OUTCOMES[reason], ms, answer)
            yield json.dumps({"run": run, "build": build, "seq": 2 * i + j, "reason": reason,
                              "prompt_tokens": inputs, "completion_tokens": output,
                              "observation": asdict(obs)}, ensure_ascii=False)


def score(pairs: tuple[Pair, ...], split: str, build: str, lines: Iterable[str]) -> dict[str, Any]:
    """Validate the frozen sequence and batch identity before D3D1 pairing."""
    observations = []
    telemetry = []
    batch = run = ""
    for index, line in enumerate(lines):
        row = _decode(line, 131_072)
        if type(row) is not dict or row.keys() != {
            "run", "build", "seq", "reason", "prompt_tokens", "completion_tokens", "observation"
        }:
            raise ValueError("unexpected record schema")
        if index == 0:
            run = row["run"]
            if type(run) is not str:
                raise ValueError("invalid run")
            batch = _batch(pairs, split, build, run)
        if (index >= 2 * len(pairs) or type(row["seq"]) is not int or row["seq"] != index
                or row["run"] != run or row["build"] != build):
            raise ValueError("wrong batch or sequence")
        pair = pairs[index // 2]
        try:
            encoded = json.dumps(row.pop("observation"), ensure_ascii=False)
        except (TypeError, RecursionError) as exc:
            raise ValueError("invalid observation") from exc
        obs = Observation.parse(encoded)
        reason = row["reason"]
        if (obs.task_id != pair.task.task_id or obs.effort != pair.efforts[index % 2]
                or obs.backend != batch or type(reason) is not str or OUTCOMES.get(reason) != obs.status
                or (reason == "invalid_json" and obs.answer != "")
                or (reason == "final" and _final(obs.answer) != ("final", obs.answer))):
            raise ValueError("inconsistent observation")
        for field in ("prompt_tokens", "completion_tokens"):
            _tokens(row[field])
        observations.append(encoded)
        telemetry.append({k: row[k] for k in ("seq", "reason", "prompt_tokens", "completion_tokens")})
    result = replay(tuple(p.task for p in pairs), batch, observations)
    for i, pair in enumerate(pairs):
        for j, effort in enumerate(pair.efforts):
            result["rows"][i][effort].update(telemetry[2 * i + j])
    return {**plan(pairs, split), "build": build, "run": run, "outcomes": dict(Counter(
        t["reason"] for t in telemetry)), **result}
