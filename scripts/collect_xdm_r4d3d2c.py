"""D3D2C: preview by default; opt in to a single isolated Muse run over AF_UNIX."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import socket
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from scripts import xdm_r4d3d2b3 as baseline
from scripts.benchmark_xdm_r4c3dag import ROOT
from scripts.collect_xdm_r4d3d2a import Transport, _digest, _final, _tokens
from scripts.xdm_r4d3d1 import Task, _decode
from scripts.xdm_r4d3d2a import partitions, schedule

DEST = ROOT / 'benchmarks/xdm_r4d3d2c'
BUILD = 'b1-6a72ead'
TEMPLATE = 'fb02e9ce1074e9028d07cb2f7561e61dc98f7dfb1e1e100f6b7480eb0bb5a993'
WEIGHT = 'f2e16f3fdda411b990fb04526c3515382f00a2fe6e30a0e3bfeeebdb2afc8f98'
PINS = {
    DEST / 'PROTOCOL.md': 'dfc31bd7250410bdcc466f71906664e74836b2579fec19eec112de4cdb3ef975',
    ROOT / 'benchmarks/xdm_r4d3d2b2/pairs.jsonl': '8197ecb4295b2ef45b3a990b98e045c1009e5306e6bb083a478eafcf41699000',
    baseline.DEST / 'rows.jsonl': 'c15073d7de5031a150d3354702fbe9e08b25f05c8b3c7435160d5ba9ab865b33',
    ROOT / 'scripts/xdm_r4d3d2b3.py': 'd6963495f92c42b2d160adba3ad59865cc7cd8b1184ab87af72ce4e9f3c6dc86',
}
TIMEOUT = 900
OPTIONS = {'model': 'muse', 'temperature': 0, 'seed': 43042, 'cache_prompt': False,
           'stream': False, 'max_tokens': 1024, 'reasoning_effort': 'low'}


def design(split: str) -> tuple[Task, ...]:
    for path, digest in PINS.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'dependency drift: {path.name}')
    pairs = baseline.design()
    if split == 'pilot':
        pairs = schedule(partitions(), 'pilot')
    elif split != 'evaluation':
        raise ValueError('unsupported partition')
    return tuple(p.task for p in pairs)


def payload(prompt: str) -> dict[str, Any]:
    return {**OPTIONS, 'messages': [{'role': 'user', 'content': prompt}]}


def manifest(tasks: tuple[Task, ...], split: str) -> dict[str, Any]:
    fingerprint = _digest([split, BUILD, TEMPLATE, WEIGHT, TIMEOUT, list(PINS.values()),
                           [payload(t.prompt) for t in tasks]])
    return {'partition': split, 'plan': fingerprint, 'calls': len(tasks), 'build': BUILD,
            'expected_gguf_sha256': WEIGHT, 'template_sha256': TEMPLATE, 'options': OPTIONS}


class _Local(http.client.HTTPConnection):
    """No TCP fallback, proxies, redirects or credential lookup."""

    def __init__(self, path: Path) -> None:
        super().__init__('localhost', timeout=TIMEOUT)
        self.path = path

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(TIMEOUT)
        self.sock.connect(str(self.path))


def exchange(path: Path, body: dict[str, Any] | None = None) -> dict[str, Any]:
    conn = _Local(path)
    try:
        if body is None:
            conn.request('GET', '/props')
        else:
            conn.request('POST', '/v1/chat/completions', json.dumps(body).encode(),
                         {'Content-Type': 'application/json'})
        response = conn.getresponse()
        if response.status != 200:
            raise OSError('unexpected local HTTP status')
        raw = response.read(262145)
        if len(raw) > 262144:
            raise ValueError('oversize response')
        data = _decode(raw.decode(), 262144)
        if type(data) is not dict:
            raise ValueError('unexpected response')
        return data
    finally:
        conn.close()


def check_server(props: dict[str, Any]) -> None:
    template = props.get('chat_template')
    if (props.get('model_alias') != 'muse' or props.get('build_info') != BUILD
            or type(template) is not str or hashlib.sha256(template.encode()).hexdigest() != TEMPLATE
            or props.get('total_slots') != 1):
        raise ValueError('unexpected Muse backend')


def _parse(data: dict[str, Any]) -> tuple[str, str | None, int | None, int | None]:
    choices, usage = data.get('choices'), data.get('usage', {})
    if (data.get('model') != 'muse' or type(choices) is not list or len(choices) != 1
            or type(choices[0]) is not dict or type(usage) is not dict):
        raise ValueError('unexpected response')
    c = choices[0]
    counts = (_tokens(usage.get('prompt_tokens')), _tokens(usage.get('completion_tokens')))
    if c.get('finish_reason') == 'length':
        return 'truncated', None, *counts
    msg = c.get('message')
    if (c.get('finish_reason') != 'stop' or type(msg) is not dict or msg.get('role') != 'assistant'
            or msg.get('tool_calls') or msg.get('function_call') or type(msg.get('content')) is not str):
        raise ValueError('unexpected completion')
    text = msg['content']
    if not text.strip() or any(tag in text for tag in ('<|', '<think>', '</think>')):
        return 'boundary', None, *counts
    return *_final(text), *counts


def capture(tasks: tuple[Task, ...], split: str, send: Transport) -> Iterator[str]:
    fingerprint = manifest(tasks, split)['plan']
    run = uuid.uuid4().hex
    for seq, task in enumerate(tasks):
        answer = inputs = outputs = None
        start = time.monotonic_ns()
        try:
            reason, answer, inputs, outputs = _parse(send(payload(task.prompt)))
        except TimeoutError:
            reason = 'timeout'
        except (OSError, http.client.HTTPException):
            reason = 'transport'
        except ValueError:
            reason = 'response'
        elapsed = max(1, (time.monotonic_ns() - start + 999999) // 1000000)
        yield json.dumps({'run': run, 'build': BUILD, 'plan': fingerprint, 'seq': seq,
                          'task': task.task_id, 'arm': 'low', 'reason': reason, 'answer': answer,
                          'latency_ms': elapsed, 'prompt_tokens': inputs, 'completion_tokens': outputs})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=['pilot', 'evaluation'], default='pilot')
    parser.add_argument('--socket', type=Path)
    parser.add_argument('--collect', type=Path)
    parser.add_argument('--allow-local-muse', action='store_true')
    args = parser.parse_args()
    tasks = design(args.split)
    if args.socket or args.collect or args.allow_local_muse:
        if (not args.allow_local_muse or not args.socket or not args.collect
                or args.collect.resolve().is_relative_to(ROOT.resolve()) or args.collect.exists()
                or not args.socket.is_socket() or args.socket.stat().st_uid != os.getuid()):
            parser.error('requires explicit consent, owned socket and new external trace')
        check_server(exchange(args.socket))
        fd = os.open(args.collect, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            for line in capture(tasks, args.split, lambda body: exchange(args.socket, body)):
                print(line, file=stream, flush=True)
    print(json.dumps(manifest(tasks, args.split), sort_keys=True))


if __name__ == '__main__':
    main()
