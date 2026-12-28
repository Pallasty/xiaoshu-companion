"""Preview B3 by default. Explicit consent enables one exclusive local capture."""

from __future__ import annotations

import argparse
import json
import os
import re
from collections.abc import Iterator
from pathlib import Path

from scripts.benchmark_xdm_r4c3dag import ROOT
from scripts.collect_xdm_r4d3d2a import Transport, local_qwen4
from scripts.xdm_r4d3d_trace import capture_steps
from scripts.xdm_r4d3d2a import Pair
from scripts.xdm_r4d3d2b3 import design, manifest, payload, steps


def capture(pairs: tuple[Pair, ...], build: str, send: Transport) -> Iterator[str]:
    requests = ((task.task_id, arm, payload(task, arm)) for task, arm in steps(pairs))
    yield from capture_steps(requests, manifest(pairs)['plan'], build, send)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collect', type=Path)
    parser.add_argument('--build')
    parser.add_argument('--allow-local-qwen4', action='store_true')
    args = parser.parse_args()
    pairs = design()
    info = manifest(pairs)
    if args.collect is None:
        if args.allow_local_qwen4 or args.build is not None:
            parser.error('capture options require --collect')
    else:
        if (not args.allow_local_qwen4 or not re.fullmatch(r'[A-Za-z0-9_.-]{1,96}', args.build or '')
                or args.collect.resolve().is_relative_to(ROOT.resolve())):
            parser.error('capture requires local consent, build and external path')
        fd = os.open(args.collect, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            for line in capture(pairs, args.build, local_qwen4):
                print(line, file=stream, flush=True)
    print(json.dumps(info, sort_keys=True))


if __name__ == '__main__':
    main()
