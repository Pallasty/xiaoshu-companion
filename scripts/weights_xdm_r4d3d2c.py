"""Report local research GGUF inventory; optional anonymous, revision-pinned fetch."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / 'benchmarks/xdm_r4d3d2c/models.json'
DIGEST = '10bc52f8564d1732fa1867f49bf70e3eb67c07275467d3f3fc5c1c60bab49ca8'
FOLDERS = {'ds': 'deepseek-v41-flash-1214-gsq-iq2xxs', 'hy': 'hy41-flash-q4km'}
RESERVE = 200_000_000_000


def catalogue() -> dict[str, Any]:
    raw = LOCK.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError('model lock drift')
    return json.loads(raw)


def state(path: Path, entry: dict[str, Any], verify: bool) -> str:
    if path.is_symlink():
        return 'unexpected'
    if not path.exists():
        return 'missing'
    if not path.is_file() or path.stat().st_size != entry['bytes']:
        return 'unexpected'
    if not verify:
        return 'size_only'
    with path.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    return 'verified' if digest == entry['sha256'] else 'mismatch'


def inventory(root: Path, key: str, verify: bool = False) -> dict[str, Any]:
    """A size match or a partially populated cache is never a verified model."""
    model = catalogue()[key]
    folder = root / FOLDERS[key]
    if folder.is_symlink():
        raise ValueError('unexpected model directory')
    statuses = {f['file']: state(folder / f['file'], f, verify) for f in model['files']}
    return {'repo': model['repo'], 'revision': model['revision'], 'files': statuses,
            'expected_bytes': sum(f['bytes'] for f in model['files']),
            'verified': bool(statuses) and all(s == 'verified' for s in statuses.values())}


def download(root: Path, key: str) -> None:
    """Fetch only the locked GGUFs, never executable repository code or credentials."""
    from huggingface_hub import hf_hub_download

    model = catalogue()[key]
    folder = root / FOLDERS[key]
    if root.resolve().is_relative_to(ROOT) or folder.is_symlink():
        raise ValueError('use an external model directory')
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (folder / '.xdm-fetch.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for entry in sorted(model['files'], key=lambda item: item['bytes']):
            path = folder / entry['file']
            status = state(path, entry, True)
            if status == 'verified':
                continue
            if status != 'missing':
                raise ValueError(f'refusing to replace {path.name}')
            if shutil.disk_usage(folder).free < entry['bytes'] + RESERVE:
                raise ValueError('insufficient free space')
            hf_hub_download(repo_id=model['repo'], revision=model['revision'], filename=path.name,
                            local_dir=folder, token=False)
            if state(path, entry, True) != 'verified':
                raise ValueError(f'unverified download: {path.name}')
            print('verified', path.name, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=FOLDERS)
    parser.add_argument('--root', type=Path, default=Path('/4TNVMe3/xiaoshu-companion-runtime/models'))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--verify', action='store_true')
    mode.add_argument('--download', action='store_true')
    args = parser.parse_args()
    if args.download:
        download(args.root, args.model)
        return
    result = inventory(args.root, args.model, args.verify)
    print(json.dumps(result, sort_keys=True, indent=2))
    if args.verify and not result['verified']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
