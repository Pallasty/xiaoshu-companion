"""Install user drop-ins for the existing AB timers. Never start a job or change providers."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
from pathlib import Path

REPLAY = "agent-bridge-dream-replay.service"
DECAY = "agent-bridge-memory-decay-unused.service"
STEPS = ("decay-unused", "prune-coactivation-noise", "prune-degenerate-relates",
         "archive-orphan-stubs", "promote", "promote", "reinforce-active",
         "tombstone-aged-archived", "purge-tombstones", "snapshot")


def render(unit: str, source: str) -> str:
    """Keep the installed commands and thresholds, refuse unreviewed unit variants."""
    commands = [line.removeprefix("ExecStart=").removeprefix("-")
                for line in source.splitlines() if line.startswith("ExecStart=")]
    steps = []
    for cmd in commands:
        argv = shlex.split(cmd)
        if len(argv) < 3 or not argv[0].endswith("/agent-bridge.real") or argv[1] != "dream":
            raise ValueError("Unexpected AB unit command")
        steps.append(argv[2])
    if tuple(steps) != (STEPS if unit == DECAY else ("replay",)):
        raise ValueError("Unexpected AB maintenance steps")
    lines = [
        "[Service]",
        "Environment=XDG_DATA_HOME=%h/.agent-bridge-secure/data",
        "Environment=AGENT_BRIDGE_DB=%h/.agent-bridge-secure/data/agent-bridge/state.db",
        "ExecStartPre=/usr/bin/test -s %h/.agent-bridge-secure/data/agent-bridge/state.db",
        "ExecStartPre=/usr/bin/test -O %h/.agent-bridge-secure/data/agent-bridge/state.db",
    ]
    if unit == REPLAY:
        # Reset old inline provider credentials. Keep the later gte.conf embedding profile.
        lines = lines[:1] + ["Environment="] + lines[1:]
        lines += [
            "Environment=OPENAI_BASE_URL=http://127.0.0.1:18082/v1",
            "Environment=AGENT_BRIDGE_LLM_PROVIDER=openai AGENT_BRIDGE_LLM_MODEL=qwen4",
            "Environment=AGENT_BRIDGE_LLM_FALLBACK=0",
            "UnsetEnvironment=OPENAI_API_KEY ANTHROPIC_API_KEY HTTP_PROXY HTTPS_PROXY ALL_PROXY",
            "IPAddressDeny=any", "IPAddressAllow=localhost",
            "TimeoutStartSec=200", "UMask=0077", "StandardOutput=journal", "StandardError=journal",
            "ExecStart=", "ExecStart=/usr/bin/python3 -I -B %h/.agent-bridge-secure/maintenance/replay_local.py",
        ]
    if unit == DECAY:
        lines += ["ExecStart=", *("ExecStart=" + cmd for cmd in commands)]
    return "\n".join(lines) + "\n"


def install_file(dest: Path, body: str) -> None:
    import tempfile

    with tempfile.NamedTemporaryFile("w", dir=dest.parent, delete=False) as tmp:
        tmp.write(body)
    os.replace(tmp.name, dest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true")
    args = parser.parse_args()
    home = Path.home()
    db = home / ".agent-bridge-secure/data/agent-bridge/state.db"
    if db.is_symlink() or not db.is_file() or db.stat().st_uid != os.getuid():
        raise ValueError("Missing private AB database")
    pending = {}
    for unit in (REPLAY, DECAY):
        root = home / ".config/systemd/user"
        dest = root / (unit + ".d") / "70-ab-private-store.conf"
        body = render(unit, (root / unit).read_text())
        if dest.exists():
            if dest.read_text() == body:
                continue
            # Only upgrade our exact prior path-only drop-in.
            if unit != REPLAY or dest.read_text() != "\n".join(
                    line for line in body.splitlines()[:6] if line != "Environment=") + "\n":
                raise FileExistsError(dest)
        pending[dest] = body
    family = db.parent / "family/state.db"
    if not family.is_file() or family.is_symlink() or family.stat().st_uid != os.getuid():
        raise ValueError("Migrate to the private family partition before enabling the service")
    service = home / ".config/systemd/user/xiaoshu-companion.service.d/70-ab-family.conf"
    policy = (
        "[Service]\nUMask=0077\n"
        "Environment=XIAOSHU_AB_DB=%h/.agent-bridge-secure/data/agent-bridge/family/state.db\n"
        "ExecStartPre=/usr/bin/test -s %h/.agent-bridge-secure/data/agent-bridge/family/state.db\n"
        "ExecStartPre=/usr/bin/test -O %h/.agent-bridge-secure/data/agent-bridge/family/state.db\n"
    )
    if not service.exists():
        pending[service] = policy
    elif service.read_text() != policy:
        raise FileExistsError(service)
    wrapper = home / ".agent-bridge-secure/maintenance/replay_local.py"
    if args.install:
        wrapper.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        install_file(wrapper, Path(__file__).with_name(wrapper.name).read_text())
    for dest, body in pending.items():
        print(dest)
        if args.install:
            dest.parent.mkdir(parents=True, exist_ok=True)
            install_file(dest, body)
    if args.install:
        subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)


if __name__ == "__main__":
    main()
