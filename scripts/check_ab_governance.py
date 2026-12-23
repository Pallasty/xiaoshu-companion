"""Read only counts, storage identities, effective timer configuration and loopback readiness."""

from __future__ import annotations

import http.client
import json
import os
import shlex
import sqlite3
import ssl
import subprocess
from contextlib import closing
from pathlib import Path


def prop(name: str, key: str) -> str:
    return subprocess.check_output(
        ["systemctl", "--user", "show", name, "-p", key, "--value"], text=True
    ).strip()


def count(path: Path, clause: str) -> int:
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=2)) as db:
        return db.execute("SELECT COUNT(*) FROM memories WHERE " + clause).fetchone()[0]


def check() -> dict[str, bool]:
    home = Path.home()
    core = home / ".agent-bridge-secure/data/agent-bridge/state.db"
    family = core.parent / "family/state.db"
    daemon = Path("/proc") / prop("agent-bridge-daemon", "MainPID") / "fd"
    pid = prop("xiaoshu-companion", "MainPID")
    settings = (Path("/proc") / pid / "environ").read_bytes().split(b"\0")
    result = {
        "family_binding": f"XIAOSHU_AB_DB={family}".encode() in settings,
        "daemon_core": any(fd.resolve() == core for fd in daemon.iterdir()),
        "private_files": all(p.stat().st_uid == os.getuid() and not p.stat().st_mode & 0o077
                             for p in (core, family, family.parent, core.parent)),
        "separate": not family.samefile(core),
        "no_family_in_core": count(core, "scope LIKE 'family:%' OR kind IN ('family_memory','companion_op_log','xiaoshu_verified')") == 0,
        "family_partition_only": count(family, "kind IS NULL OR (kind='xiaoshu_verified' AND (scope!='family:shared' OR key IS NULL OR key NOT GLOB 'xs_verified_v1_*')) OR scope IS NULL OR scope NOT LIKE 'family:%' OR kind NOT IN ('family_memory','companion_op_log','xiaoshu_verified')") == 0,
    }
    for suffix, n in (("memory-decay-unused", 10), ("dream-replay", 1)):
        name = "agent-bridge-" + suffix
        env = shlex.split(prop(name, "Environment"))
        commands = prop(name, "ExecStart")
        result[suffix] = (
            f"AGENT_BRIDGE_DB={core}" in env and f"XDG_DATA_HOME={core.parent.parent}" in env
            and commands.count("ignore_errors=no") == n and "ignore_errors=yes" not in commands
            and prop(name + ".timer", "ActiveState") == "active"
        )
        if suffix == "dream-replay":
            deployed = home / ".agent-bridge-secure/maintenance/replay_local.py"
            result["local_only"] = (
                "OPENAI_BASE_URL=http://127.0.0.1:18082/v1" in env
                and "AGENT_BRIDGE_LLM_FALLBACK=0" in env
                and "AGENT_BRIDGE_LLM_MODEL=qwen4" in env
                and not any(k.startswith("OPENAI_API_KEY=") for k in env)
                and str(deployed) in commands
                and deployed.read_bytes() == Path(__file__).with_name(deployed.name).read_bytes()
            )
    # Unauthenticated loopback liveness only. No redirect, credentials, or member endpoints.
    client = http.client.HTTPSConnection("127.0.0.1", 8443, timeout=5,
                                         context=ssl._create_unverified_context())
    try:
        client.request("GET", "/healthz")
        response = client.getresponse()
        data = json.loads(response.read())
        result["companion"] = response.status == 200 and all(
            data.get(k) is True for k in ("ab_connected", "fast_llm_ok", "family_memory_ready")
        )
    finally:
        client.close()
    return result


if __name__ == "__main__":
    checks = check()
    print(json.dumps(checks, sort_keys=True))
    raise SystemExit(0 if all(checks.values()) else 1)
