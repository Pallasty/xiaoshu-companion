"""Run AB sleep consolidation only on idle local Qwen4, without copying prompts to logs."""

from __future__ import annotations

import http.client
import json
import os
import re
import sqlite3
import ssl
import subprocess
from contextlib import closing
from pathlib import Path


def idle() -> bool:
    """Yield the single local slot to interactive clients."""
    # The companion uses a self-signed LAN certificate. Only fetch unauthenticated
    # loopback counts, without following redirects or transmitting any user data.
    conn = http.client.HTTPSConnection("127.0.0.1", 8443, timeout=6,
                                       context=ssl._create_unverified_context())
    with closing(conn):
        conn.request("GET", "/healthz")
        resp = conn.getresponse()
        if resp.status != 200 or json.loads(resp.read())["active_sessions"] != 0:
            return False
    with closing(http.client.HTTPConnection("127.0.0.1", 18082, timeout=4)) as llm:
        llm.request("GET", "/slots")
        response = llm.getresponse()
        if response.status != 200:
            raise RuntimeError("Qwen4 slot status unavailable")
        slots = json.loads(response.read())
        return bool(slots) and all(slot["is_processing"] is False for slot in slots)


def classify(log: str, code: int) -> tuple[bool, dict[str, int]]:
    picked = re.search(r"after dedupe \+ size guard: (\d+) clusters", log)
    done = re.search(r"done . (\d+) summary memories written", log)
    expected = int(picked[1]) if picked else -1
    written = int(done[1]) if done else 0
    rejected = log.count("apply failed: faithfulness gate rejected")
    failed = log.count("LLM consolidation failed:") + log.count("apply failed:") - rejected
    partial = len(re.findall(r"^\s*(?:tag-update|memory_link|backup-before-clobber|supersedes edge) ", log, re.M))
    success = (code == failed == partial == 0 and expected == written + rejected
               and (expected == 0 or done is not None))
    return success, dict(selected=expected, written=written, rejected=rejected,
                         errors=failed + partial, exit_code=code)


def main() -> int:
    home = Path.home()
    db = home / ".agent-bridge-secure/data/agent-bridge/state.db"
    if os.environ.get("AGENT_BRIDGE_DB") != str(db) or db.is_symlink():
        raise RuntimeError("Unexpected AB store")
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as conn:
        if conn.execute("""SELECT 1 FROM memories WHERE scope LIKE 'family:%'
                         OR kind IN ('family_memory','companion_op_log') LIMIT 1""").fetchone():
            raise RuntimeError("Family records in development database, replay blocked")
    if not idle():
        print("local replay deferred: active client or occupied Qwen4 slot")
        return 0
    # No machine credentials, proxy, secondary model, external URL or inherited provider.
    env = {key: os.environ[key] for key in ("HOME", "XDG_DATA_HOME", "AGENT_BRIDGE_DB",
           "AGENT_BRIDGE_ONNX_MODEL", "AGENT_BRIDGE_ONNX_MODEL_DIR") if key in os.environ}
    env.update(PATH="/usr/bin:/bin", NO_PROXY="*", AGENT_BRIDGE_LLM_PROVIDER="openai",
               OPENAI_BASE_URL="http://127.0.0.1:18082/v1", OPENAI_API_KEY="local-only",
               AGENT_BRIDGE_LLM_MODEL="qwen4", AGENT_BRIDGE_LLM_FALLBACK="0")
    job = subprocess.run([str(home / ".local/bin/agent-bridge.real"), "dream", "replay",
                          "--top-n", "2", "--min-cluster-size", "3"],
                         env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, timeout=170)
    success, metrics = classify(job.stdout, job.returncode)
    print("AB local qwen4 replay", json.dumps(metrics, sort_keys=True))
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
