"""Select a Freehand credential store without sharing the user's session home."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FreehandAuth:
    """Non-secret selection. A missing home denotes the service environment key."""

    source: str
    home: Path | None = None


def _store_kind(home: Path) -> str:
    """Mirror Freehand 0.1.5 Store.has_login/api_keys without refreshing or writing."""
    try:
        data = json.loads((home / "auth.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    if not isinstance(data, dict):
        return ""
    active, accounts = data.get("active"), data.get("accounts")
    if isinstance(active, str) and active and isinstance(accounts, dict):
        account = accounts.get(active)
        if isinstance(account, dict) and account.get("refresh_token") and account.get("plan_usage"):
            return "chatgpt"
    keys = data.get("api_keys")
    key = keys.get("OPENAI_API_KEY") if isinstance(keys, dict) else None
    return "api_key" if isinstance(key, str) and key.strip() else ""


def resolve_freehand_auth(runtime_dir: Path) -> FreehandAuth | None:
    """Prefer the service user's existing Freehand login, then legacy and env credentials."""
    local = Path(os.environ.get("FREEHAND_HOME") or Path.home() / ".freehand").expanduser()
    for name, home in (("local", local), ("dedicated", runtime_dir / "freehand")):
        kind = _store_kind(home)
        if kind:
            return FreehandAuth(f"{name}_{kind}", home.absolute())
    if os.environ.get("OPENAI_API_KEY", "").strip():
        return FreehandAuth("environment")
    return None


def with_freehand_auth(cmd: list[str], credential: FreehandAuth) -> list[str]:
    """Use the installed CLI's Python for the native store bridge (uv/pip console script)."""
    if credential.home is None:
        return cmd
    with Path(cmd[0]).open("rb") as script:
        header = script.readline(512).strip()
    interpreter = Path(os.fsdecode(header[2:]))
    if not (header.startswith(b"#!/") and interpreter.name.startswith("python") and interpreter.is_file()):
        raise ValueError("unsupported_freehand_entrypoint")
    return [str(interpreter), "-I", str(Path(__file__).resolve()), str(credential.home), *cmd[1:]]


def _run_cli(store_home: Path, args: list[str]) -> int:
    """Run only in the isolated CLI subprocess, never patch the web server's imports."""
    from freehand.runtime import auth

    # Only Store's default root changes. auth.home() remains the temporary profile
    # for config, MCP, skills, sessions and traces. Native refresh uses the original
    # auth.lock and atomic replace; a copied or symlinked auth.json cannot do that.
    class SharedStore(auth.Store):
        def __init__(self, root: Path | None = None) -> None:
            super().__init__(store_home if root is None else root)

    auth.Store = SharedStore
    from freehand.cli import main

    return main(args)


if __name__ == "__main__":
    sys.exit(_run_cli(Path(sys.argv[1]), sys.argv[2:]))
