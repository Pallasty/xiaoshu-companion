"""Local diagnostic metadata. Conversation text is stored only after an administrator opts in."""
from __future__ import annotations

import json
import math
import time
from contextlib import closing
from typing import Any

TEXT_SETTING = "restricted_turn_text_until"
TEXT_TTL_S = 24 * 3600
META_TTL_S = 7 * 24 * 3600
MAX_EVENTS = 200


def text_until(store: Any) -> int:
    try:
        until = int(store.get_setting(TEXT_SETTING, "0") or 0)
    except (TypeError, ValueError):
        return 0
    return until if until > time.time() else 0


def _prepare(conn: Any) -> None:
    conn.execute("""CREATE TABLE IF NOT EXISTS turn_diagnostics (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at INTEGER NOT NULL,
        member_id TEXT NOT NULL,
        payload TEXT NOT NULL,
        user_text TEXT NOT NULL DEFAULT '',
        assistant_text TEXT NOT NULL DEFAULT ''
    )""")


def _purge(conn: Any, allow_text: bool) -> None:
    now = int(time.time())
    conn.execute("DELETE FROM turn_diagnostics WHERE created_at < ?", (now - META_TTL_S,))
    if allow_text:
        conn.execute(
            "UPDATE turn_diagnostics SET user_text='', assistant_text='' WHERE created_at < ?",
            (now - TEXT_TTL_S,),
        )
    else:
        conn.execute("UPDATE turn_diagnostics SET user_text='', assistant_text='' WHERE user_text<>'' OR assistant_text<>''")


def record(store: Any, event: dict[str, Any], user_text: str = "", assistant_text: str = "") -> None:
    allow = bool(text_until(store)) and bool(event.get("restricted"))
    payload = dict(event)
    with store._lock, closing(store._connect()) as conn, conn:
        _prepare(conn)
        _purge(conn, bool(text_until(store)))
        conn.execute(
            "INSERT INTO turn_diagnostics(created_at,member_id,payload,user_text,assistant_text) VALUES(?,?,?,?,?)",
            (int(time.time()), str(event.get("member_id") or ""), json.dumps(payload, ensure_ascii=False),
             user_text[:500] if allow else "", assistant_text[:1000] if allow else ""),
        )
        conn.execute(
            "DELETE FROM turn_diagnostics WHERE id NOT IN "
            "(SELECT id FROM turn_diagnostics ORDER BY id DESC LIMIT ?)", (MAX_EVENTS,))


def list_events(store: Any, limit: int = 50) -> list[dict[str, Any]]:
    allow = bool(text_until(store))
    with store._lock, closing(store._connect()) as conn, conn:
        _prepare(conn)
        _purge(conn, allow)
        rows = conn.execute(
            "SELECT * FROM turn_diagnostics ORDER BY id DESC LIMIT ?", (max(1, min(200, limit)),)
        ).fetchall()
    out = []
    for r in rows:
        d = json.loads(r["payload"])
        d.update(id=r["id"], ts=r["created_at"])
        if allow and r["user_text"]:
            d["user_text"] = r["user_text"]
            d["assistant_text"] = r["assistant_text"]
        out.append(d)
    return out


def purge(store: Any) -> None:
    allow = bool(text_until(store))
    with store._lock, closing(store._connect()) as conn, conn:
        _prepare(conn)
        _purge(conn, allow)


def set_text_enabled(store: Any, enabled: bool) -> int:
    until = int(time.time()) + TEXT_TTL_S if enabled else 0
    store.set_setting(TEXT_SETTING, str(until))
    if not enabled:
        with store._lock, closing(store._connect()) as conn, conn:
            _prepare(conn)
            conn.execute("UPDATE turn_diagnostics SET user_text='', assistant_text=''")
    return until


def clear(store: Any, member_id: str | None = None) -> None:
    with store._lock, closing(store._connect()) as conn, conn:
        _prepare(conn)
        if member_id:
            conn.execute("DELETE FROM turn_diagnostics WHERE member_id=?", (member_id,))
        else:
            conn.execute("DELETE FROM turn_diagnostics")


def number(value: Any) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return round(v, 3) if math.isfinite(v) else None
