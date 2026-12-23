"""Stage a new private AB family partition from one consistent, read-only legacy snapshot."""

from __future__ import annotations

import argparse
import os
import re
import sqlite3
import subprocess
import tempfile
from contextlib import closing
from pathlib import Path

COLUMNS = ("key,kind,content,tags,related_keys,created_at,updated_at,last_accessed_at,"
           "access_count,scope,importance,status")
QUERY = f"SELECT {COLUMNS} FROM memories WHERE kind='family_memory' ORDER BY key"


def rows(source: Path) -> list[tuple]:
    """Read only family records. Preserve status, including superseded rows."""
    with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        items = db.execute(QUERY).fetchall()
    if any(not re.fullmatch(r"family:(?:parent|shared|member:[a-z0-9_-]{1,32})", row[9] or "")
           or row[4] not in ("[]", "", None) for row in items):
        raise ValueError("Unexpected family scope or cross-reference. Review before import.")
    return items


def migrate(source: Path, dest: Path, cli: Path) -> int:
    """Never replace an existing partition or transfer tool transcripts."""
    items = rows(source)
    if not items or dest.exists():
        raise ValueError("Expected nonempty source and new destination")
    dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    meta = dest.parent.stat()
    if meta.st_uid != os.getuid() or meta.st_mode & 0o077:
        raise ValueError("Destination needs an owner-only directory")
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp) / "state.db"
        subprocess.run([str(cli), "memory", "--db", str(staged), "list", "--json"],
                       stdout=subprocess.DEVNULL, check=True)
        staged.chmod(0o600)
        with closing(sqlite3.connect(staged)) as db:
            with db:
                db.executemany(f"INSERT INTO memories ({COLUMNS}) VALUES ({','.join('?' * 12)})", items)
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            if db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
                raise ValueError("Invalid staged database")
        if rows(staged) != items or rows(source) != items:
            raise ValueError("Records changed before cutover")
        os.link(staged, dest)
    return len(items)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--cli", type=Path, default=Path.home() / ".local/bin/agent-cli")
    args = parser.parse_args()
    print("Verified family rows:", migrate(args.source, args.destination, args.cli))
