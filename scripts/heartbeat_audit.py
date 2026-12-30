"""Operator-only aggregate for an independently authorized read. No source discovery or Web route."""
from pathlib import Path
import sqlite3


def histogram(db: sqlite3.Connection, node: str, project: str, now: int) -> dict[str, dict[str, int]]:
    """Count only same-node rows matching the exact project slug or root; never infer ownership."""
    rows = db.execute('''
        WITH scoped AS (
            SELECT CASE
                WHEN project COLLATE BINARY = :slug AND cwd COLLATE BINARY = :root THEN 'exact'
                WHEN cwd IS NULL OR cwd = '' THEN 'cwd_missing'
                WHEN project IS NULL OR project = '' THEN 'project_missing'
                WHEN project COLLATE BINARY = :slug THEN 'cwd_mismatch'
                ELSE 'project_mismatch' END AS scope_kind,
                CASE
                WHEN typeof(last_heartbeat_at) != 'integer' OR last_heartbeat_at <= 0 THEN 'invalid'
                WHEN last_heartbeat_at > :now THEN 'future'
                WHEN last_heartbeat_at >= :now - 60 THEN 's0_60'
                WHEN last_heartbeat_at >= :now - 120 THEN 's61_120'
                ELSE 'older' END AS age_band
            FROM agent_presence
            WHERE node COLLATE BINARY = :node
              AND (project COLLATE BINARY = :slug OR cwd COLLATE BINARY = :root)
        )
        SELECT scope_kind, age_band, COUNT(*) FROM scoped GROUP BY scope_kind, age_band
    ''', {'slug': Path(project).name, 'root': project, 'node': node, 'now': now})
    report = {}
    for kind, band, count in rows:
        report.setdefault(kind, {})[band] = count
    return report
