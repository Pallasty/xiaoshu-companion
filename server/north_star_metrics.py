"""Read-only North Star observability aggregator for Xiaoshu (Wave 4D / P2).

Computes the four North Star metrics defined in `docs/VISION_AND_NORTH_STAR.md`
strictly from real natural family samples stored in `household.db`:
  1. `offline_verified_resolution` (local zero-cloud resolution rate)
  2. `anti_substitution` (child autonomous thinking & zero affective leak)
  3. `no_restatement_continuity` (valid family:* bitemporal continuity & cross-device coverage)
  4. `turn_taking_quality` (end-to-end / LLM latency P50/P95 & interruption rate)

Governance invariants:
  - Strictly read-only (never mutates `household.db` or `state.db`).
  - Always exposes raw `numerator` and `denominator`; `rate` is `None` when `denominator == 0`.
  - Zero synthetic benchmark samples are ever mixed into natural metrics.
"""

from __future__ import annotations

import math
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any

from .bitemporal_memory import is_valid_family_scope

CLOUD_ROUTE_PREFIXES = (
    "cloud",
    "codex",
    "freehand",
    "cursor",
    "kilo",
    "grok",
    "deep_cloud",
    "openai_cloud",
)


def _is_cloud_route(route: str) -> bool:
    clean = (route or "").strip().lower()
    if not clean:
        return False
    return any(clean.startswith(pref) or f":{pref}" in clean for pref in CLOUD_ROUTE_PREFIXES)


def _percentile(values: list[int], pct: float) -> int | None:
    if not values:
        return None
    ordered = sorted(int(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return int(round(ordered[lo] * (1.0 - frac) + ordered[hi] * frac))


def _safe_rate(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return round(float(numerator) / float(denominator), 4)


def _table_exists(db: sqlite3.Connection, name: str) -> bool:
    row = db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (name,),
    ).fetchone()
    return row is not None


def _table_columns(db: sqlite3.Connection, name: str) -> set[str]:
    if not _table_exists(db, name):
        return set()
    return {str(r[1]) for r in db.execute(f"PRAGMA table_info({name})").fetchall()}


def compute_north_star_snapshot(
    db_path: str | Path,
    *,
    days: int = 30,
    now: int | None = None,
    calibration_status: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute a read-only North Star snapshot with raw numerators and denominators."""
    window_days = max(1, min(365, int(days)))
    ts_now = int(time.time()) if now is None else int(now)
    cutoff_ts = ts_now - window_days * 86400
    cutoff_day = (ts_now // 86400) - window_days + 1
    path = Path(db_path)

    # Defaults when DB or tables do not exist yet
    total_turns = 0
    local_turns = 0
    cloud_turns = 0
    total_ms_samples: list[int] = []
    llm_ms_samples: list[int] = []
    member_devices: dict[str, set[str]] = {}

    ped_turns = 0
    ped_direct_req = 0
    ped_autonomous = 0
    ped_hints = 0
    ped_budget_exhausted = 0
    ped_aff_out = 0

    bt_active_valid = 0
    bt_historical_valid = 0
    bt_invalid_scope = 0

    routing_total = 0
    routing_interrupted = 0

    if path.is_file():
        with closing(sqlite3.connect(path, timeout=1.0)) as db:
            # 1 & 4a: turns table (offline resolution + latency + cross-device members)
            if _table_exists(db, "turns"):
                rows = db.execute(
                    """
                    SELECT member_id, device_name, route, llm_ms, total_ms
                    FROM turns
                    WHERE created_at >= ?
                    """,
                    (cutoff_ts,),
                ).fetchall()
                for mid, dev, route, llm_ms, tot_ms in rows:
                    total_turns += 1
                    if _is_cloud_route(str(route or "")):
                        cloud_turns += 1
                    else:
                        local_turns += 1
                    if int(tot_ms or 0) > 0:
                        total_ms_samples.append(int(tot_ms))
                    if int(llm_ms or 0) > 0:
                        llm_ms_samples.append(int(llm_ms))
                    m_clean = str(mid or "").strip()
                    d_clean = str(dev or "").strip()
                    if m_clean and d_clean:
                        member_devices.setdefault(m_clean, set()).add(d_clean)

            # 2: pedagogy_daily (child anti-substitution)
            if _table_exists(db, "pedagogy_daily"):
                row = db.execute(
                    """
                    SELECT
                        COALESCE(SUM(turns), 0),
                        COALESCE(SUM(direct_answer_requests), 0),
                        COALESCE(SUM(autonomous_attempts), 0),
                        COALESCE(SUM(hints_given), 0),
                        COALESCE(SUM(budget_exhausted), 0),
                        COALESCE(SUM(affective_output_flags), 0)
                    FROM pedagogy_daily
                    WHERE audience = 'child' AND day >= ?
                    """,
                    (cutoff_day,),
                ).fetchone()
                if row is not None:
                    (
                        ped_turns,
                        ped_direct_req,
                        ped_autonomous,
                        ped_hints,
                        ped_budget_exhausted,
                        ped_aff_out,
                    ) = (int(x or 0) for x in row)

            # 3: bitemporal_facts (strict family:* scope continuity)
            if _table_exists(db, "bitemporal_facts"):
                bt_rows = db.execute(
                    "SELECT member_scope, status FROM bitemporal_facts"
                ).fetchall()
                for scope, status in bt_rows:
                    s_clean = str(scope or "").strip()
                    if not is_valid_family_scope(s_clean):
                        bt_invalid_scope += 1
                        continue
                    if str(status or "") == "active":
                        bt_active_valid += 1
                    else:
                        bt_historical_valid += 1

            # 4b: routing_logs (natural interruption tracking)
            rl_cols = _table_columns(db, "routing_logs")
            if rl_cols:
                has_interrupted = "interrupted" in rl_cols
                if has_interrupted:
                    rrow = db.execute(
                        """
                        SELECT COUNT(*), COALESCE(SUM(CASE WHEN interrupted != 0 THEN 1 ELSE 0 END), 0)
                        FROM routing_logs
                        WHERE created_at >= ?
                        """,
                        (cutoff_ts,),
                    ).fetchone()
                    if rrow is not None:
                        routing_total = int(rrow[0] or 0)
                        routing_interrupted = int(rrow[1] or 0)
                else:
                    rrow = db.execute(
                        "SELECT COUNT(*) FROM routing_logs WHERE created_at >= ?",
                        (cutoff_ts,),
                    ).fetchone()
                    if rrow is not None:
                        routing_total = int(rrow[0] or 0)

    cross_device_members = sum(1 for devs in member_devices.values() if len(devs) >= 2)
    bt_total_valid = bt_active_valid + bt_historical_valid

    return {
        "ok": True,
        "computed_at": ts_now,
        "window_days": window_days,
        "metrics": {
            "offline_verified_resolution": {
                "numerator": local_turns,
                "denominator": total_turns,
                "rate": _safe_rate(local_turns, total_turns),
                "cloud_turns": cloud_turns,
            },
            "anti_substitution": {
                "numerator": ped_autonomous,
                "denominator": ped_direct_req,
                "rate": _safe_rate(ped_autonomous, ped_direct_req),
                "child_turns": ped_turns,
                "hints_given": ped_hints,
                "budget_exhausted": ped_budget_exhausted,
                "affective_output_flags": ped_aff_out,
                "zero_affective_leak_rate": _safe_rate(
                    max(0, ped_turns - ped_aff_out), ped_turns
                ),
            },
            "no_restatement_continuity": {
                "numerator": bt_active_valid,
                "denominator": bt_total_valid,
                "rate": _safe_rate(bt_active_valid, bt_total_valid),
                "active_family_facts": bt_active_valid,
                "historical_transitions": bt_historical_valid,
                "cross_device_members": cross_device_members,
                "active_members_in_window": len(member_devices),
                "invalid_scope_leaks": bt_invalid_scope,
            },
            "turn_taking_quality": {
                "interrupted_numerator": routing_interrupted,
                "routing_denominator": routing_total,
                "interruption_rate": _safe_rate(routing_interrupted, routing_total),
                "target_false_interrupt_rate": 0.05,
                "latency_ms": {
                    "sample_count": len(total_ms_samples),
                    "p50_total_ms": _percentile(total_ms_samples, 50.0),
                    "p95_total_ms": _percentile(total_ms_samples, 95.0),
                    "p50_llm_ms": _percentile(llm_ms_samples, 50.0),
                    "p95_llm_ms": _percentile(llm_ms_samples, 95.0),
                },
                "calibration": calibration_status or {},
            },
        },
        "governance": {
            "synthetic_samples_included": False,
            "raw_numerator_denominator_exposed": True,
            "family_db_only": True,
            "read_only": True,
        },
    }


__all__ = ["CLOUD_ROUTE_PREFIXES", "compute_north_star_snapshot"]
