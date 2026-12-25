#!/usr/bin/env python3
"""CLI runner for nightly local-Qwen4 family memory consolidation.

Default mode is strictly read-only (`auto_writes_performed == 0`, zero DB mutation).
Pass `--enqueue-pending` to insert deduplicated `status='pending'` proposals into
`HouseholdStore.proposals` for explicit parent approval (still zero automatic memory writes).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server.config import SETTINGS  # noqa: E402
from server.household_store import HouseholdStore  # noqa: E402
from server.nightly_consolidator import (  # noqa: E402
    DEFAULT_LOCAL_QWEN4_MODEL,
    DEFAULT_LOCAL_QWEN4_URL,
    NightlyFamilyMemoryConsolidator,
    enqueue_nightly_proposals,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run nightly local-Qwen4 family memory consolidation (proposals only, zero auto-writes)."
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=SETTINGS.household_db_path,
        help="Path to household.db (default: SETTINGS.household_db_path)",
    )
    parser.add_argument(
        "--qwen4-url",
        default=DEFAULT_LOCAL_QWEN4_URL,
        help="Loopback-only local Qwen4 OpenAI-compatible base URL",
    )
    parser.add_argument("--model", default=DEFAULT_LOCAL_QWEN4_MODEL, help="Local model name")
    parser.add_argument("--stale-days", type=int, default=90, help="Stale fact threshold in days")
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Skip local Qwen4 HTTP call and emit deterministic proposals only",
    )
    parser.add_argument(
        "--enqueue-pending",
        action="store_true",
        help="Enqueue deduplicated pending proposals into HouseholdStore for parent approval (no auto-apply)",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Optional file path to save JSON report")
    args = parser.parse_args()

    consolidator = NightlyFamilyMemoryConsolidator(
        args.db_path,
        local_qwen4_url=args.qwen4_url,
        model_name=args.model,
        stale_days=args.stale_days,
    )
    report = asyncio.run(consolidator.run(use_local_qwen4=not args.no_llm))
    out_dict = report.to_dict()
    if args.enqueue_pending:
        store = HouseholdStore(args.db_path)
        out_dict["enqueued"] = enqueue_nightly_proposals(report, store)

    payload = json.dumps(out_dict, ensure_ascii=False, indent=2)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
