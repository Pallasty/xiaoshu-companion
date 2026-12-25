#!/usr/bin/env python3
"""Read-only CLI runner for Wave 4B nightly local-Qwen4 family memory consolidation.

Reads ONLY the local household SQLite database (`family:*` scopes) and emits
parent-reviewable consolidation proposals as JSON. Never writes directly to
`bitemporal_facts`, never touches core AB `state.db`, and never calls cloud LLMs.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server.config import SETTINGS  # noqa: E402
from server.nightly_consolidator import (  # noqa: E402
    DEFAULT_LOCAL_QWEN4_MODEL,
    DEFAULT_LOCAL_QWEN4_URL,
    NightlyFamilyMemoryConsolidator,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-path", type=Path, default=SETTINGS.household_db_path)
    parser.add_argument("--qwen4-url", default=DEFAULT_LOCAL_QWEN4_URL)
    parser.add_argument("--model", default=DEFAULT_LOCAL_QWEN4_MODEL)
    parser.add_argument("--stale-days", type=int, default=45)
    parser.add_argument("--no-llm", action="store_true", help="Deterministic rule proposals only")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    consolidator = NightlyFamilyMemoryConsolidator(
        args.db_path,
        local_qwen4_url=args.qwen4_url,
        model_name=args.model,
        stale_days=args.stale_days,
    )
    report = asyncio.run(consolidator.run(use_local_qwen4=not args.no_llm))
    rendered = json.dumps(report.to_dict(), ensure_ascii=False, indent=2)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    sys.exit(main())
