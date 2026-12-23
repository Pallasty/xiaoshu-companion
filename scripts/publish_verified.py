"""Publish inspected resources or verify a local AB partition without contacting any model."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from server.ab_bridge import AgentBridgeAdapter
from server.verified import (
    LESSONS, PublicCoach, Resource, _record, catalog, identify, publish,
    publish_catalog, verified_examples,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--apply", action="store_true")
    action.add_argument("--check", action="store_true")
    action.add_argument("--query", help="Match only reviewed public requests, never consult personal data")
    parser.add_argument("--examples", type=Path, help="Optional numeric JSON file for --apply")
    parser.add_argument("--topic", choices=LESSONS)
    args = parser.parse_args()
    if (args.examples or args.topic) and not (args.apply and args.examples and args.topic):
        parser.error("use --apply --topic TOPIC --examples FILE together")
    ab = AgentBridgeAdapter()
    if Path(ab.db_path) != Path.home() / ".agent-bridge-secure/data/agent-bridge/family/state.db":
        raise SystemExit("Unexpected family store")
    if not ab.memory_ready():
        raise SystemExit("AB family partition unavailable")
    if args.apply:
        if args.examples:
            body = args.examples.read_text().strip()
            key = Resource(args.topic, "practice").key + "_examples"
            if not asyncio.run(publish(ab, key, body)):
                raise SystemExit("Rejected or unavailable")
            print("published and read back", key)
        else:
            print("published and read back", asyncio.run(publish_catalog(ab)))
    elif args.check:
        specs = catalog()
        valid = sum(_record(ab, spec.key) == spec.reviewed() for spec in specs)
        practice = [topic for topic in LESSONS if verified_examples(
            topic, _record(ab, Resource(topic, "practice").key + "_examples") or ""
        )]
        print(json.dumps(dict(valid=valid, total=len(specs), practice=practice)))
        if valid != len(specs):
            raise SystemExit(1)
    elif args.query is not None:
        request = identify(args.query)
        result = asyncio.run(PublicCoach().answer(ab, request, lambda: False)) if request else None
        if not result:
            raise SystemExit("No verified public answer")
        print(result.source, result.text)
    else:
        print("preview", [r.key for r in catalog()])


if __name__ == "__main__":
    main()
