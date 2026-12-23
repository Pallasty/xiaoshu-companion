"""Read public AB skill status. No household metrics, model requests or writes."""
from __future__ import annotations

import json

from server.ab_bridge import AgentBridgeAdapter
from server.skill_catalog import directory


def main() -> None:
    ab = AgentBridgeAdapter()
    if not ab.memory_ready():
        raise SystemExit("Family AB unavailable")
    print(json.dumps(directory(ab), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
