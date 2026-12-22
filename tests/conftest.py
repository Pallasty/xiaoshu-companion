"""Isolate every test run from the live household / Agent-Bridge databases.

This must run before any test module imports `server.app` (SETTINGS reads the
env vars at import time). Without it, tests that call
`DELETE /api/household/history` wipe the real conversation history.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

_TEST_ROOT = Path(tempfile.mkdtemp(prefix="xiaoshu_pytest_isolated_"))
os.environ["XIAOSHU_HOUSEHOLD_DB"] = str(_TEST_ROOT / "household.db")
os.environ["XIAOSHU_AB_DB"] = str(_TEST_ROOT / "ab_state.db")
os.environ["XIAOSHU_RUNTIME_DIR"] = str(_TEST_ROOT / "runtime")
os.environ.setdefault("XIAOSHU_FAST_2B_ENABLED", "1")
