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
os.environ["FREEHAND_HOME"] = str(_TEST_ROOT / "freehand")
os.environ.pop("OPENAI_API_KEY", None)


import pytest


@pytest.fixture
def legacy_2b(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests exercise the optional 2B branch with a mocked fast_decide."""
    from dataclasses import replace
    from server import app as application

    monkeypatch.setattr(application, "SETTINGS", replace(application.SETTINGS, fast_2b_enabled=True))


def parent_headers() -> dict[str, str]:
    """Use an actual temporary administrator grant for privileged integration tests."""
    from server.app import RUNTIME

    return {"X-Advanced-Token": RUNTIME.issue_advanced_token("dad")[0]}
