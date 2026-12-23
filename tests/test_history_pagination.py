"""Tests for cursor-paginated conversation history (`before_id` / `has_more`)."""

from __future__ import annotations

from conftest import parent_headers
from pathlib import Path

from fastapi.testclient import TestClient

from server.app import RUNTIME, app
from server.household_store import HouseholdStore


def test_history_before_id_cursor_pagination(tmp_path: Path, monkeypatch):
    store = HouseholdStore(tmp_path / "household.db", retention_days=30)
    monkeypatch.setattr(RUNTIME, "store", store)

    # Seed 5 turns for dad and 2 turns for child
    for i in range(1, 6):
        store.record_turn(
            member_id="dad",
            session_id="s1",
            device_name="pad",
            user_text=f"dad question {i}",
            assistant_text=f"dad answer {i}",
            route="local",
        )
    for i in range(1, 3):
        store.record_turn(
            member_id="child",
            session_id="s2",
            device_name="pad",
            user_text=f"child question {i}",
            assistant_text=f"child answer {i}",
            route="local",
        )

    client = TestClient(app, headers=parent_headers())

    # Page 1: latest 2 turns for dad -> has_more=True
    p1 = client.get("/api/household/history?member_id=dad&limit=2").json()
    assert [t["user_text"] for t in p1["turns"]] == ["dad question 5", "dad question 4"]
    assert p1["has_more"] is True
    assert p1["next_before_id"] == p1["turns"][-1]["id"]

    # Page 2: next 2 older turns -> has_more=True
    p2 = client.get(f"/api/household/history?member_id=dad&limit=2&before_id={p1['next_before_id']}").json()
    assert [t["user_text"] for t in p2["turns"]] == ["dad question 3", "dad question 2"]
    assert p2["has_more"] is True
    assert p2["next_before_id"] == p2["turns"][-1]["id"]

    # Page 3: final 1 turn -> has_more=False
    p3 = client.get(f"/api/household/history?member_id=dad&limit=2&before_id={p2['next_before_id']}").json()
    assert [t["user_text"] for t in p3["turns"]] == ["dad question 1"]
    assert p3["has_more"] is False

    # Child history remains strictly isolated
    pc = client.get("/api/household/history?member_id=child&limit=5").json()
    assert [t["user_text"] for t in pc["turns"]] == ["child question 2", "child question 1"]
    assert pc["has_more"] is False
