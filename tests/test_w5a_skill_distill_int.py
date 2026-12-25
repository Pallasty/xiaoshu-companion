"""Integration tests for Wave 5A (`W5A-INT` / P3): D-Skill / SKILL-KD runtime wiring."""

from __future__ import annotations

from fastapi.testclient import TestClient

from server import app as app_mod


def test_runtime_wires_skill_distiller_and_student_on_shared_stores() -> None:
    assert app_mod.RUNTIME.skill_distiller.contracts is app_mod.RUNTIME.skill_contracts
    assert app_mod.RUNTIME.skill_distiller.anti_patterns is app_mod.RUNTIME.skill_anti_patterns
    assert app_mod.RUNTIME.skill_student.contracts is app_mod.RUNTIME.skill_contracts


def test_parent_skills_distillation_endpoint_and_status_exposure() -> None:
    client = TestClient(app_mod.app)

    # Unauthorized caller rejected
    r_unauth = client.get("/api/parent/skills/distillation")
    assert r_unauth.status_code == 403

    tok, _ = app_mod.RUNTIME.issue_advanced_token("parent")
    headers = {"X-Advanced-Token": tok}

    r_ok = client.get("/api/parent/skills/distillation", headers=headers)
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["ok"] is True
    assert body["enabled"] is True
    assert isinstance(body["active_skills"], list)
    assert "student" in body and "distiller" in body
    assert body["governance"]["public_bounded_tasks_only"] is True
    assert body["governance"]["zero_eval_exec"] is True
    assert body["governance"]["contrastive_gate_required"] is True

    # Also exposed read-only in /api/parent/status and /api/household/skills
    r_parent = client.get("/api/parent/status", headers=headers)
    assert r_parent.status_code == 200
    assert r_parent.json()["skill_distillation"]["enabled"] is True

    r_skills = client.get("/api/household/skills", headers=headers)
    assert r_skills.status_code == 200
    assert r_skills.json()["skill_distillation"]["enabled"] is True
