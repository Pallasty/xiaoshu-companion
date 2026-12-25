"""Isolated unit tests for Wave 3C `server/satellite_hub.py`."""

from __future__ import annotations

import pytest

from server.satellite_hub import SatelliteHub


class _FakeClock:
    def __init__(self, start: float = 1700000000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


# ---------------------------------------------------------------------------
# 1. Registry & ESP32 / public_living_room hard trust-tier lock
# ---------------------------------------------------------------------------
def test_registry_forces_esp32_box_into_t0_public_domain() -> None:
    hub = SatelliteHub(clock=_FakeClock())
    # Attempt to register esp32_box as member_terminal with bound_member_id
    rec = hub.register_satellite(
        body_id="body-esp32-living",
        kind="esp32_box",
        room="living_room",
        trust_tier="member_terminal",
        bound_member_id="child",
    )
    assert rec.trust_tier == "public_living_room"
    assert rec.bound_member_id is None
    assert rec.is_public_domain is True
    assert rec.memory_domain == "T0_public"

    with pytest.raises(ValueError):
        hub.register_satellite(body_id="bad-kind", kind="robot_arm", room="living_room")

    with pytest.raises(ValueError):
        hub.register_satellite(body_id="bad-tier", kind="pad", room="living_room", trust_tier="admin")


# ---------------------------------------------------------------------------
# 2. Single-point SpeechLease (anti-race, TTL expiry, explicit release)
# ---------------------------------------------------------------------------
def test_speech_lease_prevents_room_race_and_supports_ttl_and_release() -> None:
    clock = _FakeClock()
    hub = SatelliteHub(default_lease_ttl_s=10.0, clock=clock)
    hub.register_satellite(
        body_id="body-pad-living",
        kind="pad",
        room="living_room",
        trust_tier="public_living_room",
    )
    hub.register_satellite(
        body_id="body-esp32-living",
        kind="esp32_box",
        room="living_room",
        trust_tier="public_living_room",
    )

    # Pad acquires room speech lease
    d1 = hub.acquire_speech_lease("body-pad-living", turn_id="t1")
    assert d1.acquired is True and d1.lease is not None

    # Concurrent trigger on ESP32 in the SAME room is blocked (prevents multi-device echo/race)
    d2 = hub.acquire_speech_lease("body-esp32-living", turn_id="t2")
    assert d2.acquired is False
    assert d2.reason == "room_lease_held"
    assert d2.holder_body_id == "body-pad-living"

    # Same body can renew its own lease
    d_renew = hub.acquire_speech_lease("body-pad-living", turn_id="t1b", ttl_s=12.0)
    assert d_renew.acquired is True and d_renew.renewed is True
    assert d_renew.lease is not None and d_renew.lease.lease_id == d1.lease.lease_id

    # Explicit release immediately unblocks the other terminal
    assert hub.release_speech_lease(lease_id=d1.lease.lease_id) is True
    d3 = hub.acquire_speech_lease("body-esp32-living", turn_id="t3", ttl_s=5.0)
    assert d3.acquired is True and d3.lease is not None

    # Advance clock past TTL -> lease auto-expires and pad can acquire again
    clock.advance(5.1)
    d4 = hub.acquire_speech_lease("body-pad-living", turn_id="t4")
    assert d4.acquired is True and d4.lease is not None


def test_speech_lease_prevents_same_member_cross_device_race_and_private_reply_never_leaks() -> None:
    clock = _FakeClock()
    hub = SatelliteHub(clock=clock)
    hub.register_satellite(
        body_id="body-phone-mom",
        kind="phone",
        room="kitchen",
        trust_tier="member_terminal",
        bound_member_id="mom",
    )
    hub.register_satellite(
        body_id="body-desktop-mom",
        kind="desktop",
        room="study",
        trust_tier="member_terminal",
        bound_member_id="mom",
    )
    hub.register_satellite(
        body_id="body-pad-living",
        kind="pad",
        room="living_room",
        trust_tier="public_living_room",
    )

    # Mom speaks on her phone in kitchen
    d_phone = hub.acquire_speech_lease("body-phone-mom", member_id="mom", turn_id="mom-t1")
    assert d_phone.acquired is True and d_phone.lease is not None

    # Mom's desktop in study cannot steal/race the same member's turn
    d_desk = hub.acquire_speech_lease("body-desktop-mom", member_id="mom", turn_id="mom-t2")
    assert d_desk.acquired is False
    assert d_desk.reason == "member_lease_held"
    assert d_desk.holder_body_id == "body-phone-mom"

    # Private reply routes STRICTLY back to initiating phone (never desktop or living-room pad)
    route = hub.route_reply(
        initiating_body_id="body-phone-mom",
        lease_id=d_phone.lease.lease_id,
        reply_text="已帮你记住明天上午十点牙医预约。",
        member_id="mom",
        contains_personal_memory=True,
        memory_scopes=["family:member:mom"],
        action_tier="L0",
    )
    assert route.ok is True
    assert route.target_body_ids == ("body-phone-mom",)
    assert route.domain == "member_scoped"

    # Another terminal cannot hijack that lease_id
    hijack = hub.route_reply(
        initiating_body_id="body-desktop-mom",
        lease_id=d_phone.lease.lease_id,
        reply_text="hijack",
        member_id="mom",
    )
    assert hijack.ok is False
    assert hijack.reason == "lease_owner_mismatch"
    assert hijack.target_body_ids == ()

    # Cross-member reply on mom's bound terminal is rejected
    cross_member = hub.route_reply(
        initiating_body_id="body-phone-mom",
        lease_id=d_phone.lease.lease_id,
        reply_text="kid private note",
        member_id="child",
    )
    assert cross_member.ok is False
    assert cross_member.reason == "bound_member_mismatch"


# ---------------------------------------------------------------------------
# 3. Parent-authorized Household Broadcast (fan-out, DND, screensaver wake)
# ---------------------------------------------------------------------------
def test_household_broadcast_requires_parent_auth_and_honors_dnd_and_screensaver_wake() -> None:
    clock = _FakeClock()
    hub = SatelliteHub(clock=clock)
    hub.register_satellite(
        body_id="body-pad-living",
        kind="pad",
        room="living_room",
        trust_tier="public_living_room",
        idle_screensaver=True,
        online=True,
    )
    hub.register_satellite(
        body_id="body-esp32-study",
        kind="esp32_box",
        room="study",
        trust_tier="public_living_room",
        online=True,
        dnd=True,
    )
    hub.register_satellite(
        body_id="body-phone-dad",
        kind="phone",
        room="kitchen",
        trust_tier="member_terminal",
        bound_member_id="dad",
        online=True,
    )
    hub.register_satellite(
        body_id="body-pad-bedroom",
        kind="pad",
        room="bedroom",
        trust_tier="member_terminal",
        online=False,
    )

    # 1. Unauthorized broadcast is rejected
    unauth = hub.broadcast(
        category="meal_ready",
        message="开饭啦！",
        actor="child",
        parent_authorized=False,
    )
    assert unauth.ok is False
    assert unauth.reason == "parent_authorization_required"
    assert unauth.deliveries == ()

    # 2. Personal memory is forbidden in broadcasts
    leaky = hub.broadcast(
        category="family_notice",
        message="妈妈的私人备忘",
        actor="parent",
        parent_authorized=True,
        contains_personal_memory=True,
    )
    assert leaky.ok is False
    assert leaky.reason == "personal_memory_forbidden_in_broadcast"

    # 3. Authorized broadcast fans out to online non-DND terminals, wakes idle screensaver
    res = hub.broadcast(
        category="meal_ready",
        message="开饭啦，大家洗手吃饭！",
        actor="parent",
        parent_authorized=True,
    )
    assert res.ok is True
    delivered_ids = {d.body_id for d in res.deliveries}
    assert delivered_ids == {"body-pad-living", "body-phone-dad"}
    assert set(res.skipped_body_ids) == {"body-esp32-study", "body-pad-bedroom"}
    assert res.woken_body_ids == ("body-pad-living",)
    assert hub.get_satellite("body-pad-living").idle_screensaver is False
    assert res.event_hash != ""

    # 4. Emergency alert with override_dnd=True reaches DND study box
    emerg = hub.broadcast(
        category="emergency_alert",
        message="厨房烟雾传感器告警！",
        actor="parent",
        parent_authorized=True,
        override_dnd=True,
    )
    assert emerg.ok is True
    assert "body-esp32-study" in {d.body_id for d in emerg.deliveries}
    assert hub.verify_event_spine() is True


# ---------------------------------------------------------------------------
# 4. ESP32 & public_living_room hard isolation (zero personal memory / L2 leakage)
# ---------------------------------------------------------------------------
def test_esp32_and_public_room_zero_personal_memory_and_l2_leakage() -> None:
    hub = SatelliteHub(clock=_FakeClock())
    hub.register_satellite(
        body_id="body-esp32-hall",
        kind="esp32_box",
        room="living_room",
        trust_tier="public_living_room",
    )
    hub.register_satellite(
        body_id="body-pad-public",
        kind="pad",
        room="kitchen",
        trust_tier="public_living_room",
    )
    hub.register_satellite(
        body_id="body-phone-child",
        kind="phone",
        room="bedroom",
        trust_tier="member_terminal",
        bound_member_id="child",
    )

    # Scopes: public satellites ALWAYS get [] (zero memory scopes)
    assert hub.allowed_memory_scopes_for_satellite("body-esp32-hall", member_id="child") == []
    assert hub.allowed_memory_scopes_for_satellite("body-pad-public", member_id="mom", member_role="parent") == []
    # Member terminal gets its own scoped family memories, and [] for another member
    assert hub.allowed_memory_scopes_for_satellite("body-phone-child", member_id="child") == [
        "family:member:child",
        "family:shared",
    ]
    assert hub.allowed_memory_scopes_for_satellite("body-phone-child", member_id="mom") == []

    # Acquire lease on ESP32
    lease = hub.acquire_speech_lease("body-esp32-hall").lease
    assert lease is not None

    # Personal memory blocked on ESP32
    r_mem = hub.route_reply(
        initiating_body_id="body-esp32-hall",
        lease_id=lease.lease_id,
        reply_text="你昨天日记写了...",
        contains_personal_memory=True,
        memory_scopes=["family:member:child"],
    )
    assert r_mem.ok is False
    assert r_mem.reason == "public_domain_isolation_violation"
    assert "personal_memory" in r_mem.blocked_fields
    assert "scope:family:member:child" in r_mem.blocked_fields

    # Personal history blocked on ESP32
    r_hist = hub.route_reply(
        initiating_body_id="body-esp32-hall",
        lease_id=lease.lease_id,
        reply_text="上次历史...",
        personal_history=[{"turn": "private"}],
    )
    assert r_hist.ok is False
    assert "personal_history" in r_hist.blocked_fields

    # L2 control blocked on ESP32
    r_l2 = hub.route_reply(
        initiating_body_id="body-esp32-hall",
        lease_id=lease.lease_id,
        reply_text="正在解锁前门",
        action_tier="L2",
    )
    assert r_l2.ok is False
    assert "action_tier:L2" in r_l2.blocked_fields

    # Clean T0 public reply succeeds on ESP32
    r_ok = hub.route_reply(
        initiating_body_id="body-esp32-hall",
        lease_id=lease.lease_id,
        reply_text="今天晴，最高气温 22 度。",
        action_tier="L0",
    )
    assert r_ok.ok is True
    assert r_ok.target_body_ids == ("body-esp32-hall",)
    assert r_ok.domain == "T0_public"

    # Payload sanitizer strips all private keys for public satellites
    sanitized, stripped = hub.sanitize_payload_for_satellite(
        "body-esp32-hall",
        {
            "reply": "hello",
            "personal_memories": ["secret"],
            "member_history": [{"msg": "private"}],
            "l2_actions": ["unlock_door"],
        },
    )
    assert sanitized == {"reply": "hello", "memory_domain": "T0_public"}
    assert set(stripped) == {"personal_memories", "member_history", "l2_actions"}

    # Snapshot & hash-chain verification
    snap = hub.snapshot()
    assert snap["event_spine_valid"] is True
    assert snap["event_count"] >= 4
