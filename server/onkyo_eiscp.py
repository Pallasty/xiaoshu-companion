"""Lightweight L0 read-only (and L1-ready guarded) eISCP adapter for Onkyo PR-RZ5100.

Room Zone Topology (confirmed 2026-12-18):
- main  -> 客厅 (Living Room: main cinema / hi-fi + Audio Ducking + cinema DND sensor)
- zone2 -> 厨房 (Kitchen: hands-free timers / cooking music, pending speaker wiring)
- zone3 -> 书房 (Study: Xiaoshu stories / English listening / child volume cap, pending wiring)
"""

from __future__ import annotations

import asyncio
import socket
import struct
import time
from dataclasses import dataclass, field
from typing import Any

from .config import SETTINGS

# Standard Onkyo eISCP input source hex codes -> readable labels
INPUT_LABELS: dict[str, str] = {
    "00": "VIDEO1 / VCR",
    "01": "CBL/SAT",
    "02": "GAME",
    "03": "AUX",
    "05": "PC",
    "10": "BD/DVD",
    "11": "STRM BOX",
    "12": "TV",
    "22": "PHONO",
    "23": "CD",
    "24": "FM",
    "25": "AM",
    "2B": "NET / DLNA",
    "2C": "USB",
    "2E": "BLUETOOTH",
}


@dataclass(frozen=True)
class ZoneDefinition:
    zone_id: str  # "main" | "zone2" | "zone3"
    room_name: str
    role: str
    wired: bool
    max_volume_cap: int
    pwr_prefix: str
    vol_prefix: str
    mute_prefix: str
    src_prefix: str


DEFAULT_ZONES: tuple[ZoneDefinition, ...] = (
    ZoneDefinition(
        zone_id="main",
        room_name="客厅",
        role="家庭影院主区 / 影院免打扰感知 / 对话压低音量",
        wired=True,
        max_volume_cap=SETTINGS.onkyo_max_volume,
        pwr_prefix="PWR",
        vol_prefix="MVL",
        mute_prefix="AMT",
        src_prefix="SLI",
    ),
    ZoneDefinition(
        zone_id="zone2",
        room_name="厨房",
        role="做饭免手控音频 / 计时提醒 / 背景音乐",
        wired=False,
        max_volume_cap=min(SETTINGS.onkyo_max_volume, 40),
        pwr_prefix="ZPW",
        vol_prefix="ZVL",
        mute_prefix="ZMT",
        src_prefix="SLZ",
    ),
    ZoneDefinition(
        zone_id="zone3",
        room_name="书房",
        role="小树伴读 / 睡前故事 / 儿童安全音量区",
        wired=False,
        max_volume_cap=min(SETTINGS.onkyo_max_volume, 35),
        pwr_prefix="PW3",
        vol_prefix="VL3",
        mute_prefix="MT3",
        src_prefix="SL3",
    ),
)


@dataclass
class ZoneState:
    zone_id: str
    room_name: str
    role: str
    wired: bool
    max_volume_cap: int
    power: str = "unknown"  # "on" | "standby" | "unknown"
    volume: int | None = None
    muted: bool | None = None
    source: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "zone_id": self.zone_id,
            "room_name": self.room_name,
            "role": self.role,
            "wired": self.wired,
            "max_volume_cap": self.max_volume_cap,
            "power": self.power,
            "volume": self.volume,
            "muted": self.muted,
            "source": self.source,
        }


@dataclass
class OnkyoSnapshot:
    host: str
    port: int
    reachable: bool
    model: str = "Onkyo AVR"
    mac: str = ""
    tcp_responding: bool = False
    cinema_active: bool = False
    control_enabled: bool = False  # L0 read-only by default
    zones: list[ZoneState] = field(default_factory=list)
    checked_at: float = field(default_factory=time.time)
    note: str = ""
    tcp_status: str = "not_checked"

    def to_dict(self) -> dict[str, Any]:
        return {
            "host": self.host,
            "port": self.port,
            "reachable": self.reachable,
            "model": self.model,
            "mac": self.mac,
            "tcp_responding": self.tcp_responding,
            "tcp_status": self.tcp_status,
            "cinema_active": self.cinema_active,
            "control_enabled": self.control_enabled,
            "note": self.note,
            "checked_at": int(self.checked_at),
            "zones": [z.to_dict() for z in self.zones],
        }


def build_eiscp_packet(command: str, destination: str = "1") -> bytes:
    """Wrap an eISCP ASCII command (e.g. 'PWRQSTN') into a binary ISCP v1 frame."""
    payload = f"!{destination}{command}\r\n".encode("ascii")
    header = b"ISCP" + struct.pack(">IIBBBB", 16, len(payload), 1, 0, 0, 0)
    return header + payload


def parse_eiscp_frames(raw: bytes, *, discovery: bool = False) -> list[str]:
    """Extract clean ASCII command strings (without '!1' prefix) from binary ISCP bytes."""
    frames: list[str] = []
    i = 0
    n = len(raw)
    while i + 16 <= n:
        if raw[i : i + 4] != b"ISCP":
            i += 1
            continue
        hdr_sz, data_sz = struct.unpack(">II", raw[i + 4 : i + 12])
        end = i + hdr_sz + data_sz
        if hdr_sz < 16 or end > n:
            break
        payload = raw[i + hdr_sz : end]
        valid_destination = payload.startswith(b"!1") or (discovery and payload.startswith(b"!xECN"))
        if raw[i + 12] == 1 and valid_destination and payload.isascii():
            text = payload[2:].decode("ascii").rstrip("\r\n\x1a\x00")
            if text:
                frames.append(text)
        i = end
    return frames


def parse_discovery_payload(frame: str) -> tuple[str, str]:
    """Parse 'ECNPR-RZ5100/60128/XX/0009B04E2AF8' -> ('PR-RZ5100', '0009B04E2AF8')."""
    if not frame.startswith("ECN"):
        return ("Onkyo AVR", "")
    parts = frame[3:].split("/")
    model = "".join(ch for ch in (parts[0] if parts else "") if ch.isprintable()).strip()
    raw_mac = parts[3] if len(parts) >= 4 else ""
    mac = "".join(ch for ch in raw_mac if ch.isalnum() or ch == ":").strip()
    return (model or "Onkyo AVR", mac)


def apply_eiscp_frames_to_zones(frames: list[str], zones: list[ZoneState]) -> None:
    """Apply parsed eISCP status frames to Main/Zone2/Zone3 ZoneState objects."""
    by_id = {z.zone_id: z for z in zones}
    defs = {d.zone_id: d for d in DEFAULT_ZONES}

    for frame in frames:
        if len(frame) < 5:
            continue
        prefix, val = frame[:3], frame[3:]
        for zid, zdef in defs.items():
            z = by_id.get(zid)
            if z is None:
                continue
            if prefix == zdef.pwr_prefix:
                if val == "01":
                    z.power = "on"
                elif val == "00":
                    z.power = "standby"
            elif prefix == zdef.vol_prefix and val != "N/A":
                try:
                    z.volume = int(val[:2], 16)
                except ValueError:
                    pass
            elif prefix == zdef.mute_prefix:
                if val == "01":
                    z.muted = True
                elif val == "00":
                    z.muted = False
            elif prefix == zdef.src_prefix and val != "N/A":
                code = val[:2].upper()
                z.source = INPUT_LABELS.get(code, f"INPUT_{code}")


@dataclass(frozen=True)
class OnkyoControlResult:
    ok: bool
    action: str
    zone_id: str
    detail: str
    applied_value: int | str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "action": self.action,
            "zone_id": self.zone_id,
            "detail": self.detail,
            "applied_value": self.applied_value,
        }


def get_zone_definition(zone_id: str) -> ZoneDefinition | None:
    for d in DEFAULT_ZONES:
        if d.zone_id == zone_id:
            return d
    return None


def clamp_safe_volume(
    zone_id: str,
    requested_volume: int,
    *,
    enforce_cap: bool | None = None,
) -> int:
    """Clamp volume to protocol range (0-100), or to calibrated per-zone ceiling when enabled."""
    use_cap = SETTINGS.onkyo_volume_cap_enabled if enforce_cap is None else enforce_cap
    if not use_cap:
        return max(0, min(100, int(requested_volume)))
    zdef = get_zone_definition(zone_id)
    cap = zdef.max_volume_cap if zdef is not None else SETTINGS.onkyo_max_volume
    return max(0, min(cap, int(requested_volume)))


class OnkyoEiscpClient:
    """Non-blocking L0 read-only & parent-gated L1 eISCP client with Audio Ducking."""

    def __init__(
        self,
        host: str = SETTINGS.onkyo_host,
        port: int = SETTINGS.onkyo_port,
        cache_ttl_s: float = 8.0,
    ) -> None:
        self.host = host
        self.port = port
        self.cache_ttl_s = cache_ttl_s
        self._cached: OnkyoSnapshot | None = None
        self._pre_duck_volume: int | None = None

    def _probe_sync(self) -> OnkyoSnapshot:
        zones = [
            ZoneState(
                zone_id=d.zone_id,
                room_name=d.room_name,
                role=d.role,
                wired=d.wired,
                max_volume_cap=d.max_volume_cap,
            )
            for d in DEFAULT_ZONES
        ]
        snap = OnkyoSnapshot(
            host=self.host,
            port=self.port,
            reachable=False,
            zones=zones,
            checked_at=time.time(),
        )
        if not self.host:
            snap.note = "未配置 Onkyo IP"
            return snap

        # Discovery confirms identity and reachability, never power.
        udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        udp.settimeout(0.8)
        try:
            udp.sendto(build_eiscp_packet("ECNQSTN", destination="x"), (self.host, self.port))
            data, _ = udp.recvfrom(1024)
            frames = parse_eiscp_frames(data, discovery=True)
            if frames and frames[0].startswith("ECN"):
                snap.reachable = True
                snap.model, snap.mac = parse_discovery_payload(frames[0])
        except Exception:
            pass
        finally:
            udp.close()

        # A connected socket is not a state response. Keep complete frames even
        # if the receiver resets the stream before the end of the read window.
        buf = bytearray()
        snap.tcp_status = "connect_error"
        try:
            with socket.create_connection((self.host, self.port), timeout=0.6) as tcp:
                snap.reachable = True
                snap.tcp_status = "io_error"
                tcp.settimeout(0.35)
                for cmd in ("PWR", "MVL", "AMT", "SLI", "ZPW", "ZVL", "PW3", "VL3"):
                    tcp.sendall(build_eiscp_packet(cmd + "QSTN"))
                snap.tcp_status = "timeout"
                deadline = time.monotonic() + 0.55
                while len(buf) < 65536:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    tcp.settimeout(remaining)
                    try:
                        chunk = tcp.recv(4096)
                    except socket.timeout:
                        break
                    if not chunk:
                        snap.tcp_status = "closed"
                        break
                    buf.extend(chunk)
        except OSError:
            if snap.tcp_status != "connect_error":
                snap.tcp_status = "io_error"

        frames = parse_eiscp_frames(bytes(buf))
        if frames:
            snap.tcp_status = "responding"
            snap.tcp_responding = True
            apply_eiscp_frames_to_zones(frames, snap.zones)
        elif buf:
            snap.tcp_status = "incomplete"

        power = snap.zones[0].power
        snap.cinema_active = power == "on"
        if not snap.reachable:
            snap.note = "局域网暂未响应"
        elif power == "unknown":
            snap.note = "设备可达，主区电源未确认"
        else:
            snap.note = "主区开机" if power == "on" else "主区待机"
        return snap

    async def get_status(self, force: bool = False, l1_enabled: bool = False) -> OnkyoSnapshot:
        now = time.time()
        if not force and self._cached is not None and (now - self._cached.checked_at) < self.cache_ttl_s:
            self._cached.control_enabled = l1_enabled
            return self._cached
        snap = await asyncio.to_thread(self._probe_sync)
        snap.control_enabled = l1_enabled
        self._cached = snap
        return snap

    def _send_command_sync(self, command: str) -> list[str]:
        with socket.create_connection((self.host, self.port), timeout=0.8) as tcp:
            tcp.settimeout(0.45)
            tcp.sendall(build_eiscp_packet(command, destination="1"))
            try:
                data = tcp.recv(4096)
                return parse_eiscp_frames(data)
            except socket.timeout:
                return []

    async def execute_l1(
        self,
        action: str,
        *,
        zone_id: str = "main",
        value: int | str | None = None,
        l1_enabled: bool = False,
        allow_unwired: bool = False,
    ) -> OnkyoControlResult:
        """Execute a reversible L1 command only when explicitly authorized by parent controls."""
        if not l1_enabled:
            return OnkyoControlResult(
                ok=False,
                action=action,
                zone_id=zone_id,
                detail="L1 控制未开启，请在家长面板打开“允许控制客厅功放”开关。",
            )

        zdef = get_zone_definition(zone_id)
        if zdef is None:
            return OnkyoControlResult(ok=False, action=action, zone_id=zone_id, detail=f"未知分区: {zone_id}")
        if not zdef.wired and not allow_unwired:
            return OnkyoControlResult(
                ok=False,
                action=action,
                zone_id=zone_id,
                detail=f"{zdef.room_name}（{zone_id}）音箱尚未接线，已拦截控制指令。",
            )

        cmd = ""
        applied: int | str | None = None
        if action == "mute":
            cmd, applied = f"{zdef.mute_prefix}01", "muted"
        elif action == "unmute":
            cmd, applied = f"{zdef.mute_prefix}00", "unmuted"
        elif action == "power_on":
            cmd, applied = f"{zdef.pwr_prefix}01", "on"
        elif action == "power_standby":
            cmd, applied = f"{zdef.pwr_prefix}00", "standby"
        elif action == "set_volume":
            if value is None:
                return OnkyoControlResult(ok=False, action=action, zone_id=zone_id, detail="缺少目标音量值")
            safe_vol = clamp_safe_volume(zone_id, int(value))
            cmd, applied = f"{zdef.vol_prefix}{safe_vol:02X}", safe_vol
        elif action in ("volume_up", "volume_down"):
            snap = await self.get_status(force=True, l1_enabled=True)
            zstate = next((z for z in snap.zones if z.zone_id == zone_id), None)
            if zstate is None or zstate.power == "unknown":
                return OnkyoControlResult(False, action, zone_id, f"{zdef.room_name}功放电源未确认，未调音量。")
            if zstate.power != "on":
                return OnkyoControlResult(
                    ok=False,
                    action=action,
                    zone_id=zone_id,
                    detail=f"{zdef.room_name}功放当前未开机，无需调音量。",
                )
            delta = int(value) if value is not None else (4 if action == "volume_up" else -4)
            base_vol = zstate.volume if zstate.volume is not None else 25
            safe_vol = clamp_safe_volume(zone_id, base_vol + delta)
            cmd, applied = f"{zdef.vol_prefix}{safe_vol:02X}", safe_vol
        elif action == "select_source":
            code = str(value or "").upper()
            if code not in INPUT_LABELS:
                return OnkyoControlResult(ok=False, action=action, zone_id=zone_id, detail=f"不支持的信源代码: {code}")
            cmd, applied = f"{zdef.src_prefix}{code}", INPUT_LABELS[code]
        else:
            return OnkyoControlResult(ok=False, action=action, zone_id=zone_id, detail=f"不支持的 L1 动作: {action}")

        try:
            await asyncio.to_thread(self._send_command_sync, cmd)
            self._cached = None  # Invalidate cached snapshot after mutation
            return OnkyoControlResult(
                ok=True,
                action=action,
                zone_id=zone_id,
                detail=f"{zdef.room_name}已执行 {action} ({applied})",
                applied_value=applied,
            )
        except Exception as exc:
            return OnkyoControlResult(ok=False, action=action, zone_id=zone_id, detail=f"发送失败: {exc}")

    async def duck_living_room(self, *, l1_enabled: bool = False, drop_steps: int = 8) -> bool:
        """Temporarily lower Living Room AVR volume while Xiaoshu talks (only if playing & authorized)."""
        if not l1_enabled or self._pre_duck_volume is not None:
            return False
        snap = await self.get_status(force=False, l1_enabled=True)
        main = snap.zones[0] if snap.zones else None
        if main is None or main.power != "on" or main.muted or main.volume is None or main.volume <= 12:
            return False
        ducked = max(10, main.volume - drop_steps)
        res = await self.execute_l1("set_volume", zone_id="main", value=ducked, l1_enabled=True)
        if res.ok:
            self._pre_duck_volume = main.volume
            return True
        return False

    async def restore_living_room(self, *, l1_enabled: bool = False) -> bool:
        """Restore Living Room AVR volume after Xiaoshu finishes speaking."""
        if self._pre_duck_volume is None:
            return False
        orig = self._pre_duck_volume
        self._pre_duck_volume = None
        if not l1_enabled:
            return False
        res = await self.execute_l1("set_volume", zone_id="main", value=orig, l1_enabled=True)
        return res.ok
