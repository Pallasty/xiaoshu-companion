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
    power: str = "standby"  # "on" | "standby" | "unknown"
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "host": self.host,
            "port": self.port,
            "reachable": self.reachable,
            "model": self.model,
            "mac": self.mac,
            "tcp_responding": self.tcp_responding,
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


def parse_eiscp_frames(raw: bytes) -> list[str]:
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
        text = raw[i + hdr_sz : end].decode("ascii", errors="ignore").strip("\r\n\x1a\x00 ")
        if text.startswith("!") and len(text) > 2:
            frames.append(text[2:])
        elif text:
            frames.append(text)
        i = end
    return frames


def parse_discovery_payload(frame: str) -> tuple[str, str]:
    """Parse 'ECNPR-RZ5100/60128/XX/0009B04E2AF8' -> ('PR-RZ5100', '0009B04E2AF8')."""
    if not frame.startswith("ECN"):
        return ("Onkyo AVR", "")
    parts = frame[3:].split("/")
    model = parts[0].strip() if parts else "Onkyo AVR"
    mac = parts[3].strip() if len(parts) >= 4 else ""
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


def clamp_safe_volume(zone_id: str, requested_volume: int) -> int:
    """Hard deterministic volume ceiling per zone (protects children and speakers)."""
    cap = SETTINGS.onkyo_max_volume
    for d in DEFAULT_ZONES:
        if d.zone_id == zone_id:
            cap = d.max_volume_cap
            break
    return max(0, min(cap, int(requested_volume)))


class OnkyoEiscpClient:
    """Non-blocking L0 read-only eISCP probe client with short-TTL caching."""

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

        # 1. Read-only UDP eISCP discovery beacon (always replies even in Network Standby).
        udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        udp.settimeout(0.8)
        try:
            udp.sendto(build_eiscp_packet("ECNQSTN", destination="x"), (self.host, self.port))
            data, _ = udp.recvfrom(1024)
            frames = parse_eiscp_frames(data)
            if frames:
                snap.reachable = True
                snap.model, snap.mac = parse_discovery_payload(frames[0])
        except Exception:
            pass
        finally:
            udp.close()

        # 2. Read-only TCP QSTN query for all 3 zones (silently times out if AVR is in standby).
        try:
            with socket.create_connection((self.host, self.port), timeout=0.6) as tcp:
                snap.reachable = True
                tcp.settimeout(0.35)
                qcmds = (
                    "PWRQSTN",
                    "MVLQSTN",
                    "AMTQSTN",
                    "SLIQSTN",
                    "ZPWQSTN",
                    "ZVLQSTN",
                    "PW3QSTN",
                    "VL3QSTN",
                )
                for cmd in qcmds:
                    tcp.sendall(build_eiscp_packet(cmd, destination="1"))
                buf = b""
                deadline = time.monotonic() + 0.55
                while time.monotonic() < deadline:
                    try:
                        chunk = tcp.recv(4096)
                        if not chunk:
                            break
                        buf += chunk
                    except socket.timeout:
                        break
                frames = parse_eiscp_frames(buf)
                if frames:
                    snap.tcp_responding = True
                    apply_eiscp_frames_to_zones(frames, snap.zones)
        except Exception:
            pass

        main_zone = snap.zones[0]
        snap.cinema_active = main_zone.power == "on"
        if snap.reachable and not snap.tcp_responding:
            snap.note = "网络待机中（已发现设备，开机后自动同步主区/2区/3区实时音量与信源）"
        elif snap.reachable:
            snap.note = "实时在线（eISCP L0 只读模式）"
        else:
            snap.note = "局域网暂未响应"
        return snap

    async def get_status(self, force: bool = False) -> OnkyoSnapshot:
        now = time.time()
        if not force and self._cached is not None and (now - self._cached.checked_at) < self.cache_ttl_s:
            return self._cached
        snap = await asyncio.to_thread(self._probe_sync)
        self._cached = snap
        return snap
