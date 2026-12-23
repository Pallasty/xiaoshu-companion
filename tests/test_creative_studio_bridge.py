"""Isolated unit tests for `server/creative_studio_bridge.py` (W5)."""

from __future__ import annotations

import json
import socket
import threading
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from server.creative_studio_bridge import (
    CreativeBridgeError,
    CreativeStudioBridge,
    RevisionConflictError,
    confined_path,
)


def _create_sample_image(path: Path, size: tuple[int, int] = (200, 120), color: tuple[int, int, int] = (80, 140, 200)) -> Path:
    img = Image.new("RGB", size, color=color)
    img.save(path)
    return path


class _MockPhotoCraftServer:
    """Minimal localhost JSON-lines TCP server speaking the photocraft-agent-tools protocol."""

    def __init__(self, workspace: Path, *, doc_path: str, doc_revision: int, token: str = "secret-tok") -> None:
        self.workspace = workspace
        self.doc_path = doc_path
        self.doc_revision = doc_revision
        self.token = token
        self.commands_seen: list[tuple[str, Any]] = []
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.bind(("127.0.0.1", 0))
        self.port = self._sock.getsockname()[1]
        self._sock.listen(4)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def start(self) -> None:
        agent_dir = self.workspace / ".agent"
        agent_dir.mkdir(parents=True, exist_ok=True)
        token_file = agent_dir / "tok"
        token_file.write_text(self.token, encoding="utf-8")
        (agent_dir / "session.json").write_text(
            json.dumps({"port": self.port, "token": str(token_file)}),
            encoding="utf-8",
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        self._thread.join(timeout=2)

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except OSError:
                break
            with conn:
                stream = conn.makefile("rwb")
                authed = False
                for raw_line in stream:
                    req = json.loads(raw_line.decode("utf-8"))
                    rid = req["id"]
                    method = req["method"]
                    params = req.get("params") or {}
                    self.commands_seen.append((method, params))
                    if method == "auth":
                        if params.get("token") == self.token:
                            authed = True
                            reply = {"id": rid, "ok": True, "result": {"authed": True}}
                        else:
                            reply = {"id": rid, "ok": False, "error": "bad token"}
                    elif not authed:
                        reply = {"id": rid, "ok": False, "error": "unauthenticated"}
                    elif method == "engine.execute" and params.get("command") == "document.inspect":
                        reply = {
                            "id": rid,
                            "ok": True,
                            "result": {
                                "path": self.doc_path,
                                "revision": self.doc_revision,
                                "width": 200,
                                "height": 120,
                            },
                        }
                    elif method == "engine.execute" and params.get("command") == "image.crop":
                        reply = {"id": rid, "ok": True, "result": {"cropped": True}}
                    elif method == "app.save":
                        out_file = self.workspace / params["path"]
                        _create_sample_image(out_file, size=(80, 60))
                        reply = {"id": rid, "ok": True, "result": {"saved": params["path"]}}
                    else:
                        reply = {"id": rid, "ok": False, "error": f"unsupported: {method}"}
                    stream.write((json.dumps(reply) + "\n").encode("utf-8"))
                    stream.flush()


def test_offline_pillow_fallback_pipeline(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    external_src = _create_sample_image(tmp_path / "drawing.png", size=(240, 160))

    bridge = CreativeStudioBridge(workspace)
    imp = bridge.execute("import_copy", source=external_src)
    assert imp.ok is True
    assert (workspace / imp.output_path).is_file()

    cropped = bridge.execute(
        "crop",
        rel_path=imp.output_path,
        output_rel="out/cropped.png",
        x=10,
        y=10,
        width=120,
        height=80,
    )
    assert cropped.ok is True
    assert cropped.backend == "local_pillow_fallback"
    assert cropped.degraded is True
    assert (cropped.width, cropped.height) == (120, 80)

    bright = bridge.execute(
        "deshadow_brighten",
        rel_path="out/cropped.png",
        output_rel="out/bright.png",
    )
    assert bright.ok is True
    assert (workspace / "out/bright.png").is_file()

    card = bridge.execute(
        "export_growth_card",
        rel_path="out/bright.png",
        output_rel="out/card.png",
        title="My Leaf Study",
        subtitle="2026-12-23",
    )
    assert card.ok is True
    assert card.width > 120 and card.height > 80


def test_photocraft_loopback_protocol_and_revision_conflict(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    _create_sample_image(workspace / "art.png", size=(200, 120))

    server = _MockPhotoCraftServer(workspace, doc_path="art.png", doc_revision=5)
    server.start()
    try:
        bridge = CreativeStudioBridge(workspace)

        # Revision mismatch must fail closed without saving
        with pytest.raises(RevisionConflictError):
            bridge.crop(
                rel_path="art.png",
                output_rel="bad_rev.png",
                x=0,
                y=0,
                width=80,
                height=60,
                expected_revision=4,
            )
        assert not (workspace / "bad_rev.png").exists()

        # Matching revision succeeds via PhotoCraft collaboration backend
        res = bridge.crop(
            rel_path="art.png",
            output_rel="good_rev.png",
            x=0,
            y=0,
            width=80,
            height=60,
            expected_revision=5,
        )
        assert res.ok is True
        assert res.backend == "photocraft_agent"
        assert res.degraded is False
        assert (res.width, res.height) == (80, 60)
    finally:
        server.stop()


def test_security_boundaries_reject_traversal_overwrite_non_loopback_and_unknown_actions(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    _create_sample_image(workspace / "art.png")

    # Non-loopback host rejected
    with pytest.raises(CreativeBridgeError):
        CreativeStudioBridge(workspace, host="192.168.1.9")

    bridge = CreativeStudioBridge(workspace)

    # Unknown / destructive action rejected fail-closed
    with pytest.raises(CreativeBridgeError):
        bridge.execute("delete", rel_path="art.png")
    with pytest.raises(CreativeBridgeError):
        bridge.execute("shell", cmd="id")

    # Path traversal, absolute path, and .agent internal directory rejected
    for bad in ("../escape.png", "/etc/passwd", ".agent/session.json", ".agent/out.png"):
        with pytest.raises(CreativeBridgeError):
            confined_path(workspace, bad)

    # Symlink escaping workspace rejected
    outside = _create_sample_image(tmp_path / "outside.png")
    escape_link = workspace / "link_out.png"
    escape_link.symlink_to(outside)
    with pytest.raises(CreativeBridgeError):
        confined_path(workspace, "link_out.png")

    # Overwriting existing output file rejected
    with pytest.raises(CreativeBridgeError):
        bridge.crop(
            rel_path="art.png",
            output_rel="art.png",
            x=0,
            y=0,
            width=50,
            height=50,
        )
