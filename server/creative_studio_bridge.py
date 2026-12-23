"""Offline Creative Studio Bridge: whitelisted PhotoCraft collaboration adapter + local fallback.

Security invariants (aligned with `photocraft-agent-tools/agent.py`):
- Strictly loopback-only (`127.0.0.1`); rejects any non-loopback host.
- Confines all relative file paths strictly inside the configured workspace root; blocks `..`,
  absolute paths, symlinks escaping workspace, and internal `.agent` files.
- Refuses overwriting existing output files (`require_new`).
- Verifies document identity + revision (`assert_document`) before any PhotoCraft mutation.
- Whitelists ONLY child-safe creative actions (`import_copy`, `crop`, `deshadow_brighten`,
  `export_growth_card`); rejects unknown or destructive actions fail-closed.
- Gracefully falls back to local Pillow processing inside the confined workspace when PhotoCraft
  collaboration mode is not running.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import socket
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageEnhance, ImageOps

logger = logging.getLogger("xiaoshu.creative_studio_bridge")

ALLOWED_ACTIONS = frozenset(
    {
        "import_copy",
        "crop",
        "deshadow_brighten",
        "export_growth_card",
    }
)
ALLOWED_IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp"})
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MiB
MAX_IMAGE_DIMENSION = 4096
MAX_REPLY_BYTES = 4 * 1024 * 1024  # 4 MiB


class CreativeBridgeError(ValueError):
    """Raised when a creative studio request violates safety, path, or revision invariants."""


class RevisionConflictError(CreativeBridgeError):
    """Raised when the active document or revision changed before a mutation."""


@dataclass(frozen=True)
class CreativeActionResult:
    ok: bool
    action: str
    backend: str  # "photocraft_agent" | "local_pillow_fallback"
    output_path: str = ""
    sha256: str = ""
    width: int = 0
    height: int = 0
    degraded: bool = False
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "action": self.action,
            "backend": self.backend,
            "output_path": self.output_path,
            "sha256": self.sha256,
            "width": self.width,
            "height": self.height,
            "degraded": self.degraded,
            "detail": self.detail,
        }


def confined_path(root: Path, rel_name: str) -> Path:
    """Resolve a relative path strictly inside `root`, rejecting traversal and `.agent` access."""
    if not isinstance(rel_name, str) or not rel_name.strip():
        raise CreativeBridgeError("需要提供工作区内的相对路径")
    p = Path(rel_name)
    if p.is_absolute() or ".." in p.parts:
        raise CreativeBridgeError("禁止绝对路径或目录穿越（..）")
    root_resolved = root.resolve()
    dest = (root_resolved / p).resolve()
    if dest == root_resolved or not dest.is_relative_to(root_resolved):
        raise CreativeBridgeError("目标路径越出工作区边界")
    agent_dir = root_resolved / ".agent"
    if dest == agent_dir or dest.is_relative_to(agent_dir):
        raise CreativeBridgeError("禁止访问内部 .agent 控制目录")
    return dest


def require_new(path: Path) -> None:
    """Refuse overwriting an existing file or dangling symlink."""
    if path.exists() or path.is_symlink():
        raise CreativeBridgeError(f"输出文件已存在，请更换文件名: {path.name}")


def assert_loopback(host: str) -> str:
    clean = (host or "").strip()
    if clean != "127.0.0.1":
        raise CreativeBridgeError("仅允许连接本机回环地址 127.0.0.1")
    return clean


def assert_document(doc: dict[str, Any], expected_revision: int, expected_path: str) -> None:
    """Mirror photocraft-agent-tools revision + active document identity check."""
    if not isinstance(doc, dict):
        raise RevisionConflictError("缺少当前文档状态")
    if doc.get("revision") != expected_revision:
        raise RevisionConflictError(
            f"文档修订号已变化（预期 {expected_revision}，实际 {doc.get('revision')}），请重新检查"
        )
    if doc.get("path") != expected_path:
        raise RevisionConflictError(
            f"当前打开文档已切换（预期 {expected_path}，实际 {doc.get('path')}），请重新检查"
        )


def validate_crop_bounds(width: int, height: int, x: int, y: int, w: int, h: int) -> dict[str, int]:
    if min(x, y) < 0 or min(w, h) <= 0 or x + w > width or y + h > height:
        raise CreativeBridgeError("裁剪区域超出当前图片边界")
    return {"x": int(x), "y": int(y), "width": int(w), "height": int(h)}


def _validate_image_file(path: Path) -> tuple[int, int]:
    if not path.is_file():
        raise CreativeBridgeError("源文件不存在或不是常规文件")
    if path.suffix.lower() not in ALLOWED_IMAGE_SUFFIXES:
        raise CreativeBridgeError(f"不支持的图片格式: {path.suffix}")
    size = path.stat().st_size
    if size <= 0 or size > MAX_IMAGE_BYTES:
        raise CreativeBridgeError(f"图片体积超限（上限 {MAX_IMAGE_BYTES // (1024 * 1024)} MiB）")
    with Image.open(path) as img:
        w, h = img.size
    if w <= 0 or h <= 0 or max(w, h) > MAX_IMAGE_DIMENSION:
        raise CreativeBridgeError(f"图片分辨率超限（单边上限 {MAX_IMAGE_DIMENSION}px）")
    return w, h


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class _PhotoCraftLoopbackClient:
    """Minimal authenticated JSON-lines client compatible with `photocraft-agent-tools`."""

    def __init__(self, *, host: str, port: int, token_path: Path, timeout_s: float = 3.0) -> None:
        assert_loopback(host)
        self.sock = socket.create_connection((host, int(port)), timeout=timeout_s)
        self.sock.settimeout(timeout_s)
        self.stream = self.sock.makefile("rwb")
        self.counter = 0
        token = token_path.read_text(encoding="utf-8").strip()
        if not token:
            self.close()
            raise CreativeBridgeError("PhotoCraft 令牌为空")
        self.call("auth", {"token": token})

    def close(self) -> None:
        try:
            self.stream.close()
        finally:
            self.sock.close()

    def call(self, method: str, params: dict[str, Any]) -> Any:
        self.counter += 1
        req = {"id": self.counter, "method": method, "params": params}
        self.stream.write((json.dumps(req) + "\n").encode("utf-8"))
        self.stream.flush()
        line = self.stream.readline(MAX_REPLY_BYTES + 1)
        if not line or len(line) > MAX_REPLY_BYTES:
            raise RuntimeError("PhotoCraft 响应为空或超过大小限制")
        reply = json.loads(line.decode("utf-8"))
        if reply.get("id") != self.counter:
            raise RuntimeError("PhotoCraft 响应 ID 不匹配")
        if not reply.get("ok"):
            raise RuntimeError(str(reply.get("error") or "PhotoCraft 请求失败"))
        return reply.get("result")

    def engine(self, command: str, params: dict[str, Any] | None = None) -> Any:
        return self.call("engine.execute", {"command": command, "params": params or {}})


class CreativeStudioBridge:
    """Child-safe offline creative studio bridging PhotoCraft collaboration mode & Pillow fallback."""

    def __init__(
        self,
        workspace: Path | str,
        *,
        host: str = "127.0.0.1",
        timeout_s: float = 2.5,
    ) -> None:
        self.workspace = Path(workspace).expanduser().resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.host = assert_loopback(host)
        self.timeout_s = float(timeout_s)

    def _try_connect_photocraft(self) -> _PhotoCraftLoopbackClient | None:
        session_file = self.workspace / ".agent" / "session.json"
        if not session_file.is_file():
            return None
        try:
            state = json.loads(session_file.read_text(encoding="utf-8"))
            port = int(state["port"])
            token_path = Path(str(state["token"]))
            if not token_path.is_file():
                return None
            return _PhotoCraftLoopbackClient(
                host=self.host,
                port=port,
                token_path=token_path,
                timeout_s=self.timeout_s,
            )
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            logger.debug("PhotoCraft collaboration session unavailable: %s", exc)
            return None

    def execute(self, action: str, **kwargs: Any) -> CreativeActionResult:
        """Dispatch ONLY whitelisted creative actions."""
        if action not in ALLOWED_ACTIONS:
            raise CreativeBridgeError(f"拒绝未授权的创意工坊动作: {action}")
        if action == "import_copy":
            return self.import_copy(Path(kwargs["source"]))
        if action == "crop":
            return self.crop(
                rel_path=str(kwargs["rel_path"]),
                output_rel=str(kwargs["output_rel"]),
                x=int(kwargs["x"]),
                y=int(kwargs["y"]),
                width=int(kwargs["width"]),
                height=int(kwargs["height"]),
                expected_revision=kwargs.get("expected_revision"),
            )
        if action == "deshadow_brighten":
            return self.deshadow_brighten(
                rel_path=str(kwargs["rel_path"]),
                output_rel=str(kwargs["output_rel"]),
                brightness=float(kwargs.get("brightness", 1.12)),
                contrast=float(kwargs.get("contrast", 1.08)),
            )
        if action == "export_growth_card":
            return self.export_growth_card(
                rel_path=str(kwargs["rel_path"]),
                output_rel=str(kwargs["output_rel"]),
                title=str(kwargs.get("title", "我的成长记录卡")),
                subtitle=str(kwargs.get("subtitle", "")),
            )
        raise CreativeBridgeError(f"未知动作: {action}")

    def import_copy(self, source: Path | str) -> CreativeActionResult:
        """Copy an external image safely into the confined workspace (never mutates source)."""
        src = Path(source).expanduser().resolve(strict=True)
        w, h = _validate_image_file(src)
        dest_name = f"import-{uuid.uuid4().hex[:12]}{src.suffix.lower()}"
        dest = confined_path(self.workspace, dest_name)
        require_new(dest)
        with src.open("rb") as rf, dest.open("xb") as wf:
            shutil.copyfileobj(rf, wf)
        return CreativeActionResult(
            ok=True,
            action="import_copy",
            backend="local_pillow_fallback",
            output_path=dest.name,
            sha256=_sha256_file(dest),
            width=w,
            height=h,
            degraded=False,
            detail="已将作品副本导入离线创意工作区",
        )

    def crop(
        self,
        *,
        rel_path: str,
        output_rel: str,
        x: int,
        y: int,
        width: int,
        height: int,
        expected_revision: int | None = None,
    ) -> CreativeActionResult:
        """Crop a workspace image via PhotoCraft collaboration mode (with revision guard) or Pillow."""
        src = confined_path(self.workspace, rel_path)
        dest = confined_path(self.workspace, output_rel)
        if dest.suffix.lower() != ".png":
            raise CreativeBridgeError("输出文件必须为 .png 格式")
        require_new(dest)
        img_w, img_h = _validate_image_file(src)
        bounds = validate_crop_bounds(img_w, img_h, x, y, width, height)

        client = self._try_connect_photocraft()
        if client is not None:
            try:
                if expected_revision is None:
                    raise RevisionConflictError("PhotoCraft 协作编辑需要提供 expected_revision")
                doc = client.engine("document.inspect")
                assert_document(doc, expected_revision, rel_path)
                client.engine("image.crop", bounds)
                dest.parent.mkdir(parents=True, exist_ok=True)
                client.call("app.save", {"path": output_rel})
                if dest.is_file():
                    out_w, out_h = _validate_image_file(dest)
                    digest = _sha256_file(dest)
                else:
                    out_w, out_h, digest = bounds["width"], bounds["height"], ""
                return CreativeActionResult(
                    ok=True,
                    action="crop",
                    backend="photocraft_agent",
                    output_path=output_rel,
                    sha256=digest,
                    width=out_w,
                    height=out_h,
                    degraded=False,
                    detail="已通过 PhotoCraft 协作版完成裁剪并保存",
                )
            finally:
                client.close()

        # Graceful local Pillow fallback when PhotoCraft collaboration window is offline
        dest.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(src) as img:
            cropped = img.crop((bounds["x"], bounds["y"], bounds["x"] + bounds["width"], bounds["y"] + bounds["height"]))
            cropped.save(dest, format="PNG")
            out_w, out_h = cropped.size
        return CreativeActionResult(
            ok=True,
            action="crop",
            backend="local_pillow_fallback",
            output_path=output_rel,
            sha256=_sha256_file(dest),
            width=out_w,
            height=out_h,
            degraded=True,
            detail="PhotoCraft 协作版未运行，已使用本机 Pillow 安全完成裁剪",
        )

    def deshadow_brighten(
        self,
        *,
        rel_path: str,
        output_rel: str,
        brightness: float = 1.12,
        contrast: float = 1.08,
    ) -> CreativeActionResult:
        """Gentle shadow lift and brightness polish for child artwork / nature photos."""
        src = confined_path(self.workspace, rel_path)
        dest = confined_path(self.workspace, output_rel)
        if dest.suffix.lower() != ".png":
            raise CreativeBridgeError("输出文件必须为 .png 格式")
        require_new(dest)
        _validate_image_file(src)

        b_factor = max(0.8, min(1.5, float(brightness)))
        c_factor = max(0.8, min(1.5, float(contrast)))
        dest.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(src) as img:
            rgb = ImageOps.autocontrast(img.convert("RGB"), cutoff=1)
            rgb = ImageEnhance.Brightness(rgb).enhance(b_factor)
            rgb = ImageEnhance.Contrast(rgb).enhance(c_factor)
            rgb.save(dest, format="PNG")
            out_w, out_h = rgb.size
        return CreativeActionResult(
            ok=True,
            action="deshadow_brighten",
            backend="local_pillow_fallback",
            output_path=output_rel,
            sha256=_sha256_file(dest),
            width=out_w,
            height=out_h,
            degraded=False,
            detail="已完成离线去阴影与提亮处理",
        )

    def export_growth_card(
        self,
        *,
        rel_path: str,
        output_rel: str,
        title: str = "我的成长记录卡",
        subtitle: str = "",
    ) -> CreativeActionResult:
        """Frame a child's artwork/photo into a clean offline family growth card PNG."""
        src = confined_path(self.workspace, rel_path)
        dest = confined_path(self.workspace, output_rel)
        if dest.suffix.lower() != ".png":
            raise CreativeBridgeError("输出文件必须为 .png 格式")
        require_new(dest)
        _validate_image_file(src)

        clean_title = (title or "我的成长记录卡").strip()[:40]
        clean_sub = (subtitle or "").strip()[:60]
        dest.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(src) as img:
            rgb = img.convert("RGB")
            rgb.thumbnail((1024, 1024))
            pad = 36
            footer_h = 84
            card_w = rgb.width + pad * 2
            card_h = rgb.height + pad * 2 + footer_h
            card = Image.new("RGB", (card_w, card_h), color=(250, 248, 242))
            card.paste(rgb, (pad, pad))
            draw = ImageDraw.Draw(card)
            draw.rectangle(
                [(pad - 2, pad - 2), (pad + rgb.width + 1, pad + rgb.height + 1)],
                outline=(210, 204, 190),
                width=2,
            )
            # ASCII-safe fallback text rendering (default bitmap font never crashes on headless Linux)
            footer_text = f"{clean_title} | {clean_sub}" if clean_sub else clean_title
            draw.text((pad, pad + rgb.height + 24), footer_text, fill=(60, 56, 48))
            card.save(dest, format="PNG")
            out_w, out_h = card.size

        return CreativeActionResult(
            ok=True,
            action="export_growth_card",
            backend="local_pillow_fallback",
            output_path=output_rel,
            sha256=_sha256_file(dest),
            width=out_w,
            height=out_h,
            degraded=False,
            detail="已离线生成家庭成长卡片",
        )
