"""One-shot, local-only portrait check. Never an authentication factor."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import re
from dataclasses import dataclass, field
from functools import lru_cache
from threading import Lock

import cv2
import httpx
import numpy as np
from PIL import Image

from .config import SETTINGS
from .liveness import check_frame_liveness
from .vision import VisionFrame

_LOCK = Lock()
MODELS = {
    "face_detection_yunet_2023mar.onnx": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    "face_recognition_sface_2021dec.onnx": "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
}


@lru_cache(maxsize=1)
def engines() -> tuple[cv2.FaceDetectorYN, cv2.FaceRecognizerSF]:
    paths = []
    for name, digest in MODELS.items():
        path = SETTINGS.runtime_dir / "models" / "portrait-v1" / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("model mismatch")
        paths.append(str(path))
    return (cv2.FaceDetectorYN.create(paths[0], "", (320, 320), .85),
            cv2.FaceRecognizerSF.create(paths[1], ""))


def _features(frame: VisionFrame, limit: int) -> tuple[list[np.ndarray], np.ndarray] | None:
    """Limit pixel count before decoding and strip all metadata before local inference."""
    raw = base64.b64decode(frame.b64, validate=True)
    with Image.open(io.BytesIO(raw), formats=("JPEG",)) as photo:
        if max(photo.size) > 1024 or min(photo.size) < 112:
            return None
        image = cv2.cvtColor(np.asarray(photo.convert("RGB")), cv2.COLOR_RGB2BGR)
    with _LOCK:
        detector, engine = engines()
        detector.setInputSize((image.shape[1], image.shape[0]))
        _, faces = detector.detect(image)
        if faces is None or not 1 <= len(faces) <= limit:
            return None
        boxes = [face[:4] for face in faces]
        live = check_frame_liveness(image, boxes)
        if not live.passed:
            return None
        vectors = []
        for face in faces:
            if min(face[2:4]) < 80:
                return None
            feature = engine.feature(engine.alignCrop(image, face)).flatten()
            norm = np.linalg.norm(feature)
            if not np.isfinite(norm) or norm <= 0:
                return None
            vectors.append(feature / norm)
    return vectors, image


def extract_vectors(frame: VisionFrame) -> list[np.ndarray]:
    """Dedicated recognition lane. No re-encoding, description or remote inference."""
    result = _features(frame, 6)
    return result[0] if result else []


def extract(frame: VisionFrame) -> tuple[np.ndarray, str] | None:
    result = _features(frame, 1)
    if not result:
        return None
    vectors, image = result
    ok, encoded = cv2.imencode(".jpg", image)
    return (vectors[0], base64.b64encode(encoded).decode("ascii")) if ok else None


async def describe(jpeg: str) -> str:
    url = SETTINGS.local_qwen4_api_url
    if url != "http://127.0.0.1:18082/v1/chat/completions":
        return ""
    prompt = ("只观察可见嘴部动作和上衣颜色，不推断身份、情绪或其他属性。按顺序只输出两位数字。"
              "第一位 0看不清 1嘴角上扬 2张口 3闭口。第二位 0看不清 1白 2黑 3红 4蓝 5绿 6黄 7灰 8粉 9多色。")
    content = [{"type": "text", "text": prompt},
               {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + jpeg}}]
    try:
        async with asyncio.timeout(18), httpx.AsyncClient(trust_env=False, timeout=18) as client:
            res = await client.post(url, json=dict(
                model=SETTINGS.local_qwen4_model, temperature=0, max_tokens=8,
                grammar="root ::= [0-3] [0-9]", chat_template_kwargs={"enable_thinking": False},
                messages=[{"role": "user", "content": content}]))
            res.raise_for_status()
            out = res.json()["choices"][0]["message"]["content"].strip().removeprefix("<think></think>").strip()
            if re.fullmatch("[0-3][0-9]", out):
                mouth = ("嘴部看不清", "嘴角上扬", "张口", "闭口")[int(out[0])]
                shirt = ("上衣看不清" if out[1] == "0" else "上衣偏" + "白黑红蓝绿黄灰粉多"[int(out[1])-1] + "色")
                return f"画面可能是{mouth}，{shirt}。"
    except (httpx.HTTPError, TimeoutError, KeyError, IndexError, ValueError, TypeError, AttributeError):
        pass
    return ""


@dataclass
class Portrait:
    vector: np.ndarray | None = field(default=None, repr=False)
    timer: asyncio.TimerHandle | None = field(default=None, repr=False)

    def clear(self) -> None:
        if self.timer:
            self.timer.cancel()
            self.timer = None
        if self.vector is not None:
            self.vector.fill(0)
            self.vector = None

    async def check(self, frame: VisionFrame, enroll: bool, remaining: float) -> str:
        try:
            pair = await asyncio.to_thread(extract, frame)
        except (ValueError, OSError, cv2.error, Image.DecompressionBombError):
            return "本机无法处理这张照片。"
        if not pair:
            return "请让一人正对镜头，靠近一点再试。"
        vector, jpeg = pair
        if enroll:
            self.clear()
            self.vector = vector
            self.timer = asyncio.get_running_loop().call_later(min(900, remaining), self.clear)
            return "已临时登记当前成员，仅本次连接有效，最长十五分钟。"
        detail = await describe(jpeg)
        if self.vector is None:
            identity = "尚未临时登记。"
        else:
            identity = "与当前成员相似。" if float(vector @ self.vector) >= .55 else "无法确认是当前成员。"
        return identity + (detail or "暂时看不清表情和上衣。")
