"""OpenAI-compatible `/v1/models` and `/v1/chat/completions` gateway for Freehand and local agents.

Routes:
- `xiaoshu-qwen4`: direct pass-through to local Qwen4 llama-server (`SETTINGS.local_qwen4_api_url`)
- `xiaoshu-fast`: direct pass-through to local MI50 fast LLM (`SETTINGS.fast_llm_url`)
- `xiaoshu-auto`: policy-routed selection (local Qwen4 -> local fast -> non-Freehand OpenAI-compatible cloud),
  strictly forbidding `freehand_cli` to prevent Freehand -> Xiaoshu -> Freehand recursion loops.
"""

from __future__ import annotations

import hmac
import json
import logging
import os
from dataclasses import dataclass
from typing import Any, AsyncIterator

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .cloud_agent import resolve_secret_env
from .config import SETTINGS

logger = logging.getLogger("xiaoshu.openai_compat")

router = APIRouter(tags=["openai-compat"])

# Hard anti-loop guard: these backends must NEVER be selected by the OpenAI-compat gateway.
FORBIDDEN_BACKENDS = frozenset({"freehand_cli", "freehand"})

EXPOSED_MODELS: tuple[dict[str, Any], ...] = (
    {
        "id": "xiaoshu-auto",
        "object": "model",
        "owned_by": "xiaoshu",
        "description": "Xiaoshu policy router (local_qwen4 -> fast_2b -> non-Freehand cloud fallback)",
    },
    {
        "id": "xiaoshu-qwen4",
        "object": "model",
        "owned_by": "xiaoshu",
        "description": "Local Qwen4-35B-A3B on MI50 (llama-server loopback)",
    },
    {
        "id": "xiaoshu-fast",
        "object": "model",
        "owned_by": "xiaoshu",
        "description": "Local MI50 fast LLM (llama-server loopback)",
    },
)

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "testclient"})


@dataclass(frozen=True)
class UpstreamTarget:
    name: str
    url: str
    model: str
    api_key: str = ""
    timeout_s: float = 120.0


def _authorize_request(request: Request) -> None:
    """Allow loopback by default; require Bearer token when XIAOSHU_OPENAI_API_KEY is set or non-loopback."""
    configured_key = (
        os.environ.get("XIAOSHU_OPENAI_API_KEY", "").strip()
        or resolve_secret_env("XIAOSHU_OPENAI_API_KEY")
    )
    client_host = request.client.host if request.client else ""
    is_loopback = client_host in _LOOPBACK_HOSTS

    if not configured_key:
        if not is_loopback:
            raise HTTPException(
                status_code=403,
                detail="Xiaoshu OpenAI API is restricted to loopback unless XIAOSHU_OPENAI_API_KEY is configured.",
            )
        return

    auth_header = request.headers.get("Authorization", "")
    token = auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else ""
    if not token or not hmac.compare_digest(token, configured_key):
        raise HTTPException(status_code=401, detail="Invalid or missing Bearer token for Xiaoshu OpenAI API.")


def _health_url_for(chat_url: str) -> str:
    base = chat_url.split("/v1/", 1)[0].rstrip("/")
    return f"{base}/health"


async def _is_local_healthy(chat_url: str) -> bool:
    try:
        async with httpx.AsyncClient(timeout=1.0) as client:
            resp = await client.get(_health_url_for(chat_url))
            return resp.status_code == 200
    except Exception:
        return False


async def resolve_upstream(requested_model: str) -> UpstreamTarget:
    """Resolve a Xiaoshu virtual model ID to a concrete OpenAI-compatible upstream target."""
    model = (requested_model or "xiaoshu-auto").strip()
    if model in FORBIDDEN_BACKENDS:
        raise HTTPException(status_code=400, detail="Recursive Freehand backend is forbidden on /v1/chat/completions.")

    if model == "xiaoshu-qwen4":
        return UpstreamTarget(
            name="local_qwen4",
            url=SETTINGS.local_qwen4_api_url,
            model=SETTINGS.local_qwen4_model,
            timeout_s=180.0,
        )

    if model == "xiaoshu-fast":
        return UpstreamTarget(
            name="fast_2b",
            url=SETTINGS.fast_llm_url,
            model=SETTINGS.fast_llm_model,
            timeout_s=max(30.0, float(SETTINGS.fast_llm_timeout_s)),
        )

    if model == "xiaoshu-auto":
        # Tier 1: Local Qwen4 (deep local brain, supports tool calling)
        if await _is_local_healthy(SETTINGS.local_qwen4_api_url):
            return UpstreamTarget(
                name="local_qwen4",
                url=SETTINGS.local_qwen4_api_url,
                model=SETTINGS.local_qwen4_model,
                timeout_s=180.0,
            )
        # Tier 2: Local MI50 fast LLM
        if await _is_local_healthy(SETTINGS.fast_llm_url):
            return UpstreamTarget(
                name="fast_2b",
                url=SETTINGS.fast_llm_url,
                model=SETTINGS.fast_llm_model,
                timeout_s=max(30.0, float(SETTINGS.fast_llm_timeout_s)),
            )
        # Tier 3: Non-Freehand OpenAI-compatible cloud standby (xAI Grok HTTP)
        grok_key = resolve_secret_env(SETTINGS.grok_api_key_env)
        if grok_key:
            return UpstreamTarget(
                name="grok_http",
                url=SETTINGS.grok_api_url,
                model=SETTINGS.grok_model,
                api_key=grok_key,
                timeout_s=120.0,
            )
        raise HTTPException(
            status_code=503,
            detail="No healthy Xiaoshu upstream available (checked local_qwen4, fast_2b, grok_http).",
        )

    raise HTTPException(
        status_code=400,
        detail=f"Unknown Xiaoshu model '{model}'. Choose one of: xiaoshu-auto, xiaoshu-qwen4, xiaoshu-fast.",
    )


def _build_upstream_payload(body: dict[str, Any], target: UpstreamTarget) -> dict[str, Any]:
    """Forward OpenAI Chat Completions fields (including tools/tool_calls/stream) verbatim with target model."""
    forwarded = dict(body)
    forwarded["model"] = target.model
    return forwarded


def _build_upstream_headers(target: UpstreamTarget) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if target.api_key:
        headers["Authorization"] = f"Bearer {target.api_key}"
    return headers


@router.get("/v1/models")
async def list_openai_models(request: Request) -> JSONResponse:
    _authorize_request(request)
    return JSONResponse({"object": "list", "data": list(EXPOSED_MODELS)})


@router.post("/v1/chat/completions")
async def chat_completions(request: Request):
    _authorize_request(request)
    # Anti-loop header check
    depth_raw = request.headers.get("X-Xiaoshu-Call-Depth", "0").strip()
    try:
        depth = int(depth_raw)
    except ValueError:
        depth = 0
    if depth >= 1:
        raise HTTPException(status_code=400, detail="Recursive call to Xiaoshu /v1/chat/completions rejected.")

    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Request body must be valid JSON.") from None

    if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
        raise HTTPException(status_code=400, detail="Field 'messages' (list) is required.")

    requested_model = str(body.get("model") or "xiaoshu-auto").strip()
    target = await resolve_upstream(requested_model)
    payload = _build_upstream_payload(body, target)
    headers = _build_upstream_headers(target)
    headers["X-Xiaoshu-Call-Depth"] = str(depth + 1)
    is_stream = bool(body.get("stream", False))

    if not is_stream:
        try:
            async with httpx.AsyncClient(timeout=target.timeout_s) as client:
                resp = await client.post(target.url, json=payload, headers=headers)
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Upstream {target.name} unreachable: {exc}") from None
        try:
            data = resp.json()
        except Exception:
            return JSONResponse(
                {"error": {"message": resp.text[:500], "type": "upstream_error"}},
                status_code=resp.status_code,
                headers={"X-Xiaoshu-Routed-Target": target.name},
            )
        if isinstance(data, dict) and resp.status_code == 200:
            data.setdefault("model", requested_model)
        return JSONResponse(
            data,
            status_code=resp.status_code,
            headers={"X-Xiaoshu-Routed-Target": target.name},
        )

    async def event_stream() -> AsyncIterator[bytes]:
        try:
            async with httpx.AsyncClient(timeout=target.timeout_s) as client:
                async with client.stream("POST", target.url, json=payload, headers=headers) as resp:
                    if resp.status_code != 200:
                        err_body = await resp.aread()
                        err_json = json.dumps(
                            {
                                "error": {
                                    "message": err_body.decode("utf-8", errors="replace")[:500],
                                    "type": "upstream_error",
                                    "status": resp.status_code,
                                }
                            },
                            ensure_ascii=False,
                        )
                        yield f"data: {err_json}\n\n".encode("utf-8")
                        yield b"data: [DONE]\n\n"
                        return
                    async for chunk in resp.aiter_bytes():
                        if chunk:
                            yield chunk
        except httpx.HTTPError as exc:
            err_json = json.dumps(
                {"error": {"message": f"Upstream {target.name} stream error: {exc}", "type": "upstream_error"}},
                ensure_ascii=False,
            )
            yield f"data: {err_json}\n\n".encode("utf-8")
            yield b"data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Xiaoshu-Routed-Target": target.name,
        },
    )
