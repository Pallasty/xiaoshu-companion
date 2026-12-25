"""OpenAI-compatible `/v1/models` and `/v1/chat/completions` gateway for Freehand and local agents.

Routes:
- `xiaoshu-qwen4`: direct pass-through to local Qwen4 llama-server (`SETTINGS.local_qwen4_api_url`)
- `xiaoshu-fast`: direct pass-through to local MI50 fast LLM (`SETTINGS.fast_llm_url`)
- `xiaoshu-auto`: context-aware policy router (local Qwen4 -> local fast -> non-Freehand OpenAI-compatible cloud),
  strictly forbidding `freehand_cli` to prevent Freehand -> Xiaoshu -> Freehand recursion loops.
"""

from __future__ import annotations

import hmac
import json
import logging
import os
import time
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
        "description": "Xiaoshu context-aware policy router (local_qwen4 -> fast_2b -> non-Freehand cloud overflow)",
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
_CTX_CACHE_TTL_S = 60.0
_DEFAULT_LOCAL_CTX = 8192
_OUTPUT_HEADROOM_TOKENS = 512
_ctx_cache: dict[str, tuple[float, int]] = {}


@dataclass(frozen=True)
class UpstreamTarget:
    name: str
    url: str
    model: str
    api_key: str = ""
    timeout_s: float = 120.0
    route_reason: str = "direct"
    local_ctx: int = 0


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


def _base_url_for(chat_url: str) -> str:
    return chat_url.split("/v1/", 1)[0].rstrip("/")


def _health_url_for(chat_url: str) -> str:
    return f"{_base_url_for(chat_url)}/health"


async def _is_local_healthy(chat_url: str) -> bool:
    try:
        async with httpx.AsyncClient(timeout=1.0) as client:
            resp = await client.get(_health_url_for(chat_url))
            return resp.status_code == 200
    except Exception:
        return False


async def _get_local_n_ctx(chat_url: str) -> int:
    """Fetch `n_ctx` from llama-server `/props` with a short TTL cache."""
    now = time.monotonic()
    cached = _ctx_cache.get(chat_url)
    if cached and (now - cached[0]) < _CTX_CACHE_TTL_S:
        return cached[1]
    n_ctx = _DEFAULT_LOCAL_CTX
    try:
        async with httpx.AsyncClient(timeout=1.0) as client:
            resp = await client.get(f"{_base_url_for(chat_url)}/props")
            if resp.status_code == 200:
                data = resp.json()
                val = (
                    (data.get("default_generation_settings") or {}).get("n_ctx")
                    or data.get("n_ctx")
                )
                if isinstance(val, int) and val > 0:
                    n_ctx = val
    except Exception:
        pass
    _ctx_cache[chat_url] = (now, n_ctx)
    return n_ctx


def estimate_prompt_tokens(body: dict[str, Any]) -> int:
    """Conservative token estimate covering messages and function/MCP tool schemas."""
    chars = 0
    for key in ("messages", "tools"):
        val = body.get(key)
        if val:
            try:
                chars += len(json.dumps(val, ensure_ascii=False))
            except Exception:
                chars += len(str(val))
    return max(1, int(chars / 3.5))


async def resolve_upstream(requested_model: str, *, estimated_tokens: int = 0) -> UpstreamTarget:
    """Resolve a Xiaoshu virtual model ID to a concrete OpenAI-compatible upstream target."""
    model = (requested_model or "xiaoshu-auto").strip()
    if model in FORBIDDEN_BACKENDS:
        raise HTTPException(status_code=400, detail="Recursive Freehand backend is forbidden on /v1/chat/completions.")

    if model == "xiaoshu-qwen4":
        n_ctx = await _get_local_n_ctx(SETTINGS.local_qwen4_api_url)
        return UpstreamTarget(
            name="local_qwen4",
            url=SETTINGS.local_qwen4_api_url,
            model=SETTINGS.local_qwen4_model,
            timeout_s=180.0,
            route_reason="direct",
            local_ctx=n_ctx,
        )

    if model == "xiaoshu-fast":
        n_ctx = await _get_local_n_ctx(SETTINGS.fast_llm_url)
        return UpstreamTarget(
            name="fast_2b",
            url=SETTINGS.fast_llm_url,
            model=SETTINGS.fast_llm_model,
            timeout_s=max(30.0, float(SETTINGS.fast_llm_timeout_s)),
            route_reason="direct",
            local_ctx=n_ctx,
        )

    if model == "xiaoshu-auto":
        local_qwen_ok = await _is_local_healthy(SETTINGS.local_qwen4_api_url)
        qwen_ctx = await _get_local_n_ctx(SETTINGS.local_qwen4_api_url) if local_qwen_ok else 0

        # Tier 1: Local Qwen4 when healthy and request fits within local context budget.
        if local_qwen_ok and (estimated_tokens <= max(512, qwen_ctx - _OUTPUT_HEADROOM_TOKENS)):
            return UpstreamTarget(
                name="local_qwen4",
                url=SETTINGS.local_qwen4_api_url,
                model=SETTINGS.local_qwen4_model,
                timeout_s=180.0,
                route_reason="local_fit",
                local_ctx=qwen_ctx,
            )

        # Tier 2: Local MI50 fast LLM when Qwen4 is unavailable and request fits fast window.
        if not local_qwen_ok and await _is_local_healthy(SETTINGS.fast_llm_url):
            fast_ctx = await _get_local_n_ctx(SETTINGS.fast_llm_url)
            if estimated_tokens <= max(512, fast_ctx - _OUTPUT_HEADROOM_TOKENS):
                return UpstreamTarget(
                    name="fast_2b",
                    url=SETTINGS.fast_llm_url,
                    model=SETTINGS.fast_llm_model,
                    timeout_s=max(30.0, float(SETTINGS.fast_llm_timeout_s)),
                    route_reason="local_fast_fallback",
                    local_ctx=fast_ctx,
                )

        # Tier 3: Non-Freehand OpenAI-compatible cloud standby (handles large-context / MCP overflow).
        grok_key = resolve_secret_env(SETTINGS.grok_api_key_env)
        if grok_key:
            return UpstreamTarget(
                name="grok_http",
                url=SETTINGS.grok_api_url,
                model=SETTINGS.grok_model,
                api_key=grok_key,
                timeout_s=120.0,
                route_reason="local_ctx_overflow" if local_qwen_ok else "cloud_standby",
                local_ctx=qwen_ctx,
            )

        if local_qwen_ok and estimated_tokens > max(512, qwen_ctx - _OUTPUT_HEADROOM_TOKENS):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Request (~{estimated_tokens} tokens, including tool schemas) exceeds local Qwen4 "
                    f"context window ({qwen_ctx} tokens) and no cloud overflow key ({SETTINGS.grok_api_key_env}) "
                    "is configured. Reduce attached MCP tool schemas or use a large-context provider (e.g. grok-build)."
                ),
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


def _response_headers(target: UpstreamTarget) -> dict[str, str]:
    out = {
        "X-Xiaoshu-Routed-Target": target.name,
        "X-Xiaoshu-Route-Reason": target.route_reason,
    }
    if target.local_ctx > 0:
        out["X-Xiaoshu-Local-Ctx"] = str(target.local_ctx)
    return out


@router.get("/v1/models")
async def list_openai_models(request: Request) -> JSONResponse:
    _authorize_request(request)
    return JSONResponse({"object": "list", "data": list(EXPOSED_MODELS)})


@router.post("/v1/chat/completions")
async def chat_completions(request: Request):
    _authorize_request(request)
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
    estimated_tokens = estimate_prompt_tokens(body)
    target = await resolve_upstream(requested_model, estimated_tokens=estimated_tokens)
    payload = _build_upstream_payload(body, target)
    headers = _build_upstream_headers(target)
    headers["X-Xiaoshu-Call-Depth"] = str(depth + 1)
    is_stream = bool(body.get("stream", False))
    resp_headers = _response_headers(target)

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
                headers=resp_headers,
            )
        if isinstance(data, dict) and resp.status_code == 200:
            data.setdefault("model", requested_model)
        return JSONResponse(data, status_code=resp.status_code, headers=resp_headers)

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
        headers={"Cache-Control": "no-cache", **resp_headers},
    )
