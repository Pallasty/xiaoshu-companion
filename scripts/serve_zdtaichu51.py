#!/usr/bin/env python3
"""Minimal OpenAI-compatible HTTP server for TaichuAI/ZDTaichu5.1-4B vision A/B evaluation.

Accepts `/v1/chat/completions` with OpenAI `image_url` (data:image/...;base64,...) parts
and runs `AutoModelForCausalLM` + `AutoProcessor` (`trust_remote_code=True`) on ROCm GPU
(MI50) or multi-core CPU, so `scripts/eval_vision_ab.py` can benchmark it identically to
`llama-server` (`qwen4`).
"""

from __future__ import annotations

import argparse
import base64
import io
import time
import uuid
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor


def _decode_data_url(url: str) -> Image.Image:
    if "," in url and url.startswith("data:"):
        _, b64 = url.split(",", 1)
    else:
        b64 = url
    raw = base64.b64decode(b64)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def _convert_openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for msg in messages:
        role = str(msg.get("role") or "user")
        content = msg.get("content")
        if isinstance(content, str):
            converted.append({"role": role, "content": [{"type": "text", "text": content}]})
            continue
        parts: list[dict[str, Any]] = []
        if isinstance(content, list):
            for item in content:
                if not isinstance(item, dict):
                    continue
                itype = item.get("type")
                if itype == "text":
                    parts.append({"type": "text", "text": str(item.get("text") or "")})
                elif itype == "image_url":
                    img_obj = item.get("image_url") or {}
                    url = img_obj.get("url") if isinstance(img_obj, dict) else str(img_obj)
                    if url:
                        parts.append({"type": "image", "image": _decode_data_url(url)})
        converted.append({"role": role, "content": parts})
    return converted


def build_app(model_dir: str, device_arg: str, dtype_arg: str) -> FastAPI:
    t0 = time.perf_counter()
    if device_arg == "auto":
        use_cuda = torch.cuda.is_available()
        device = "cuda:0" if use_cuda else "cpu"
    else:
        device = device_arg

    dtype_map = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    torch_dtype = dtype_map.get(dtype_arg, torch.bfloat16)
    print(f"[zdtaichu51] Loading {model_dir} on device={device} dtype={torch_dtype}...", flush=True)

    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        trust_remote_code=True,
        dtype=torch_dtype,
        attn_implementation="sdpa",
    )
    model = model.to(device).eval()
    print(f"[zdtaichu51] Ready in {time.perf_counter() - t0:.1f}s on {device}", flush=True)

    app = FastAPI(title="ZDTaichu5.1-4B OpenAI-Compatible Eval Server")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "model": "zdtaichu5.1-4b", "device": device, "dtype": str(torch_dtype)}

    @app.post("/v1/chat/completions")
    def chat_completions(body: dict[str, Any]) -> dict[str, Any]:
        messages = _convert_openai_messages(list(body.get("messages") or []))
        max_tokens = int(body.get("max_tokens") or 256)
        temperature = float(body.get("temperature") or 0.0)
        chat_kwargs = body.get("chat_template_kwargs") or {}
        enable_thinking = chat_kwargs.get("enable_thinking")

        tpl_kwargs: dict[str, Any] = {
            "tokenize": True,
            "add_generation_prompt": True,
            "return_dict": True,
            "return_tensors": "pt",
        }
        if enable_thinking is not None:
            tpl_kwargs["enable_thinking"] = bool(enable_thinking)

        try:
            inputs = processor.apply_chat_template(messages, **tpl_kwargs)
        except TypeError:
            tpl_kwargs.pop("enable_thinking", None)
            inputs = processor.apply_chat_template(messages, **tpl_kwargs)

        inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        prompt_len = int(inputs["input_ids"].shape[1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "do_sample": temperature > 0.15,
        }
        if gen_kwargs["do_sample"]:
            gen_kwargs["temperature"] = temperature

        t_gen = time.perf_counter()
        with torch.inference_mode():
            out_ids = model.generate(**inputs, **gen_kwargs)
        gen_s = time.perf_counter() - t_gen

        new_ids = out_ids[:, prompt_len:]
        completion_tokens = int(new_ids.shape[1])
        text = processor.batch_decode(new_ids, skip_special_tokens=True)[0].strip()
        print(
            f"[zdtaichu51] prompt_tok={prompt_len} gen_tok={completion_tokens} "
            f"elapsed={gen_s:.2f}s ({completion_tokens/max(gen_s,1e-3):.1f} tok/s)",
            flush=True,
        )
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": str(body.get("model") or "zdtaichu5.1-4b"),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_len,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_len + completion_tokens,
            },
        }

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="/4TNVMe3/xiaoshu-companion-runtime/models/ZDTaichu5.1-4B")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18093)
    parser.add_argument("--device", default="auto", choices=("auto", "cuda:0", "cpu"))
    parser.add_argument("--dtype", default="bf16", choices=("bf16", "fp16", "fp32"))
    args = parser.parse_args()

    app = build_app(args.model_dir, args.device, args.dtype)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
