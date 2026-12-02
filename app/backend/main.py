"""FastAPI backend serving Ternary Bonsai + TurboQuant chat models."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Literal

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import torch
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ternary_bonsai_turboquant.compression import RotationBackend
from ternary_bonsai_turboquant.runtime import TurboQuantRuntime, TurboQuantRuntimeConfig

load_dotenv()

HOST = os.getenv("host", "127.0.0.1")
PORT = int(os.getenv("port", "8000"))

_lazy_load = os.getenv("TBQ_LAZY_LOAD", "false").strip().lower() in {"1", "true", "yes", "on"}

runtime: TurboQuantRuntime | None = None
_gen_lock = asyncio.Lock()


def _env_bool(name: str, default: bool = False) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _env_int_or_none(name: str) -> int | None:
    val = os.getenv(name)
    if val is None or val.strip() == "":
        return None
    return int(val)


def _load_runtime() -> TurboQuantRuntime:
    global runtime
    model = os.getenv("TBQ_MODEL", "prism-ml/Ternary-Bonsai-1.7B-unpacked")
    dtype = os.getenv("TBQ_DTYPE", "bfloat16")
    load_in_4bit = _env_bool("TBQ_LOAD_IN_4BIT", True)
    bits = int(os.getenv("TBQ_BITS", "4"))
    key_bits = _env_int_or_none("TBQ_KEY_BITS")
    value_bits = _env_int_or_none("TBQ_VALUE_BITS")
    mode = os.getenv("TBQ_MODE", "mse")
    residual_length = int(os.getenv("TBQ_RESIDUAL_LENGTH", "16"))
    sink_tokens = int(os.getenv("TBQ_SINK_TOKENS", "4"))
    rotation_backend = os.getenv("TBQ_ROTATION_BACKEND", "hadamard")
    use_compressed_attention = _env_bool("TBQ_COMPRESSED_ATTENTION", False)

    config = TurboQuantRuntimeConfig(
        model_name_or_path=model,
        torch_dtype=dtype,
        load_in_4bit=load_in_4bit,
        bits=bits,
        key_bits=key_bits,
        value_bits=value_bits,
        mode=mode,
        residual_length=residual_length,
        sink_tokens=sink_tokens,
        rotation_backend=RotationBackend(rotation_backend),
        use_compressed_attention=use_compressed_attention,
        device="auto",
    )
    rt = TurboQuantRuntime(config)
    rt.load()
    runtime = rt
    return rt


@asynccontextmanager
async def lifespan(app: FastAPI):
    global runtime
    if not _lazy_load:
        _load_runtime()
    yield
    runtime = None


app = FastAPI(title="Ternary Bonsai + TurboQuant API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1)
    model: str | None = None
    temperature: float = 0.7
    max_new_tokens: int = 256
    bits: int | None = None
    key_bits: int | None = None
    value_bits: int | None = None
    mode: str | None = None
    use_turboquant_cache: bool = True


PRESETS = [
    {"id": "bonsai-4bit-mse", "label": "Bonsai 4-bit MSE", "bits": 4, "key_bits": None, "value_bits": None, "mode": "mse", "residual_length": 16, "sink_tokens": 4},
    {"id": "bonsai-k4-v3", "label": "Bonsai K4 / V3", "bits": 4, "key_bits": 4, "value_bits": 3, "mode": "mse", "residual_length": 16, "sink_tokens": 4},
    {"id": "bonsai-k4-v2", "label": "Bonsai K4 / V2", "bits": 4, "key_bits": 4, "value_bits": 2, "mode": "mse", "residual_length": 16, "sink_tokens": 4},
    {"id": "bonsai-prod", "label": "Bonsai 4-bit PROD", "bits": 4, "key_bits": None, "value_bits": None, "mode": "prod", "residual_length": 16, "sink_tokens": 4},
]


def _format_prompt(runtime: TurboQuantRuntime, messages: list[Message]) -> str:
    tokenizer = runtime.loaded_model.tokenizer
    history = [m.model_dump() for m in messages]
    if getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(history, tokenize=False, add_generation_prompt=True)
        except Exception:
            pass
    lines = [f"{m['role'].capitalize()}: {m['content']}" for m in history]
    lines.append("Assistant:")
    return "\n".join(lines)


async def _stream_chat(req: ChatRequest) -> AsyncIterator[str]:
    rt = runtime
    if rt is None or rt.loaded_model is None:
        yield f"event: error\ndata: {json.dumps({'detail': 'Model not loaded'})}\n\n"
        return

    overrides = {}
    if req.bits is not None:
        overrides["bits"] = req.bits
    if req.key_bits is not None:
        overrides["key_bits"] = req.key_bits
    if req.value_bits is not None:
        overrides["value_bits"] = req.value_bits
    if req.mode is not None:
        overrides["mode"] = req.mode

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def worker() -> None:
        try:
            t_start = time.perf_counter()
            first_token_t: float | None = None
            chunks: list[str] = []
            prompt = _format_prompt(rt, req.messages)
            for token in rt.stream_text(
                prompt,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
                top_p=1.0,
                use_turboquant_cache=req.use_turboquant_cache,
            ):
                if first_token_t is None and token:
                    first_token_t = time.perf_counter()
                loop.call_soon_threadsafe(queue.put_nowait, ("token", token))
                chunks.append(token)
            t_end = time.perf_counter()
            reply = "".join(chunks)
            tokenizer = rt.loaded_model.tokenizer
            try:
                gen_tokens = len(tokenizer.encode(reply, add_special_tokens=False))
            except Exception:
                gen_tokens = len(chunks)
            decode_s = max(t_end - (first_token_t or t_start), 1e-6)
            decode_tps = gen_tokens / decode_s
            ttft_ms = ((first_token_t - t_start) if first_token_t is not None else (t_end - t_start)) * 1000.0

            cache = rt.last_cache
            if cache is not None:
                stats = cache.memory_stats()
                kv_cache_mb = stats.total_bytes / (1024 ** 2)
                fp16_kv_mb = stats.fp16_reference_bytes / (1024 ** 2)
                compression_ratio = stats.compression_ratio
            else:
                kv_cache_mb = None
                fp16_kv_mb = None
                compression_ratio = None

            info = {
                "done": True,
                "eval_count": gen_tokens,
                "decode_tps": decode_tps,
                "ttft_ms": ttft_ms,
                "kv_cache_mb": kv_cache_mb,
                "fp16_kv_mb": fp16_kv_mb,
                "compression_ratio": compression_ratio,
            }
            loop.call_soon_threadsafe(queue.put_nowait, ("done", info))
        except Exception as exc:  # noqa: BLE001
            loop.call_soon_threadsafe(queue.put_nowait, ("error", str(exc)))
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    async with _gen_lock:
        # Apply per-request overrides while holding the GPU lock so concurrent
        # requests cannot observe a half-mutated config.
        saved = {k: getattr(rt.config, k, None) for k in overrides}
        for k, v in overrides.items():
            setattr(rt.config, k, v)

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                kind, payload = item
                if kind == "token":
                    yield f"data: {json.dumps({'done': False, 'token': payload})}\n\n"
                elif kind == "done":
                    yield f"data: {json.dumps(payload)}\n\n"
                elif kind == "error":
                    yield f"event: error\ndata: {json.dumps({'detail': payload})}\n\n"
                    return
        finally:
            thread.join()
            for k, v in saved.items():
                setattr(rt.config, k, v)


@app.get("/api/health")
async def health() -> dict[str, Any]:
    rt = runtime
    if rt is None or rt.loaded_model is None:
        return {"status": "ok", "model": None, "device": None, "cache": None}
    try:
        device = str(rt.device)
    except Exception:
        device = None
    cache_info = {
        "bits": rt.config.bits,
        "key_bits": rt.config.key_bits,
        "value_bits": rt.config.value_bits,
        "mode": rt.config.mode,
        "residual_length": rt.config.residual_length,
        "sink_tokens": rt.config.sink_tokens,
        "compressed_attention": getattr(rt.config, "use_compressed_attention", False),
    }
    return {"status": "ok", "model": rt.config.model_name_or_path, "device": device, "cache": cache_info}


@app.get("/api/models")
async def list_models() -> dict[str, Any]:
    rt = runtime
    active = rt.config.model_name_or_path if (rt is not None and rt.config is not None) else None
    return {"models": [active] if active else [], "presets": PRESETS}


@app.post("/api/chat")
async def chat(req: ChatRequest) -> StreamingResponse:
    return StreamingResponse(
        _stream_chat(req),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    uvicorn.run("main:app", host=HOST, port=PORT, reload=False)
