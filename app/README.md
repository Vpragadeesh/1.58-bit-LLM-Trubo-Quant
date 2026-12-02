# Web UI — React + FastAPI + TurboQuantRuntime

A ChatGPT-style chat UI with a Python FastAPI backend that streams responses
from a local Hugging Face model through `TurboQuantRuntime`. The backend no
longer proxies Ollama; inference runs in-process with a TurboQuant KV cache.

## Stack

- **Frontend**: React 19 + Vite + TypeScript + TailwindCSS v4
  - ChatGPT-style dark theme, collapsible sidebar, chat history in `localStorage`
  - Streaming responses (SSE), markdown + syntax-highlighted code blocks
  - Copy / regenerate / stop-generating
- **Backend**: FastAPI + `TurboQuantRuntime` (`src/ternary_bonsai_turboquant`)
  - Loads the model in a FastAPI `lifespan`
  - Streams tokens over SSE from a worker thread
  - Serializes generation with an `asyncio.Lock` (single-GPU friendly)
- **Model**: `prism-ml/Ternary-Bonsai-1.7B-unpacked` by default, with a 4-bit
  TurboQuant KV cache

## Prerequisites

- Python 3.12+ with the repo dependencies installed (run `./setup.sh` at the
  repo root, or `python -m pip install -e ".[dev]"` while the root CLI/runtime
  dependencies are available)
- Node 20+ and pnpm
- A GPU is recommended; CPU works but is slow

The backend adds the repo's `src/` to `sys.path`, so it can import the package
from a source checkout even when it is not pip-installed, as long as `torch`,
`transformers`, `accelerate`, etc. are installed in the active environment.

## Run

1. Backend (port 8000):

   ```bash
   cd app/backend
   python -m pip install -r requirements.txt   # fastapi, uvicorn, pydantic, dotenv
   python main.py
   ```

   If you set up the repo with `setup.sh`, activate that virtualenv first
   (`source ../../.venv/bin/activate`) so torch/transformers are available.

   By default the model loads during application startup. Set
   `TBQ_LAZY_LOAD=true` to skip loading at import time (used by unit tests).

2. Frontend (port 5173, proxies `/api` → `127.0.0.1:8000`):

   ```bash
   cd app/frontend
   pnpm install
   pnpm dev
   ```

3. Open <http://localhost:5173>.

## Configuration

The backend reads environment variables (and `app/backend/.env` via
`python-dotenv`):

| Variable | Default | Description |
| --- | --- | --- |
| `TBQ_MODEL` | `prism-ml/Ternary-Bonsai-1.7B-unpacked` | Model ID or local path |
| `TBQ_DTYPE` | `bfloat16` | Compute dtype |
| `TBQ_LOAD_IN_4BIT` | `true` | NF4 weight load via bitsandbytes (CUDA) |
| `TBQ_BITS` | `4` | Base KV cache bit width |
| `TBQ_KEY_BITS` | *(empty → use base)* | Key codec width |
| `TBQ_VALUE_BITS` | *(empty → use base)* | Value codec width |
| `TBQ_MODE` | `mse` | `mse` or `prod` (PROD applies to keys; values stay MSE) |
| `TBQ_RESIDUAL_LENGTH` | `16` | Recent tokens kept in fp16 |
| `TBQ_SINK_TOKENS` | `4` | Leading attention-sink tokens kept in fp16 |
| `TBQ_ROTATION_BACKEND` | `hadamard` | `identity`, `random_orthogonal`, or `hadamard` |
| `TBQ_COMPRESSED_ATTENTION` | `false` | Enable zero-materialization TurboQuant compressed-attention backend |
| `TBQ_LAZY_LOAD` | `false` | Skip model loading at startup (tests) |
| `host` | `127.0.0.1` | Backend bind host |
| `port` | `8000` | Backend bind port |

Example asymmetric configuration:

```bash
TBQ_MODE=prod TBQ_KEY_BITS=4 TBQ_VALUE_BITS=3 python main.py
```

## API

| Method | Path | Description |
| --- | --- | --- |
| GET | `/api/health` | `{status, model, device, cache}`; `cache` reports bits/mode/residual/sink settings |
| GET | `/api/models` | Active model plus TurboQuant presets (`bonsai-4bit-mse`, `bonsai-k4-v3`, `bonsai-k4-v2`, `bonsai-prod`) |
| POST | `/api/chat` | Stream a chat completion over SSE |

`POST /api/chat` body:

```json
{
  "messages": [{"role": "user", "content": "Hello"}],
  "model": null,
  "temperature": 0.7,
  "max_new_tokens": 256,
  "bits": null,
  "key_bits": null,
  "value_bits": null,
  "mode": null,
  "use_turboquant_cache": true
}
```

Messages are formatted with the tokenizer's chat template when one exists, with
a plain `Role: content` fallback otherwise. Per-request `bits` / `key_bits` /
`value_bits` / `mode` overrides are applied under the GPU lock and restored
after the stream.

SSE frames:

```text
data: {"done": false, "token": "..."}

data: {"done": true, "eval_count": ..., "decode_tps": ..., "ttft_ms": ...,
       "kv_cache_mb": ..., "fp16_kv_mb": ..., "compression_ratio": ...}
```

## Build

```bash
cd app/frontend
pnpm build
```

The static bundle is written to `app/frontend/dist/` (git-ignored).
