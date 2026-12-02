# Ternary Bonsai + TurboQuant

Hugging Face inference runtime that compresses the **KV cache** with TurboQuant
(rotation + β-codebook packing) while loading causal LMs through Transformers.
Optional adapters tag BitNet / ternary Bonsai model types; **weight-side
1.58-bit quantization is not implemented in this package**. Weights are loaded by
Transformers at full precision (fp16 / bf16 / fp32) or, on CUDA, optionally in
4-bit NF4 through bitsandbytes.

The project integrates TurboQuant into Transformers cache semantics. It does not
invent Bonsai, TurboQuant, or FlashAttention.

## What works today

- `TurboQuantCache` — Transformers `Cache` subclass with per-layer packing, a
  residual (uncompressed) window, attention sinks, and optional offload
- Codec — reversible rotation (`identity` / `random_orthogonal` / `hadamard`),
  β-codebook, MSE and product modes, bit packing
- Asymmetric K/V codecs — independent key/value bit widths, e.g. `K=4b / V=3b`
  or `K=4b / V=2b`; `prod` mode applies the product codec to keys while values
  stay MSE
- Runtime — load `AutoModelForCausalLM`, generate, stream, `torch.compile`,
  FlashAttention-2, optional NF4 weight load via bitsandbytes
- Root interactive CLI (`python cli.py`) with persistent multi-turn KV caching,
  `--compressed-attention`, and `/reset`
- Packaged CLI `tbq` — `generate`, `benchmark`, and `sweep`
- Interactive chat via `run.py`, including persistent multi-turn KV caching
- Web UI (`app/`) — React frontend + FastAPI backend serving `TurboQuantRuntime`
  over SSE (with optional `TBQ_COMPRESSED_ATTENTION`)
- CPU Fast Walsh–Hadamard / compressed attention and direct bit-packed GQA
  `@triton.jit` kernels (`kernels/triton.py`) used by `compression/attention.py`;
  `kernels/cuda.py` provides PyTorch fallback dispatch hooks
- pytest coverage for cache, codec, runtime, CLI, backend, and algorithm smoke
  tests

Python **≥ 3.12**. Core deps: `torch>=2.6`, `transformers>=5.0`, `accelerate>=1.0`.

## Install

From the repo root:

```bash
python -m pip install -e ".[dev]"
```

Optional FlashAttention-2 extra (non-Windows):

```bash
python -m pip install -e ".[dev,flash]"
```

### Portable setup script

`./setup.sh` bootstraps a local virtualenv with `uv` (no sudo, no system Python
changes). It auto-detects an NVIDIA GPU and picks a matching PyTorch CUDA wheel,
falling back to CPU when no GPU is present.

```bash
./setup.sh                      # auto-detect GPU/CUDA, else CPU
./setup.sh --cpu                # force CPU-only PyTorch, skip bitsandbytes
./setup.sh --cuda cu128         # override the PyTorch wheel index tag
./setup.sh --python 3.13        # choose the virtualenv Python version
./setup.sh --venv .venv-313     # choose the virtualenv directory
./setup.sh --skip-tests         # install/verify without running pytest
```

Other available flags: `-h` / `--help`. The script installs torch from the chosen
PyTorch index first, pins it in `$VENV_DIR/torch_constraints.txt`, installs
bitsandbytes only on CUDA systems, installs the project editable plus pytest,
verifies imports, then runs `pytest` unless `--skip-tests` is passed.

After setup:

```bash
source .venv/bin/activate
python cli.py
```

## Root interactive CLI (`cli.py`)

The root CLI is the quickest chat entrypoint. It applies low-delta Bonsai
defaults and keeps one TurboQuant cache across turns, prefilling only the new
token delta. `/reset` clears both the conversation and the cache.

```bash
python cli.py
python cli.py --preset qwen
python cli.py --preset bonsai --bits 4 --residual-length 16 --sink-tokens 4
```

| Flag | Meaning |
|------|---------|
| `--preset {bonsai,qwen}` | Model + cache preset (`bonsai` default) |
| `--model` | Override the preset's Hugging Face model ID or local path |
| `--device`, `--dtype` | Device and compute dtype (`float16` / `bfloat16` / `float32`) |
| `--load-in-4bit` / `--no-load-in-4bit` | Optional NF4 weight load (CUDA + bitsandbytes) |
| `--bits` | Base TurboQuant KV bit width |
| `--key-bits`, `--value-bits` | Asymmetric key/value codec widths |
| `--mode {mse,prod}` | Codec mode; `prod` is **key-only** (values use MSE) |
| `--residual-length` | Recent tokens kept in fp16 |
| `--sink-tokens` | Leading attention-sink tokens kept in fp16 |
| `--rotation-backend`, `--rotation-shift` | Rotation transform and seed |
| `--max-new-tokens`, `--temperature`, `--top-p` | Sampling controls |
| `--system-prompt` | System message prepended to the conversation |
| `--compressed-attention` | Enable zero-materialization compressed-attention backend (packed GQA Triton kernels on CUDA) |
| `--no-turboquant-cache` | Use the standard Transformers fp16 KV cache |
| `--verbose` / `--no-verbose` | Print timing and KV-cache stats (default on) |

Asymmetric examples:

```bash
# Key-only PROD with 4-bit keys; values stay MSE at 3 bits
python cli.py --mode prod --key-bits 4 --value-bits 3

# MSE with 4-bit keys and 2-bit values
python cli.py --bits 4 --key-bits 4 --value-bits 2

# Baseline: no TurboQuant cache
python cli.py --no-turboquant-cache
```

## `tbq` CLI

```bash
tbq --help
# or
python -m ternary_bonsai_turboquant --help
```

Generate:

```bash
tbq generate \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --prompt "Explain KV cache compression in one paragraph." \
  --max-new-tokens 128 \
  --bits 4 \
  --residual-length 128
```

Stream tokens:

```bash
tbq generate --model Qwen/Qwen2.5-0.5B-Instruct --prompt "Hello" --stream
```

Asymmetric K/V and key-only PROD:

```bash
tbq generate --model /path/to/model --prompt "Hello" --mode prod --key-bits 4 --value-bits 3
tbq generate --model /path/to/model --prompt "Hello" --bits 4 --key-bits 4 --value-bits 2
```

Prompt from a file (UTF-8; one trailing newline is stripped):

```bash
tbq generate --model /path/to/model --prompt-file long_prompt.txt
```

Disable TurboQuant and use the default Transformers cache:

```bash
tbq generate --model Qwen/Qwen2.5-0.5B-Instruct --prompt "Hello" --no-turboquant-cache
```

Benchmark (JSON to stdout; optional CSV):

```bash
tbq benchmark --model Qwen/Qwen2.5-0.5B-Instruct --prompt "Hello" --csv results.csv
```

Long-context VRAM / TTFT / throughput sweep (Markdown, CSV, and JSON outputs):

```bash
tbq sweep \
  --model prism-ml/Ternary-Bonsai-1.7B-unpacked \
  --dtype bfloat16 \
  --load-in-4bit \
  --rotation-backend hadamard \
  --residual-length 16 \
  --sink-tokens 4 \
  --lengths 512 1024 2048 4096 8192 16384 \
  --compressed-attention \
  --output-dir sweep_results
```

Sweep flags include `--lengths` (default `512 1024 2048 4096`), `--output-dir`,
`--configs` (`all`, or comma-separated subset of `fp16,mse4,k4v3,k4v2,prod4`),
and `--json`.

Shared flags include `--device`, `--dtype`, `--device-map`, `--bits`,
`--key-bits`, `--value-bits`, `--mode`, `--residual-length`, `--sink-tokens`,
`--rotation-backend`, `--rotation-shift`, `--flash-attention-2`,
`--compile-model`, `--load-in-4bit` (CUDA + bitsandbytes NF4),
`--compressed-attention`, `--trust-remote-code`, and `--local-files-only`.

## `run.py` runtime chat

`run.py` drives `TurboQuantRuntime` directly and keeps a persistent cache across
interactive turns. Install the package first (or set `PYTHONPATH=src`).

```bash
python run.py --model Qwen/Qwen2.5-0.5B-Instruct
python run.py --model Qwen/Qwen2.5-0.5B-Instruct --bits 4 --mode prod --key-bits 4 --value-bits 3
python run.py --model Qwen/Qwen2.5-0.5B-Instruct --prompt-file long_prompt.txt
```

`--prompt-file` runs a single non-interactive turn. `--verbose` prints timing and
memory stats after each generation. Cache-related flags mirror `tbq`
(`--bits`, `--key-bits`, `--value-bits`, `--mode`, `--residual-length`,
`--sink-tokens`, `--no-turboquant-cache`).

## Web UI (`app/`)

A React chat UI backed by FastAPI and `TurboQuantRuntime` (no Ollama proxy).

```bash
# Terminal 1 — backend (loads the model on first request or at startup)
cd app/backend
python main.py

# Terminal 2 — frontend
cd app/frontend
pnpm install
pnpm dev
```

Open <http://localhost:5173>. The backend defaults to
`prism-ml/Ternary-Bonsai-1.7B-unpacked` with a 4-bit KV cache and exposes
`/api/health`, `/api/models`, and `/api/chat` (SSE). See
[`app/README.md`](app/README.md) for env vars, presets, and the API schema.

## Python API

```python
from ternary_bonsai_turboquant import TurboQuantRuntime, TurboQuantRuntimeConfig

runtime = TurboQuantRuntime(
    TurboQuantRuntimeConfig(model_name_or_path="Qwen/Qwen2.5-0.5B-Instruct")
)
runtime.load()
result = runtime.generate_text("Hello", max_new_tokens=64)
print(result.text)
```

Low-level codec:

```python
from ternary_bonsai_turboquant.compression import TurboQuantQuantizer

quantizer = TurboQuantQuantizer(bits=4, mode="mse")
packed = quantizer.quantize(tensor)   # PackedTensor
restored = quantizer.dequantize(packed)
```

Public exports also include `TurboQuantCache`, `TurboQuantCacheLayer`,
`PackedTensor`, and generation/memory benchmark helpers.

## Package layout

| Path | Role |
|------|------|
| `cli.py` | Root interactive chat CLI (presets, persistent KV cache) |
| `run.py` | Runtime-driven interactive chat and single-turn prompt-file mode |
| `setup.sh` | Portable `uv`-based environment bootstrap |
| `src/ternary_bonsai_turboquant/cli.py` | `tbq` entrypoint (`generate`, `benchmark`, `sweep`) |
| `runtime/` | load, generate, schedule, memory, instrumentation |
| `cache/` | HF-compatible TurboQuant cache, allocator, offload |
| `compression/` | rotation, codebook, pack/unpack, codec, compressed attention |
| `kernels/` | CPU kernels and direct bit-packed GQA Triton kernels; CUDA dispatch hooks |
| `models/` | Transformers loader; BitNet / Bonsai family tags |
| `benchmarks/` | codec, rotation, latency, memory, NIAH, evals, paper-claim checks |
| `app/backend/` | FastAPI server (`TurboQuantRuntime`, SSE chat) |
| `app/frontend/` | React + Vite chat UI |
| `tests/` | pytest |
| `paper/` | manuscript + presentation sources |

## Tests

```bash
pytest
# or, inside the setup.sh virtualenv
python -m pytest -q
```

## License

MIT (see `LICENSE`).
