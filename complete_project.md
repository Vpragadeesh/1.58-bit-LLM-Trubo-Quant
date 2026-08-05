Project Path: 1.58-bit-LLM-Trubo-Quant

Source Tree:

```txt
1.58-bit-LLM-Trubo-Quant
├── LICENSE
├── README.md
├── complete_project.md
├── plan.md
├── pyproject.toml
├── src
│   └── ternary_bonsai_turboquant
│       ├── __init__.py
│       ├── __main__.py
│       ├── benchmark.py
│       ├── cache.py
│       ├── cli.py
│       ├── compression.py
│       ├── runtime.py
│       └── streaming.py
├── ternary_bonsai_turboquant
│   ├── __init__.py
│   └── __main__.py
├── tests
│   ├── conftest.py
│   ├── test_cache.py
│   ├── test_compression.py
│   └── test_runtime.py
└── todo.md

```

`LICENSE`:

```
MIT License

Copyright (c) Microsoft Corporation.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE

```
`README.md`:

```md
# Ternary Bonsai + TurboQuant

This repository now contains the first executable scaffold for the roadmap in `plan.md`.

What is in place:

- a Python package layout
- a custom `TurboQuantCache` compatible with Transformers cache semantics
- reversible rotation + 4-bit codebook packing helpers
- a small runtime wrapper for loading and generating with causal LMs
- benchmark and streaming scaffolding
- smoke tests that exercise the cache and a tiny local Llama model

Install for development:

```bash
python -m pip install -e .[dev]
```

Run the CLI:

```bash
tbq --help
```

This is the foundation for the rest of the roadmap. The later phases in `todo.md`
build on top of these interfaces.

```
`plan.md`:

```md
# Ternary Bonsai + TurboQuant
## Complete Development Roadmap

---

# Goal

Build a Hugging Face Transformers based inference engine that supports

- Native Ternary Bonsai
- TurboQuant 4-bit KV Cache
- FlashAttention2
- torch.compile
- CUDA
- Long Context
- Multi-turn Chat
- Research Benchmarks

This project DOES NOT invent

- Bonsai
- TurboQuant
- FlashAttention

This project integrates them into one optimized inference runtime.

---

# Final Architecture

User

↓

Tokenizer

↓

Transformers

↓

Ternary Bonsai

↓

FlashAttention2

↓

TurboQuant KV Cache

↓

Generate()

↓

Streaming Output

---

# Phase 0

Project Setup

Goal

Create a clean repository.

Tasks

- Python 3.12
- uv / pip
- CUDA
- PyTorch
- Transformers
- Accelerate
- FlashAttention2

Deliverable

Project builds successfully.

---

# Phase 1

Load Bonsai

Goal

Load Bonsai without modification.

Tasks

- AutoTokenizer
- AutoModelForCausalLM
- Generation

Deliverable

Model can answer questions.

NO TurboQuant.

---

# Phase 2

Understand Transformers Cache

Study

- DynamicCache
- Cache
- past_key_values

Goal

Understand how cache flows.

Deliverable

Diagram of cache lifecycle.

---

# Phase 3

TurboQuant Cache

Goal

Implement

TurboQuantCache(Cache)

Functions

update()

get_seq_length()

reorder_cache()

crop()

reset()

Deliverable

Cache object compiles.

---

# Phase 4

Hook Cache

Replace

DynamicCache

↓

TurboQuantCache

Goal

No model modifications.

Deliverable

generate() works.

---

# Phase 5

Compression

Implement

- Rotation
- Codebook
- Packing
- Unpacking

Goal

Compressed KV.

Deliverable

Identical output.

---

# Phase 6

Benchmark

Measure

- VRAM
- RAM
- Tokens/sec
- TTFT
- Compression

Save

CSV

---

# Phase 7

FlashAttention2

Enable

attn_implementation="flash_attention_2"

Benchmark again.

---

# Phase 8

torch.compile

Compile

- Attention
- Decoder

Benchmark.

---

# Phase 9

Streaming

Implement

Streamer

Console

WebSocket

REST

---

# Phase 10

Chat

Conversation

Persistent Cache

Context Reset

---

# Phase 11

Long Context

Benchmark

8K

16K

32K

64K

128K

---

# Phase 12

Memory Monitor

Display

Weights

KV Cache

Activations

Reserved

Allocated

---

# Phase 13

Profiler

Use

torch.profiler

Nsight

Memory snapshots

---

# Phase 14

Kernel Optimization

Optimize

Packing

Unpacking

Rotation

---

# Phase 15

Multi GPU

Support

Accelerate

device_map

FSDP

---

# Phase 16

Evaluation

Run

MMLU

HumanEval

LongBench

MTBench

---

# Phase 17

Packaging

CLI

Python API

REST API

---

# Phase 18

Documentation

Architecture

API

Benchmarks

Examples

---

# Phase 19

Research Paper

Title

Unified Runtime for Native Ternary Bonsai with TurboQuant KV Cache

Sections

Abstract

Introduction

Related Work

Architecture

Implementation

Experiments

Results

Future Work

---

# Repository

project/

core/

cache/

turboquant/

models/

attention/

benchmark/

examples/

tests/

docs/

paper/

---

# Coding Rules

No duplicated code.

Every module tested.

Every benchmark reproducible.

Every optimization benchmarked.

No optimization before correctness.

---

# Success Criteria

✓ Bonsai loads

✓ TurboQuant works

✓ FlashAttention works

✓ Long context works

✓ Memory reduced

✓ Quality maintained

✓ Faster than baseline

✓ Ready for publication

```
`pyproject.toml`:

```toml
[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "ternary-bonsai-turboquant"
version = "0.1.0"
description = "Hugging Face inference runtime skeleton for Native Ternary Bonsai with TurboQuant KV cache"
readme = "README.md"
requires-python = ">=3.12"
dependencies = [
  "torch>=2.6",
  "transformers>=5.0",
  "accelerate>=1.0",
]

[project.optional-dependencies]
dev = ["pytest>=8"]
flash = ["flash-attn>=2.6.0; platform_system != 'Windows'"]

[project.scripts]
tbq = "ternary_bonsai_turboquant.cli:main"

[tool.setuptools]
package-dir = {"" = "src"}

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-q"

```
`src/ternary_bonsai_turboquant/__init__.py`:

```py
from .benchmark import BenchmarkResult, MemorySnapshot, benchmark_generation, capture_memory_snapshot
from .cache import TurboQuantCache, TurboQuantCacheLayer
from .compression import PackedTensor, dequantize_tensor, quantize_tensor
from .runtime import GenerationResult, TurboQuantRuntime, TurboQuantRuntimeConfig

__all__ = [
    "BenchmarkResult",
    "GenerationResult",
    "MemorySnapshot",
    "PackedTensor",
    "TurboQuantCache",
    "TurboQuantCacheLayer",
    "TurboQuantRuntime",
    "TurboQuantRuntimeConfig",
    "benchmark_generation",
    "capture_memory_snapshot",
    "dequantize_tensor",
    "quantize_tensor",
]

__version__ = "0.1.0"

```
`src/ternary_bonsai_turboquant/__main__.py`:

```py
from .cli import main


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

```
`src/ternary_bonsai_turboquant/benchmark.py`:

```py
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
import csv
import resource
import sys
import time
from typing import Any, Callable

import torch


@dataclass(slots=True)
class MemorySnapshot:
    rss_mb: float | None
    cuda_allocated_mb: float | None
    cuda_reserved_mb: float | None
    cuda_peak_allocated_mb: float | None
    cuda_peak_reserved_mb: float | None


@dataclass(slots=True)
class BenchmarkResult:
    prompt: str
    input_token_count: int
    output_token_count: int
    elapsed_seconds: float
    tokens_per_second: float
    ttft_seconds: float | None
    memory_before: MemorySnapshot
    memory_after: MemorySnapshot
    compression_ratio: float | None = None


def capture_memory_snapshot() -> MemorySnapshot:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    rss_mb = usage.ru_maxrss / 1024.0
    if sys.platform == "darwin":
        rss_mb = rss_mb / 1024.0

    if torch.cuda.is_available():
        cuda_allocated_mb = torch.cuda.memory_allocated() / (1024.0**2)
        cuda_reserved_mb = torch.cuda.memory_reserved() / (1024.0**2)
        cuda_peak_allocated_mb = torch.cuda.max_memory_allocated() / (1024.0**2)
        cuda_peak_reserved_mb = torch.cuda.max_memory_reserved() / (1024.0**2)
    else:
        cuda_allocated_mb = None
        cuda_reserved_mb = None
        cuda_peak_allocated_mb = None
        cuda_peak_reserved_mb = None

    return MemorySnapshot(
        rss_mb=rss_mb,
        cuda_allocated_mb=cuda_allocated_mb,
        cuda_reserved_mb=cuda_reserved_mb,
        cuda_peak_allocated_mb=cuda_peak_allocated_mb,
        cuda_peak_reserved_mb=cuda_peak_reserved_mb,
    )


def benchmark_generation(
    generate: Callable[[], Any],
    *,
    prompt: str,
    input_token_count: int,
    output_token_count: int | None = None,
    ttft_seconds: float | None = None,
    compression_ratio: float | None = None,
) -> BenchmarkResult:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    memory_before = capture_memory_snapshot()
    start = time.perf_counter()
    generated = generate()
    elapsed = time.perf_counter() - start
    memory_after = capture_memory_snapshot()

    if output_token_count is None:
        output_token_count = getattr(generated, "output_token_count", 0)

    tokens_per_second = output_token_count / elapsed if elapsed > 0 else float("inf")
    return BenchmarkResult(
        prompt=prompt,
        input_token_count=input_token_count,
        output_token_count=output_token_count,
        elapsed_seconds=elapsed,
        tokens_per_second=tokens_per_second,
        ttft_seconds=ttft_seconds,
        memory_before=memory_before,
        memory_after=memory_after,
        compression_ratio=compression_ratio,
    )


def write_benchmark_csv(results: list[BenchmarkResult], path: str | Path) -> None:
    fieldnames = [
        "prompt",
        "input_token_count",
        "output_token_count",
        "elapsed_seconds",
        "tokens_per_second",
        "ttft_seconds",
        "compression_ratio",
        "rss_mb_before",
        "rss_mb_after",
        "cuda_allocated_mb_before",
        "cuda_allocated_mb_after",
        "cuda_reserved_mb_before",
        "cuda_reserved_mb_after",
        "cuda_peak_allocated_mb_before",
        "cuda_peak_allocated_mb_after",
        "cuda_peak_reserved_mb_before",
        "cuda_peak_reserved_mb_after",
    ]
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "prompt": result.prompt,
                    "input_token_count": result.input_token_count,
                    "output_token_count": result.output_token_count,
                    "elapsed_seconds": result.elapsed_seconds,
                    "tokens_per_second": result.tokens_per_second,
                    "ttft_seconds": result.ttft_seconds,
                    "compression_ratio": result.compression_ratio,
                    "rss_mb_before": result.memory_before.rss_mb,
                    "rss_mb_after": result.memory_after.rss_mb,
                    "cuda_allocated_mb_before": result.memory_before.cuda_allocated_mb,
                    "cuda_allocated_mb_after": result.memory_after.cuda_allocated_mb,
                    "cuda_reserved_mb_before": result.memory_before.cuda_reserved_mb,
                    "cuda_reserved_mb_after": result.memory_after.cuda_reserved_mb,
                    "cuda_peak_allocated_mb_before": result.memory_before.cuda_peak_allocated_mb,
                    "cuda_peak_allocated_mb_after": result.memory_after.cuda_peak_allocated_mb,
                    "cuda_peak_reserved_mb_before": result.memory_before.cuda_peak_reserved_mb,
                    "cuda_peak_reserved_mb_after": result.memory_after.cuda_peak_reserved_mb,
                }
            )

```
`src/ternary_bonsai_turboquant/cache.py`:

```py
from __future__ import annotations

from dataclasses import dataclass

import torch

from .compression import PackedTensor, dequantize_tensor, quantize_tensor

try:
    from transformers.cache_utils import Cache, CacheLayerMixin
except Exception as exc:  # pragma: no cover - fallback for environments without Transformers
    raise ImportError("Transformers is required for ternary_bonsai_turboquant.cache") from exc


def _infer_num_layers(config) -> int:
    text_config = config.get_text_config(decoder=True) if hasattr(config, "get_text_config") else config

    layer_types = getattr(text_config, "layer_types", None)
    if layer_types is not None:
        num_layers = len(layer_types)
    else:
        num_layers = (
            getattr(text_config, "num_hidden_layers", None)
            or getattr(text_config, "n_layer", None)
            or getattr(text_config, "num_layers", None)
        )

    if num_layers is None:
        raise ValueError("Unable to infer the number of layers from config. Pass num_layers explicitly.")

    shared_layers = getattr(text_config, "num_kv_shared_layers", 0) or 0
    num_layers -= shared_layers
    if num_layers <= 0:
        raise ValueError("Inferred a non-positive number of layers from config.")
    return int(num_layers)


@dataclass(slots=True)
class _RebuildState:
    keys: torch.Tensor
    values: torch.Tensor


class TurboQuantCacheLayer(CacheLayerMixin):
    is_sliding = False
    is_compileable = False

    def __init__(self, *, bits: int = 4, residual_length: int = 128, rotation_shift: int = 1):
        super().__init__()
        if residual_length < 1:
            raise ValueError("residual_length must be at least 1.")
        self.bits = bits
        self.residual_length = residual_length
        self.rotation_shift = rotation_shift
        self.max_cache_len = -1
        self.max_batch_size = 0
        self.num_heads = 0
        self.head_dim = 0
        self.cumulative_length = 0
        self._packed_keys: PackedTensor | None = None
        self._packed_values: PackedTensor | None = None

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self.dtype = key_states.dtype
        self.device = key_states.device
        self.max_batch_size, self.num_heads, _, self.head_dim = key_states.shape
        empty_shape = (self.max_batch_size, self.num_heads, 0, self.head_dim)
        self.keys = key_states.new_empty(empty_shape)
        self.values = value_states.new_empty(empty_shape)
        self.cumulative_length = 0
        self.is_initialized = True

    def _materialize_full_cache(self) -> _RebuildState:
        if not self.is_initialized:
            raise RuntimeError("TurboQuantCacheLayer is not initialized.")

        key_parts: list[torch.Tensor] = []
        value_parts: list[torch.Tensor] = []
        if self._packed_keys is not None:
            key_parts.append(dequantize_tensor(self._packed_keys))
        if self.keys is not None and self.keys.numel() > 0:
            key_parts.append(self.keys)
        if self._packed_values is not None:
            value_parts.append(dequantize_tensor(self._packed_values))
        if self.values is not None and self.values.numel() > 0:
            value_parts.append(self.values)

        if key_parts:
            keys = torch.cat(key_parts, dim=-2)
        else:
            keys = self.keys.new_empty((self.max_batch_size, self.num_heads, 0, self.head_dim))

        if value_parts:
            values = torch.cat(value_parts, dim=-2)
        else:
            values = self.values.new_empty((self.max_batch_size, self.num_heads, 0, self.head_dim))

        return _RebuildState(keys=keys, values=values)

    def _rebuild_from_full_cache(self, keys: torch.Tensor, values: torch.Tensor) -> None:
        self.max_batch_size, self.num_heads, _, self.head_dim = keys.shape
        self.device = keys.device
        self.dtype = keys.dtype
        self.cumulative_length = keys.shape[-2]
        if self.cumulative_length > self.residual_length:
            prefix_end = self.cumulative_length - self.residual_length
            self._packed_keys = quantize_tensor(
                keys[..., :prefix_end, :], bits=self.bits, rotation_shift=self.rotation_shift
            )
            self._packed_values = quantize_tensor(
                values[..., :prefix_end, :], bits=self.bits, rotation_shift=self.rotation_shift
            )
            self.keys = keys[..., prefix_end:, :].contiguous()
            self.values = values[..., prefix_end:, :].contiguous()
        else:
            self._packed_keys = None
            self._packed_values = None
            self.keys = keys.contiguous()
            self.values = values.contiguous()
        self.is_initialized = True

    def _compact_if_needed(self) -> None:
        if self.keys is None or self.keys.shape[-2] <= self.residual_length:
            return
        full = self._materialize_full_cache()
        self._rebuild_from_full_cache(full.keys, full.values)

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)

        if self.keys is None or self.keys.numel() == 0:
            self.keys = key_states.contiguous()
            self.values = value_states.contiguous()
        else:
            self.keys = torch.cat([self.keys, key_states], dim=-2)
            self.values = torch.cat([self.values, value_states], dim=-2)

        self.cumulative_length += key_states.shape[-2]
        self.max_batch_size = self.keys.shape[0]
        self.num_heads = self.keys.shape[1]
        self.head_dim = self.keys.shape[-1]
        self._compact_if_needed()
        full = self._materialize_full_cache()
        return full.keys, full.values

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        kv_offset = 0
        kv_length = self.get_seq_length() + query_length
        return kv_length, kv_offset

    def get_seq_length(self) -> int:
        return self.cumulative_length

    def get_max_cache_shape(self) -> int:
        return -1

    def reset(self) -> None:
        self._packed_keys = None
        self._packed_values = None
        self.cumulative_length = 0
        if self.is_initialized:
            empty_shape = (self.max_batch_size, self.num_heads, 0, self.head_dim)
            self.keys = self.keys.new_empty(empty_shape)
            self.values = self.values.new_empty(empty_shape)

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        if self.get_seq_length() == 0:
            return
        full = self._materialize_full_cache()
        keys = full.keys.index_select(0, beam_idx.to(full.keys.device))
        values = full.values.index_select(0, beam_idx.to(full.values.device))
        self._rebuild_from_full_cache(keys, values)

    def crop(self, max_length: int) -> None:
        if max_length < 0:
            max_length = self.get_seq_length() - abs(max_length)
        max_length = max(0, max_length)
        if self.get_seq_length() <= max_length:
            return
        full = self._materialize_full_cache()
        self._rebuild_from_full_cache(full.keys[..., :max_length, :], full.values[..., :max_length, :])

    def batch_repeat_interleave(self, repeats: int) -> None:
        if self.get_seq_length() == 0:
            return
        full = self._materialize_full_cache()
        keys = full.keys.repeat_interleave(repeats, dim=0)
        values = full.values.repeat_interleave(repeats, dim=0)
        self._rebuild_from_full_cache(keys, values)

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        if self.get_seq_length() == 0:
            return
        full = self._materialize_full_cache()
        keys = full.keys[indices, ...]
        values = full.values[indices, ...]
        self._rebuild_from_full_cache(keys, values)

    def offload(self):
        super().offload()
        if self._packed_keys is not None:
            self._packed_keys = self._packed_keys.to("cpu")
        if self._packed_values is not None:
            self._packed_values = self._packed_values.to("cpu")

    def prefetch(self):
        super().prefetch()
        if self._packed_keys is not None and self._packed_keys.scale.device != self.device:
            self._packed_keys = self._packed_keys.to(self.device)
        if self._packed_values is not None and self._packed_values.scale.device != self.device:
            self._packed_values = self._packed_values.to(self.device)


class TurboQuantCache(Cache):
    def __init__(
        self,
        config=None,
        num_layers: int | None = None,
        *,
        bits: int = 4,
        residual_length: int = 128,
        rotation_shift: int = 1,
        offloading: bool = False,
    ):
        if config is None and num_layers is None:
            raise ValueError("Provide either config or num_layers to construct TurboQuantCache.")
        if num_layers is None:
            num_layers = _infer_num_layers(config)

        self.config = config
        self.bits = bits
        self.residual_length = residual_length
        self.rotation_shift = rotation_shift

        layers = [
            TurboQuantCacheLayer(bits=bits, residual_length=residual_length, rotation_shift=rotation_shift)
            for _ in range(num_layers)
        ]
        super().__init__(layers=layers, offloading=offloading)

    @classmethod
    def from_config(
        cls,
        config,
        *,
        bits: int = 4,
        residual_length: int = 128,
        rotation_shift: int = 1,
        offloading: bool = False,
    ) -> "TurboQuantCache":
        return cls(
            config=config,
            bits=bits,
            residual_length=residual_length,
            rotation_shift=rotation_shift,
            offloading=offloading,
        )

```
`src/ternary_bonsai_turboquant/cli.py`:

```py
from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from .benchmark import benchmark_generation, write_benchmark_csv
from .runtime import TurboQuantRuntime, TurboQuantRuntimeConfig


def _build_runtime(args: argparse.Namespace) -> TurboQuantRuntime:
    config = TurboQuantRuntimeConfig(
        model_name_or_path=args.model,
        device=args.device,
        torch_dtype=args.dtype,
        device_map=args.device_map,
        trust_remote_code=args.trust_remote_code,
        local_files_only=args.local_files_only,
        use_flash_attention_2=args.flash_attention_2,
        compile_model=args.compile_model,
        bits=args.bits,
        residual_length=args.residual_length,
        rotation_shift=args.rotation_shift,
    )
    runtime = TurboQuantRuntime(config)
    runtime.load()
    return runtime


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tbq", description="Ternary Bonsai + TurboQuant runtime")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common_arguments(command_parser: argparse.ArgumentParser) -> None:
        command_parser.add_argument("--model", required=True, help="Model name or path")
        command_parser.add_argument("--prompt", required=True, help="Prompt text")
        command_parser.add_argument("--max-new-tokens", type=int, default=64)
        command_parser.add_argument("--temperature", type=float, default=0.0)
        command_parser.add_argument("--top-p", type=float, default=1.0)
        command_parser.add_argument("--device", default="auto")
        command_parser.add_argument("--dtype", default="auto")
        command_parser.add_argument("--device-map", default=None)
        command_parser.add_argument("--bits", type=int, default=4)
        command_parser.add_argument("--residual-length", type=int, default=128)
        command_parser.add_argument("--rotation-shift", type=int, default=1)
        command_parser.add_argument("--flash-attention-2", action="store_true")
        command_parser.add_argument("--compile-model", action="store_true")
        command_parser.add_argument("--trust-remote-code", action="store_true")
        command_parser.add_argument("--local-files-only", action="store_true")

    generate_parser = subparsers.add_parser("generate", help="Generate text")
    add_common_arguments(generate_parser)
    generate_parser.add_argument("--no-turboquant-cache", action="store_true")
    generate_parser.add_argument("--stream", action="store_true")

    benchmark_parser = subparsers.add_parser("benchmark", help="Benchmark generation")
    add_common_arguments(benchmark_parser)
    benchmark_parser.add_argument("--csv", default=None, help="Optional CSV output path")
    benchmark_parser.add_argument("--no-turboquant-cache", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.device_map == "none":
        args.device_map = None

    runtime = _build_runtime(args)

    if args.command == "generate":
        if args.stream:
            chunks = []
            for chunk in runtime.stream_text(
                args.prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                use_turboquant_cache=not args.no_turboquant_cache,
            ):
                chunks.append(chunk)
                print(chunk, end="", flush=True)
            print()
            return 0

        result = runtime.generate_text(
            args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            use_turboquant_cache=not args.no_turboquant_cache,
        )
        print(result.text)
        return 0

    if args.command == "benchmark":
        benchmark = benchmark_generation(
            lambda: runtime.generate_text(
                args.prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                use_turboquant_cache=not args.no_turboquant_cache,
            ),
            prompt=args.prompt,
            input_token_count=runtime.tokenizer(args.prompt, return_tensors="pt")["input_ids"].shape[-1],
        )
        if args.csv:
            write_benchmark_csv([benchmark], args.csv)
        print(json.dumps(asdict(benchmark), indent=2, default=str))
        return 0

    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

```
`src/ternary_bonsai_turboquant/compression.py`:

```py
from __future__ import annotations

from dataclasses import dataclass
import math

import torch


def _require_supported_bits(bits: int) -> None:
    if bits not in {2, 4, 8}:
        raise ValueError(f"Unsupported quantization bit width: {bits}. Expected 2, 4, or 8.")


def rotate_last_dim(tensor: torch.Tensor, shift: int) -> torch.Tensor:
    if tensor.numel() == 0:
        return tensor
    if tensor.ndim == 0:
        return tensor
    shift = shift % tensor.shape[-1] if tensor.shape[-1] > 0 else 0
    if shift == 0:
        return tensor
    return torch.roll(tensor, shifts=shift, dims=-1)


def inverse_rotate_last_dim(tensor: torch.Tensor, shift: int) -> torch.Tensor:
    if tensor.numel() == 0:
        return tensor
    if tensor.ndim == 0:
        return tensor
    shift = shift % tensor.shape[-1] if tensor.shape[-1] > 0 else 0
    if shift == 0:
        return tensor
    return torch.roll(tensor, shifts=-shift, dims=-1)


def _pack_indices(indices: torch.Tensor, bits: int) -> torch.Tensor:
    _require_supported_bits(bits)
    indices = indices.to(torch.uint8).reshape(-1)
    if bits == 8:
        return indices

    values_per_byte = 8 // bits
    if values_per_byte * bits != 8:
        raise ValueError(f"Bit width {bits} does not divide 8 evenly.")

    pad = (-indices.numel()) % values_per_byte
    if pad:
        indices = torch.cat([indices, torch.zeros(pad, dtype=torch.uint8, device=indices.device)])

    indices = indices.view(-1, values_per_byte)
    packed = torch.zeros(indices.shape[0], dtype=torch.uint8, device=indices.device)
    mask = (1 << bits) - 1
    for slot in range(values_per_byte):
        packed |= (indices[:, slot] & mask) << (slot * bits)
    return packed


def _unpack_indices(packed: torch.Tensor, bits: int, count: int) -> torch.Tensor:
    _require_supported_bits(bits)
    packed = packed.to(torch.uint8).reshape(-1)
    if bits == 8:
        return packed[:count].to(torch.int64)

    values_per_byte = 8 // bits
    mask = (1 << bits) - 1
    chunks = []
    for slot in range(values_per_byte):
        chunks.append(((packed >> (slot * bits)) & mask).to(torch.int64))

    if not chunks:
        return torch.empty(0, dtype=torch.int64, device=packed.device)

    return torch.stack(chunks, dim=-1).reshape(-1)[:count]


@dataclass(slots=True)
class PackedTensor:
    packed: torch.Tensor
    scale: torch.Tensor
    shape: tuple[int, ...]
    bits: int
    rotation_shift: int
    original_dtype: torch.dtype

    def to(self, device: torch.device | str) -> "PackedTensor":
        return PackedTensor(
            packed=self.packed.to(device=device),
            scale=self.scale.to(device=device),
            shape=self.shape,
            bits=self.bits,
            rotation_shift=self.rotation_shift,
            original_dtype=self.original_dtype,
        )


def quantize_tensor(tensor: torch.Tensor, *, bits: int = 4, rotation_shift: int = 1) -> PackedTensor:
    """
    Quantize a tensor with:
    1. a reversible roll on the last dimension
    2. per-token symmetric scaling across the last dimension
    3. uniform codebook quantization
    4. bit packing
    """

    _require_supported_bits(bits)
    if tensor.numel() == 0:
        empty = torch.empty(0, dtype=torch.uint8, device=tensor.device)
        return PackedTensor(
            packed=empty,
            scale=torch.empty_like(tensor[..., :1], dtype=torch.float32),
            shape=tuple(tensor.shape),
            bits=bits,
            rotation_shift=rotation_shift,
            original_dtype=tensor.dtype,
        )

    rotated = rotate_last_dim(tensor, rotation_shift).to(torch.float32)
    scale = rotated.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
    normalized = (rotated / scale).clamp(-1.0, 1.0)

    levels = 1 << bits
    indices = torch.round((normalized + 1.0) * (levels - 1) / 2.0).to(torch.int64)
    indices = indices.clamp_(0, levels - 1)
    packed = _pack_indices(indices, bits)

    return PackedTensor(
        packed=packed,
        scale=scale.to(torch.float32),
        shape=tuple(tensor.shape),
        bits=bits,
        rotation_shift=rotation_shift,
        original_dtype=tensor.dtype,
    )


def dequantize_tensor(packed_tensor: PackedTensor) -> torch.Tensor:
    if math.prod(packed_tensor.shape) == 0:
        return torch.empty(packed_tensor.shape, dtype=packed_tensor.original_dtype, device=packed_tensor.scale.device)

    levels = 1 << packed_tensor.bits
    count = math.prod(packed_tensor.shape)
    indices = _unpack_indices(packed_tensor.packed, packed_tensor.bits, count)
    values = indices.to(torch.float32) * (2.0 / (levels - 1)) - 1.0
    values = values.reshape(packed_tensor.shape).to(device=packed_tensor.scale.device)
    rotated = values * packed_tensor.scale.to(device=values.device)
    restored = inverse_rotate_last_dim(rotated, packed_tensor.rotation_shift)
    return restored.to(dtype=packed_tensor.original_dtype)

```
`src/ternary_bonsai_turboquant/runtime.py`:

```py
from __future__ import annotations

from dataclasses import asdict, dataclass
import threading
import time
from typing import Any, Iterator

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

from .cache import TurboQuantCache


def _resolve_torch_dtype(value: str | torch.dtype | None) -> torch.dtype | None:
    if value is None or value == "auto":
        return None
    if isinstance(value, torch.dtype):
        return value
    if not isinstance(value, str):
        raise TypeError(f"Unsupported dtype value: {value!r}")
    dtype = getattr(torch, value, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"Unknown torch dtype name: {value}")
    return dtype


def _resolve_device(device: str | torch.device | None) -> torch.device:
    if device is None or device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


@dataclass(slots=True)
class TurboQuantRuntimeConfig:
    model_name_or_path: str
    device: str | torch.device = "auto"
    torch_dtype: str | torch.dtype | None = "auto"
    device_map: Any | None = None
    trust_remote_code: bool = False
    local_files_only: bool = False
    use_flash_attention_2: bool = False
    compile_model: bool = False
    bits: int = 4
    residual_length: int = 128
    rotation_shift: int = 1


@dataclass(slots=True)
class GenerationResult:
    prompt: str
    text: str
    input_token_count: int
    output_token_count: int
    elapsed_seconds: float


class TurboQuantRuntime:
    def __init__(self, config: TurboQuantRuntimeConfig):
        self.config = config
        self.tokenizer = None
        self.model = None

    @property
    def device(self) -> torch.device:
        if self.model is not None:
            try:
                return next(self.model.parameters()).device
            except StopIteration:
                pass
        return _resolve_device(self.config.device)

    def load(self) -> "TurboQuantRuntime":
        tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_name_or_path,
            trust_remote_code=self.config.trust_remote_code,
            local_files_only=self.config.local_files_only,
        )
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token

        model_kwargs: dict[str, Any] = {
            "trust_remote_code": self.config.trust_remote_code,
            "local_files_only": self.config.local_files_only,
        }
        dtype = _resolve_torch_dtype(self.config.torch_dtype)
        if dtype is not None:
            model_kwargs["torch_dtype"] = dtype
        if self.config.device_map is not None:
            model_kwargs["device_map"] = self.config.device_map
        if self.config.use_flash_attention_2:
            model_kwargs["attn_implementation"] = "flash_attention_2"

        model = AutoModelForCausalLM.from_pretrained(self.config.model_name_or_path, **model_kwargs)
        model.eval()
        if self.config.compile_model and hasattr(torch, "compile"):
            model = torch.compile(model)
        if self.config.device_map is None:
            model = model.to(_resolve_device(self.config.device))

        self.tokenizer = tokenizer
        self.model = model
        return self

    def build_cache(self) -> TurboQuantCache:
        if self.model is None:
            raise RuntimeError("Load the runtime before building a cache.")
        return TurboQuantCache.from_config(
            self.model.config,
            bits=self.config.bits,
            residual_length=self.config.residual_length,
            rotation_shift=self.config.rotation_shift,
        )

    def _prepare_inputs(self, prompt: str) -> dict[str, torch.Tensor]:
        if self.tokenizer is None:
            raise RuntimeError("Load the runtime before generating.")
        inputs = self.tokenizer(prompt, return_tensors="pt")
        if self.config.device_map is None:
            inputs = {name: tensor.to(self.device) for name, tensor in inputs.items()}
        return inputs

    def generate_text(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 1.0,
        use_turboquant_cache: bool = True,
        **generation_kwargs: Any,
    ) -> GenerationResult:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Load the runtime before generating.")

        inputs = self._prepare_inputs(prompt)
        cache = self.build_cache() if use_turboquant_cache else None
        generate_kwargs: dict[str, Any] = {"max_new_tokens": max_new_tokens, "use_cache": True, **generation_kwargs}
        if temperature > 0:
            generate_kwargs["do_sample"] = True
            generate_kwargs["temperature"] = temperature
            generate_kwargs["top_p"] = top_p
        else:
            generate_kwargs["do_sample"] = False
        if cache is not None:
            generate_kwargs["past_key_values"] = cache

        start = time.perf_counter()
        with torch.no_grad():
            output_ids = self.model.generate(**inputs, **generate_kwargs)
        elapsed = time.perf_counter() - start

        prompt_length = inputs["input_ids"].shape[-1]
        generated_length = output_ids.shape[-1] - prompt_length
        text = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
        return GenerationResult(
            prompt=prompt,
            text=text,
            input_token_count=prompt_length,
            output_token_count=generated_length,
            elapsed_seconds=elapsed,
        )

    def stream_text(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 1.0,
        use_turboquant_cache: bool = True,
        **generation_kwargs: Any,
    ) -> Iterator[str]:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Load the runtime before generating.")

        inputs = self._prepare_inputs(prompt)
        cache = self.build_cache() if use_turboquant_cache else None
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        generate_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "use_cache": True,
            "streamer": streamer,
            **generation_kwargs,
        }
        if temperature > 0:
            generate_kwargs["do_sample"] = True
            generate_kwargs["temperature"] = temperature
            generate_kwargs["top_p"] = top_p
        else:
            generate_kwargs["do_sample"] = False
        if cache is not None:
            generate_kwargs["past_key_values"] = cache

        def _run_generation() -> None:
            with torch.no_grad():
                self.model.generate(**inputs, **generate_kwargs)

        thread = threading.Thread(target=_run_generation, daemon=True)
        thread.start()
        yield from streamer
        thread.join()

    def to_json(self) -> dict[str, Any]:
        return {
            "config": asdict(self.config),
            "loaded": self.model is not None,
        }

```
`src/ternary_bonsai_turboquant/streaming.py`:

```py
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

from transformers import TextIteratorStreamer


@dataclass(slots=True)
class StreamChunk:
    text: str


def build_iterator_streamer(tokenizer) -> TextIteratorStreamer:
    return TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)


def stream_chunks(streamer: TextIteratorStreamer) -> Iterator[StreamChunk]:
    for text in streamer:
        yield StreamChunk(text=text)

```
`ternary_bonsai_turboquant/__init__.py`:

```py
from __future__ import annotations

from pathlib import Path
from pkgutil import extend_path


__path__ = extend_path(__path__, __name__)  # type: ignore[name-defined]
_src_package = Path(__file__).resolve().parents[1] / "src" / __name__
if _src_package.exists():
    __path__.append(str(_src_package))  # type: ignore[attr-defined]

from .benchmark import BenchmarkResult, MemorySnapshot, benchmark_generation, capture_memory_snapshot
from .cache import TurboQuantCache, TurboQuantCacheLayer
from .compression import PackedTensor, dequantize_tensor, quantize_tensor
from .runtime import GenerationResult, TurboQuantRuntime, TurboQuantRuntimeConfig

__all__ = [
    "BenchmarkResult",
    "GenerationResult",
    "MemorySnapshot",
    "PackedTensor",
    "TurboQuantCache",
    "TurboQuantCacheLayer",
    "TurboQuantRuntime",
    "TurboQuantRuntimeConfig",
    "benchmark_generation",
    "capture_memory_snapshot",
    "dequantize_tensor",
    "quantize_tensor",
]

__version__ = "0.1.0"

```
`ternary_bonsai_turboquant/__main__.py`:

```py
from .cli import main


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

```
`tests/conftest.py`:

```py
from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

```
`tests/test_cache.py`:

```py
from __future__ import annotations

import torch
from transformers import LlamaConfig

from ternary_bonsai_turboquant.cache import TurboQuantCache, TurboQuantCacheLayer


def _make_layer() -> TurboQuantCacheLayer:
    return TurboQuantCacheLayer(bits=4, residual_length=2, rotation_shift=1)


def test_cache_layer_update_crop_and_reorder():
    layer = _make_layer()
    k1 = torch.randn(2, 4, 1, 8)
    v1 = torch.randn(2, 4, 1, 8)
    k2 = torch.randn(2, 4, 2, 8)
    v2 = torch.randn(2, 4, 2, 8)

    out_k, out_v = layer.update(k1, v1)
    assert out_k.shape == k1.shape
    assert out_v.shape == v1.shape
    assert layer.get_seq_length() == 1

    out_k, out_v = layer.update(k2, v2)
    assert out_k.shape[-2] == 3
    assert out_v.shape[-2] == 3
    assert layer.get_seq_length() == 3

    layer.crop(2)
    assert layer.get_seq_length() == 2

    layer.reorder_cache(torch.tensor([1, 0], dtype=torch.long))
    assert layer.keys.shape[0] == 2
    assert layer.values.shape[0] == 2


def test_cache_container_initializes_from_config():
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    cache = TurboQuantCache.from_config(config, bits=4, residual_length=2)
    assert len(cache) == 2
    assert cache.get_seq_length() == 0

    k = torch.randn(1, 2, 1, 8)
    v = torch.randn(1, 2, 1, 8)
    cache.update(k, v, layer_idx=0)
    cache.update(k, v, layer_idx=1)
    assert cache.get_seq_length() == 1

```
`tests/test_compression.py`:

```py
from __future__ import annotations

import torch

from ternary_bonsai_turboquant.compression import dequantize_tensor, quantize_tensor


def test_quantize_and_dequantize_preserves_shape_and_dtype():
    tensor = torch.randn(2, 3, 4, 7, dtype=torch.float16)
    packed = quantize_tensor(tensor, bits=4, rotation_shift=2)
    restored = dequantize_tensor(packed)

    assert restored.shape == tensor.shape
    assert restored.dtype == tensor.dtype
    assert torch.isfinite(restored).all()


def test_quantize_handles_empty_tensor():
    tensor = torch.empty(1, 2, 0, 7, dtype=torch.float32)
    packed = quantize_tensor(tensor, bits=4)
    restored = dequantize_tensor(packed)

    assert restored.shape == tensor.shape
    assert restored.numel() == 0

```
`tests/test_runtime.py`:

```py
from __future__ import annotations

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from ternary_bonsai_turboquant.cache import TurboQuantCache


def test_custom_cache_runs_with_tiny_llama_generate():
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    model = LlamaForCausalLM(config)
    model.eval()

    input_ids = torch.randint(0, config.vocab_size, (1, 4))
    cache = TurboQuantCache.from_config(model.config, bits=4, residual_length=2)

    with torch.no_grad():
        output_ids = model.generate(
            input_ids=input_ids,
            past_key_values=cache,
            use_cache=True,
            max_new_tokens=2,
            do_sample=False,
        )

    assert output_ids.shape[-1] == input_ids.shape[-1] + 2
    assert cache.get_seq_length() >= input_ids.shape[-1]

```
`todo.md`:

```md
# Ternary Bonsai + TurboQuant
## Implementation Todo

- [ ] Phase 0 — Project setup
  - [ ] Set the project to Python 3.12
  - [ ] Standardize on `uv` or `pip` for dependency management
  - [ ] Verify CUDA and PyTorch are available
  - [ ] Install core runtime dependencies: `transformers`, `accelerate`, `flash-attn`
  - [ ] Establish a clean repository layout and a working bootstrap path
  - [ ] Confirm the project imports and starts successfully

- [ ] Phase 1 — Load Bonsai
  - [ ] Load the tokenizer with `AutoTokenizer`
  - [ ] Load the model with `AutoModelForCausalLM`
  - [ ] Run baseline text generation end to end
  - [ ] Confirm the model can answer a prompt without TurboQuant

- [ ] Phase 2 — Understand Transformers cache flow
  - [ ] Inspect `DynamicCache`
  - [ ] Inspect `Cache`
  - [ ] Trace `past_key_values` through generation
  - [ ] Document the cache lifecycle for implementation use

- [ ] Phase 3 — TurboQuant cache
  - [ ] Implement `TurboQuantCache(Cache)`
  - [ ] Implement `update()`
  - [ ] Implement `get_seq_length()`
  - [ ] Implement `reorder_cache()`
  - [ ] Implement `crop()`
  - [ ] Implement `reset()`
  - [ ] Verify the cache class compiles and instantiates

- [ ] Phase 4 — Hook cache into generation
  - [ ] Replace `DynamicCache` with `TurboQuantCache`
  - [ ] Keep model changes out of the critical path where possible
  - [ ] Verify `generate()` works with the new cache path

- [ ] Phase 5 — Compression
  - [ ] Implement rotation
  - [ ] Implement codebook support
  - [ ] Implement packing
  - [ ] Implement unpacking
  - [ ] Validate compressed KV behavior against baseline output

- [ ] Phase 6 — Benchmarking
  - [ ] Measure VRAM usage
  - [ ] Measure RAM usage
  - [ ] Measure tokens/sec
  - [ ] Measure TTFT
  - [ ] Measure compression ratio
  - [ ] Save benchmark results to CSV

- [ ] Phase 7 — FlashAttention2
  - [ ] Enable `attn_implementation="flash_attention_2"`
  - [ ] Re-run benchmarks with FlashAttention2 enabled
  - [ ] Compare results against the baseline path

- [ ] Phase 8 — `torch.compile`
  - [ ] Compile the attention path
  - [ ] Compile the decoder path
  - [ ] Re-run benchmarks
  - [ ] Record correctness and performance impact

- [ ] Phase 9 — Streaming
  - [ ] Implement a streamer abstraction
  - [ ] Add console streaming
  - [ ] Add WebSocket streaming
  - [ ] Add REST streaming

- [ ] Phase 10 — Chat
  - [ ] Add multi-turn conversation state
  - [ ] Implement persistent cache behavior
  - [ ] Implement context reset behavior

- [ ] Phase 11 — Long context
  - [ ] Benchmark 8K context
  - [ ] Benchmark 16K context
  - [ ] Benchmark 32K context
  - [ ] Benchmark 64K context
  - [ ] Benchmark 128K context

- [ ] Phase 12 — Memory monitor
  - [ ] Display weights memory
  - [ ] Display KV cache memory
  - [ ] Display activations memory
  - [ ] Display reserved memory
  - [ ] Display allocated memory

- [ ] Phase 13 — Profiler
  - [ ] Add `torch.profiler` support
  - [ ] Capture Nsight traces
  - [ ] Capture memory snapshots

- [ ] Phase 14 — Kernel optimization
  - [ ] Optimize packing
  - [ ] Optimize unpacking
  - [ ] Optimize rotation

- [ ] Phase 15 — Multi-GPU
  - [ ] Support `accelerate`
  - [ ] Support `device_map`
  - [ ] Evaluate FSDP support

- [ ] Phase 16 — Evaluation
  - [ ] Run MMLU
  - [ ] Run HumanEval
  - [ ] Run LongBench
  - [ ] Run MTBench

- [ ] Phase 17 — Packaging
  - [ ] Add a CLI entrypoint
  - [ ] Add a Python API
  - [ ] Add a REST API

- [ ] Phase 18 — Documentation
  - [ ] Document architecture
  - [ ] Document APIs
  - [ ] Document benchmarks
  - [ ] Add usage examples

- [ ] Phase 19 — Research paper
  - [ ] Draft the paper title: "Unified Runtime for Native Ternary Bonsai with TurboQuant KV Cache"
  - [ ] Outline background, method, experiments, results, and limitations
  - [ ] Collect benchmark tables and figures


```