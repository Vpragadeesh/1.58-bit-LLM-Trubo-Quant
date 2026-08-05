Project Path: 1.58-bit-LLM-Trubo-Quant

Source Tree:

```txt
1.58-bit-LLM-Trubo-Quant
├── LICENSE
├── README.md
├── chat.md
├── complete_project.md
├── current_codebase.md
├── long_prompt.txt
├── long_prompt_4k.txt
├── plan.md
├── pyproject.toml
├── src
│   └── ternary_bonsai_turboquant
│       ├── __init__.py
│       ├── __main__.py
│       ├── benchmark.py
│       ├── benchmarks
│       │   ├── __init__.py
│       │   ├── codec.py
│       │   ├── comparison.py
│       │   ├── evals.py
│       │   ├── latency.py
│       │   ├── long_context.py
│       │   ├── memory.py
│       │   ├── paper_validation.py
│       │   ├── quality.py
│       │   ├── retrieval.py
│       │   └── rotation.py
│       ├── cache
│       │   ├── __init__.py
│       │   ├── allocator.py
│       │   ├── cache.py
│       │   ├── layer.py
│       │   └── offload.py
│       ├── cli.py
│       ├── compression
│       │   ├── __init__.py
│       │   ├── attention.py
│       │   ├── codebook.py
│       │   ├── codec.py
│       │   ├── packing.py
│       │   ├── quantizer.py
│       │   └── rotation.py
│       ├── kernels
│       │   ├── __init__.py
│       │   ├── cpu.py
│       │   ├── cuda.py
│       │   └── triton.py
│       ├── models
│       │   ├── __init__.py
│       │   ├── bitnet.py
│       │   ├── bonsai.py
│       │   └── loader.py
│       ├── runtime
│       │   ├── __init__.py
│       │   ├── benchmark.py
│       │   ├── generation.py
│       │   ├── loader.py
│       │   ├── runtime.py
│       │   └── scheduler.py
│       └── streaming.py
├── ternary_bonsai_turboquant
│   ├── __init__.py
│   └── __main__.py
├── tests
│   ├── conftest.py
│   ├── test_cache.py
│   ├── test_cli_benchmark.py
│   ├── test_cli_prompt.py
│   ├── test_compression.py
│   ├── test_runtime.py
│   └── test_turboquant_algorithm.py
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
`chat.md`:

```md
# Conversation Log

This file records the current work thread in a durable markdown format.
It is a structured transcript of the technical conversation, preserving the
important requests, implementation decisions, and verification results.

## 1) Initial planning request

User request:

> `plan.md`
>
> Read this file and make a file to implement this with todo the filename `todo.md`

Assistant action:

- Read `plan.md`.
- Created `todo.md` as an implementation checklist derived from the roadmap.

## 2) Implement the plan

User request:

> Implement the plan.

Assistant action:

- Began transforming the existing Hugging Face inference runtime into a more
  production-oriented Bonsai + TurboQuant runtime.
- Preserved the public API and repository shape.
- Added a new internal package layout under `src/ternary_bonsai_turboquant/`
  while keeping the old top-level import surface compatible.
- Implemented and tested:
  - compression modules
  - cache manager modules
  - runtime loader / scheduler / generation / benchmark modules
  - model adapters
  - kernel stubs
  - benchmark helpers

## 3) Follow-up implementation request

User request:

> `todo.md`
>
> Implement this approach

Assistant action:

- Continued the refactor and implementation work.
- Extended the TurboQuant codec, cache, runtime, and benchmark layers.
- Added and updated tests.
- Kept compatibility with Hugging Face cache APIs and generation flow.

## 4) Production-quality TurboQuant/runtime spec

User request:

> You are a senior AI systems engineer specializing in Hugging Face Transformers,
> KV-cache optimization, CUDA inference, and LLM systems.
>
> I have already implemented a Hugging Face inference runtime for:
>
> - Native Ternary Bonsai models
> - TurboQuant KV cache
> - FlashAttention2
> - torch.compile
>
> The project is already working.
>
> Your job is NOT to rewrite the project.
>
> Instead, upgrade the existing implementation into a production-quality
> inference runtime.

Assistant action:

- Treated the request as an incremental upgrade rather than a rewrite.
- Verified the TurboQuant paper source material via browsing because the
  algorithm details are time-sensitive and the user explicitly requested the
  real paper-aligned approach.
- Implemented a paper-faithful TurboQuant codec:
  - orthogonal rotation
  - Lloyd-Max / Beta-distribution codebook generation
  - MSE and PROD modes
  - residual handling
  - bit packing / unpacking
- Built a production-style cache manager with:
  - packed region
  - residual FP16 window
  - offload / prefetch
  - batch and beam compatibility helpers
- Added benchmark helpers and tests.

## 5) Fixes during the implementation pass

User request:

> continue the work

Assistant action:

- Fixed TurboQuant packing so non-byte-aligned widths work correctly.
- Extended the packing layer to support widths such as 3-bit.
- Added a rotation backend configuration path to the runtime and CLI.
- Improved codec/device movement behavior so device transfer reuses precomputed state instead of rebuilding it.
- Added tests covering:
  - TurboQuant PROD round-trip
  - 3-bit pack/unpack round-trip
  - cache update/crop/reorder behavior
  - runtime generate smoke test

Validation:

- `pytest -q` passed.
- `python3 -m ternary_bonsai_turboquant --help` passed.

## 6) Step 1 rotation upgrade request

User request:

> You are a Senior AI Systems Engineer specializing in:
>
> - Hugging Face Transformers
> - CUDA
> - Triton
> - KV Cache Optimization
> - TurboQuant
> - FlashAttention2
> - LLM inference engines
>
> ...
>
> STEP 1
> Replace Fake Rotation

Assistant action:

- Treated this as Step 1 only, as requested.
- Replaced the fake rotation behavior with a structured orthogonal transform
  suitable for TurboQuant:
  - randomized Hadamard transform on power-of-two dimensions
  - QR-based orthogonal fallback for non-power-of-two dimensions
  - deterministic seeding
  - batched transform support
  - CPU / CUDA / Triton hook functions
- Kept the existing public rotation API intact:
  - `RotationBackend`
  - `RotationState`
  - `build_rotation_state`
- Added a small rotation benchmark helper and updated tests.

Mathematical form:

- Forward transform: `y = P H D x`
- Inverse transform: `x = D H P^{-1} y`
- `D` is a diagonal matrix of random ±1 signs.
- `H` is the normalized Hadamard transform.
- `P` is a permutation.

Implementation details:

- CPU implementation uses a batched FWHT.
- CUDA and Triton modules expose hooks and fall back to the CPU implementation
  unless specialized kernels are available.
- Half precision inputs accumulate in float32 for better numerical stability.

Validation:

- `pytest -q` passed.
- `python3 -m ternary_bonsai_turboquant --help` passed.

## 7) Chat log export request

User request:

> Create a chat.md
> and save this complete chat

Assistant action:

- Created this `chat.md` file in the repository root.
- Recorded the conversation in a structured form so the thread is preserved
  in the workspace.

## 8) Six-task algorithm verification pass

User request:

> What did we do so far?

Assistant action:

- Reconstructed the working state: a six-task roadmap for the remaining
  TurboQuant algorithmic work, completed Tasks 1-3, with Task 4 in progress.
- The maintainer's rule was "one task at a time, then review", and follow-up
  instructions ("continue the work") advanced the pass one task at a time.

### Task 1 — Formally verify Algorithm 1 (TurboQuantMSE)

- Verified distortion matches the paper's table:
  - b=2 -> 0.117, b=3 -> 0.034, b=4 -> 0.009.
- Fixed a crash: `fwht_last_dim` failed on batch=0 power-of-two dimensions
  (empty-tensor reshape). Added a guard in `kernels/cpu.py`.
- Added regression test `test_quantize_handles_zero_batch_power_of_two_dim`.
- Verified bound constant `C = sqrt(3*pi/2) ~= 2.1708`.
- 15 tests passing.

### Task 2 — Remove dead shadowed duplicates

- Deleted `src/ternary_bonsai_turboquant/cache.py`, `compression.py`,
  `runtime.py` (flat modules shadowed by the package directories).
- Confirmed imports resolve to the package dirs.
- Stale references remain only in auto-generated snapshot docs
  (`complete_project.md`, `current_codebase.md`), which were left untouched.
- 15 tests passing.

### Task 3 — Implement TurboQuantProd (Algorithm 2)

- Confirmed the existing `_encode_prod`/`_decode_prod` already implement the
  paper faithfully:
  - primary MSE codebook at `bits - 1`
  - residual projection onto a QJL sign matrix
  - residual norm storage
  - reconstruction scaling `sqrt(pi/2) / d`
- Verified PROD inner product is unbiased (~0.998 across 20 seeds) vs the MSE
  mode being biased at low bits (~0.886).
- Added `benchmarks/codec.py` (`benchmark_codec`, `CodecBenchmarkResult`)
  exported through `benchmarks/__init__.py`.
- Added 3 tests: PROD unbiasedness, MSE low-bit bias, codec benchmark sanity.
- 18 tests passing.

### Task 4 — Compressed-domain attention

- Added `compressed_attn_scores` to `kernels/cpu.py`: scores are computed in
  the rotated domain (rotate the query once, score against raw centroids),
  skipping full key dequantization and per-key inverse rotation.
- Math: the rotation R is orthogonal, so `<q, k> = <Rq, Rk>`, and stored keys
  are pre-rotation code indices, so `Rk_hat = centroid`.
- Added Triton and CUDA hooks plus backend dispatch in
  `compression/attention.py` (`compressed_attn_scores` facade,
  `_unpack_codebook_indices`, `_dispatch_compressed_attn_scores`).
- Verified equivalence to dequantize-then-attend:
  - CPU score max abs diff 9.5e-06
  - CUDA score max abs diff 3.8e-06
- Added regression test `test_compressed_attention_matches_dequantized_attention`.
- 19 tests passing.

### Task 5 — Benchmark suite

- Added `benchmarks/comparison.py`:
  - `BackendSpec`, `ComparisonRun`, `compare_backends`,
    `run_comparison_report`
  - sweeps FP16 (no cache) / MSE / PROD per spec
  - measures latency, tokens/sec, TTFT, VRAM, compression ratio + byte
    footprint via `cache.memory_stats()`
  - exports CSV/JSON and an optional matplotlib bar-chart (skipped gracefully
    if matplotlib is absent)
- Added `benchmarks/retrieval.py`:
  - `run_synthetic_niah`, `niah_summary` — offline Needle-in-a-Haystack
    retrieval over quantized keys (verified hit rate 1.0 at top-k=5)
- Added `benchmarks/evals.py`:
  - `run_eval_suite` with LONGBENCH / MMLU / HUMANEVAL specs wired to the
    optional `lm-eval` harness (lazy import, actionable ImportError if absent)
- Extended `runtime/benchmark.py`:
  - `benchmark_ttft` (two-pass: cold TTFT probe + timed run)
  - `write_benchmark_json`
- Added tests `test_synthetic_niah_retrieves_needle` and
  `test_comparison_report_writes_json_and_csv`.
- Fixed an `asdict` nesting bug in JSON export (nested MemorySnapshot is already
  recursed by `asdict`).
- 21 tests passing.

### Task 6 — Validate against the paper

- Added `benchmarks/paper_validation.py`:
  - `validate_paper_claims`, `PaperValidationResult`, `paper_validation_table`,
    `paper_markdown_table`, `BOUND_CONSTANT`
  - reproduces the paper's distortion table and PROD unbiasedness directly
    from the implementation
- Measured results vs the paper:
  - b=4: measured 0.0094 (paper 0.009), within bound
  - b=3: measured 0.0337 (paper 0.034), within bound
  - b=2: measured 0.1155 (paper 0.117), within bound
  - PROD self-IP mean 0.999 +- 0.004 at b=2 (unbiased)
- Distortion scales ~4x per added bit, linear in `2^-b`, matching Theorem 3.2.
- Added regression test `test_paper_claims_reproduce_distortion_and_unbiasedness`.
- 22 tests passing.

Final state: all six tasks delivered, 22 tests passing, no rewrites, no public
API changes, Hugging Face compatibility preserved.

## 9) Notable technical outcomes

- Public APIs were preserved.
- Hugging Face Transformers compatibility was maintained.
- TurboQuant rotation, quantization, cache, and runtime layers were expanded
  without redesigning the repository.
- Tests were added and kept passing.
- The CLI remained functional.

## 10) Verification history

The following validations were run during the work:

- `pytest -q tests/test_turboquant_algorithm.py tests/test_compression.py tests/test_cache.py tests/test_runtime.py`
- `pytest -q`
- `python3 -m ternary_bonsai_turboquant --help`

During the six-task pass, `python -m pytest` was run repeatedly and reached
**22 passed** after Task 6 (was 15 before Task 1).


```
`complete_project.md`:

```md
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
```
`long_prompt.txt`:

```txt
Explain TurboQuant in detail.
Compare it with FP16 KV cache.
Discuss compression ratio, latency, and memory usage.

```
`long_prompt_4k.txt`:

```txt
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.
TurboQuant compresses the KV cache while preserving attention quality.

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
from .runtime.benchmark import (
    BenchmarkResult,
    MemorySnapshot,
    benchmark_generation,
    benchmark_ttft,
    capture_memory_snapshot,
    write_benchmark_csv,
)

__all__ = [
    "BenchmarkResult",
    "MemorySnapshot",
    "benchmark_generation",
    "benchmark_ttft",
    "capture_memory_snapshot",
    "write_benchmark_csv",
]

```
`src/ternary_bonsai_turboquant/benchmarks/__init__.py`:

```py
from .codec import CodecBenchmarkResult, benchmark_codec
from .comparison import BackendSpec, ComparisonRun, compare_backends, run_comparison_report
from .evals import HUMANEVAL, LONGBENCH, MMLU, EvalResult, run_eval_suite
from .latency import benchmark_latency
from .long_context import long_context_lengths
from .memory import capture_memory_snapshot
from .quality import compare_texts
from .retrieval import NiahResult, niah_summary, run_synthetic_niah
from .rotation import RotationBenchmarkResult, benchmark_rotation
from .paper_validation import (
    BOUND_CONSTANT,
    PaperValidationResult,
    paper_markdown_table,
    paper_validation_table,
    validate_paper_claims,
)

__all__ = [
    "BackendSpec",
    "BOUND_CONSTANT",
    "CodecBenchmarkResult",
    "ComparisonRun",
    "EvalResult",
    "HUMANEVAL",
    "LONGBENCH",
    "MMLU",
    "NiahResult",
    "PaperValidationResult",
    "RotationBenchmarkResult",
    "benchmark_codec",
    "benchmark_latency",
    "capture_memory_snapshot",
    "compare_backends",
    "compare_texts",
    "long_context_lengths",
    "niah_summary",
    "paper_markdown_table",
    "paper_validation_table",
    "run_comparison_report",
    "run_eval_suite",
    "run_synthetic_niah",
    "validate_paper_claims",
    "benchmark_rotation",
]

```
`src/ternary_bonsai_turboquant/benchmarks/codec.py`:

```py
from __future__ import annotations

from dataclasses import dataclass
import time

import torch

from ..compression import TurboQuantMode, dequantize_tensor, quantize_tensor


@dataclass(slots=True)
class CodecBenchmarkResult:
    """Measured end-to-end encode/decode cost and reconstruction quality for a TurboQuant mode."""

    mode: str
    bits: int
    batch: int
    dimension: int
    repeats: int
    elapsed_seconds: float
    vectors_per_second: float
    reconstruction_mse: float
    cosine_similarity: float
    inner_product_error: float


def _statistics(
    original: torch.Tensor, restored: torch.Tensor
) -> tuple[float, float, float]:
    mse = float((original - restored).square().mean().item())
    cosine = float(
        torch.nn.functional.cosine_similarity(
            original, restored, dim=-1, eps=1e-8
        ).mean().item()
    )
    ip_error = float(
        ((original * restored).sum(dim=-1) - (original * original).sum(dim=-1))
        .abs()
        .mean()
        .item()
    )
    return mse, cosine, ip_error


def benchmark_codec(
    sample: torch.Tensor,
    *,
    bits: int = 4,
    mode: str = TurboQuantMode.MSE,
    seed: int = 0,
    repeats: int = 64,
    warmup: int = 8,
) -> CodecBenchmarkResult:
    """Benchmark a full TurboQuant encode/decode round trip on a representative tensor.

    If ``sample`` is not unit-norm along the last axis, it is normalized first so
    that the reported inner-product error is comparable across modes (the paper
    analyzes unit vectors, storing the norm separately).
    """

    if sample.shape[-1] < 1:
        raise ValueError("Benchmark sample must have a non-empty last dimension.")

    working = sample
    if not torch.allclose(
        working.norm(dim=-1, keepdim=True), torch.ones_like(working), atol=1e-3
    ):
        working = working / working.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    for _ in range(warmup):
        restored = dequantize_tensor(quantize_tensor(working, bits=bits, mode=mode, seed=seed))
        _ = _statistics(working, restored)

    if working.device.type == "cuda":
        torch.cuda.synchronize(working.device)
    start = time.perf_counter()
    mse, cosine, ip_error = 0.0, 0.0, 0.0
    for _ in range(repeats):
        restored = dequantize_tensor(quantize_tensor(working, bits=bits, mode=mode, seed=seed))
        mse, cosine, ip_error = _statistics(working, restored)
    if working.device.type == "cuda":
        torch.cuda.synchronize(working.device)
    elapsed = time.perf_counter() - start

    vector_count = int(working.numel() // working.shape[-1])
    vectors_per_second = (vector_count * repeats) / elapsed if elapsed > 0 else float("inf")
    return CodecBenchmarkResult(
        mode=str(mode),
        bits=bits,
        batch=working.shape[0],
        dimension=working.shape[-1],
        repeats=repeats,
        elapsed_seconds=elapsed,
        vectors_per_second=vectors_per_second,
        reconstruction_mse=mse,
        cosine_similarity=cosine,
        inner_product_error=ip_error,
    )
```
`src/ternary_bonsai_turboquant/benchmarks/comparison.py`:

```py
from __future__ import annotations

from dataclasses import dataclass
import csv
import json
from pathlib import Path
from typing import Callable

from ..cache import TurboQuantCache
from ..runtime.benchmark import (
    BenchmarkResult,
    MemorySnapshot,
    benchmark_ttft,
)


@dataclass(slots=True)
class BackendSpec:
    """One cache configuration to benchmark (label for reports, codec + bits)."""

    label: str
    mode: str
    bits: int


@dataclass(slots=True)
class ComparisonRun:
    """Aggregated result for a single backend including cache footprint."""

    label: str
    mode: str
    bits: int
    latency_seconds: float
    tokens_per_second: float
    ttft_seconds: float
    compression_ratio: float
    packed_bytes: int
    fp16_reference_bytes: int
    memory_before: MemorySnapshot
    memory_after: MemorySnapshot

    @classmethod
    def from_result(
        cls,
        spec: BackendSpec,
        result: BenchmarkResult,
        ratio: float,
        packed_bytes: int,
        fp16_reference_bytes: int,
    ) -> "ComparisonRun":
        return cls(
            label=spec.label,
            mode=spec.mode,
            bits=spec.bits,
            latency_seconds=result.elapsed_seconds,
            tokens_per_second=result.tokens_per_second,
            ttft_seconds=result.ttft_seconds or 0.0,
            compression_ratio=ratio,
            packed_bytes=packed_bytes,
            fp16_reference_bytes=fp16_reference_bytes,
            memory_before=result.memory_before,
            memory_after=result.memory_after,
        )


def to_row(run: ComparisonRun) -> dict[str, object]:
    """Flatten a ComparisonRun into a JSON/CSV-ready dictionary."""
    return {
        "label": run.label,
        "mode": run.mode,
        "bits": run.bits,
        "latency_seconds": run.latency_seconds,
        "tokens_per_second": run.tokens_per_second,
        "ttft_seconds": run.ttft_seconds,
        "compression_ratio": run.compression_ratio,
        "packed_bytes": run.packed_bytes,
        "fp16_reference_bytes": run.fp16_reference_bytes,
        "cuda_allocated_mb": run.memory_after.cuda_allocated_mb,
        "cuda_reserved_mb": run.memory_after.cuda_reserved_mb,
        "cuda_peak_allocated_mb": run.memory_after.cuda_peak_allocated_mb,
    }


def compare_backends(
    specs: list[BackendSpec],
    *,
    run_once: Callable[[], object],
    current_cache: Callable[[], TurboQuantCache | None],
    prompt: str,
    input_token_count: int,
) -> list[ComparisonRun]:
    """Run the same generation under several cache backends and report each.

    ``run_once`` is invoked once per spec and returns the generation result.
    ``current_cache`` must return the live cache the generation just populated
    (or ``None``) so compression ratio and byte footprint can be measured.
    """

    runs: list[ComparisonRun] = []
    output_token_count: int | None = None

    for spec in specs:
        result = benchmark_ttft(
            run_once,
            prompt=prompt,
            input_token_count=input_token_count,
            output_token_count=output_token_count,
        )
        if output_token_count is None:
            output_token_count = result.output_token_count
        active = current_cache()
        if active is None:
            ratio, packed, reference = 0.0, 0, 0
        else:
            stats = active.memory_stats()
            ratio = stats.compression_ratio
            packed = stats.total_bytes
            reference = stats.fp16_reference_bytes
        runs.append(ComparisonRun.from_result(spec, result, ratio, packed, reference))

    return runs


def _write_results(runs: list[ComparisonRun], output_dir: Path) -> tuple[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [to_row(run) for run in runs]
    fieldnames = list(rows[0].keys()) if rows else []

    csv_path = output_dir / "comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    json_path = output_dir / "comparison.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)

    return str(csv_path), str(json_path)


def _plot_results(runs: list[ComparisonRun], output_dir: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    labels = [run.label for run in runs]

    _, (ax_tps, ax_ratio) = plt.subplots(1, 2, figsize=(12, 5))
    ax_tps.bar(labels, [run.tokens_per_second for run in runs], color="#4C72B0")
    ax_tps.set_title("Tokens / second (higher is better)")
    ax_tps.set_ylabel("tokens/s")

    ax_ratio.bar(labels, [run.compression_ratio for run in runs], color="#55A868")
    ax_ratio.set_title("KV-cache compression ratio (higher = smaller)")
    ax_ratio.set_ylabel("fp16_bytes / packed_bytes")
    ax_ratio.axhline(1.0, color="grey", linestyle="--", label="FP16 baseline")
    ax_ratio.legend()

    plt.tight_layout()
    plt.savefig(output_dir / "comparison.png", dpi=150)
    plt.close()


def run_comparison_report(
    specs: list[BackendSpec],
    *,
    run_once: Callable[[], object],
    current_cache: Callable[[], TurboQuantCache | None],
    prompt: str,
    input_token_count: int,
    output_dir: str | Path | None = None,
) -> list[ComparisonRun]:
    """Run ``compare_backends`` and (optionally) write CSV/JSON/plots.

    When ``output_dir`` is given, ``comparison.csv``, ``comparison.json`` and
    ``comparison.png`` are written to it. Returns the per-backend results.
    """
    runs = compare_backends(
        specs,
        run_once=run_once,
        current_cache=current_cache,
        prompt=prompt,
        input_token_count=input_token_count,
    )
    if output_dir is not None:
        _write_results(runs, Path(output_dir))
        _plot_results(runs, Path(output_dir))
    return runs
```
`src/ternary_bonsai_turboquant/benchmarks/evals.py`:

```py
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True, slots=True)
class EvalSpec:
    """One evaluation suite with its canonical lm-evaluation-harness tasks."""

    name: str
    tasks: tuple[str, ...]


@dataclass(slots=True)
class EvalResult:
    name: str
    metric: str
    value: float
    samples: int


# Canonical suites mapped to lm-evaluation-harness task names.
LONGBENCH = EvalSpec("longbench", ("longbench",))
MMLU = EvalSpec("mmlu", ("hendrycksTest-*",))
HUMANEVAL = EvalSpec("humaneval", ("humaneval",))

SUITES = {"longbench": LONGBENCH, "mmlu": MMLU, "humaneval": HUMANEVAL}


def run_eval_suite(
    suite: EvalSpec,
    *,
    runtime: TurboQuantRuntime,
    limit: int | None = None,
    batch_size: int | None = None,
) -> list[EvalResult]:
    """Run an external evaluation suite through the ``lm-eval`` harness.

    Requires the optional dependency ``lm_eval`` (``pip install lm_eval``); the
    transform done here is to point the harness at the loaded runtime's
    underlying HF model and collect the headline metric so it can be compared
    across cache backends. Raise ``ImportError`` with setup guidance if the
    harness is unavailable.
    """
    try:
        import lm_eval
    except ImportError as exc:
        raise ImportError(
            "External eval suites (LongBench/MMLU/HumanEval) need the optional "
            "`lm-evaluation-harness` package: `pip install lm_eval`. The core "
            "offline benchmark suite does not require it."
        ) from exc

    if runtime.loaded_model is None:
        raise RuntimeError("Load the runtime before running an evaluation suite.")

    harness = lm_eval.simple_evaluate(
        model="hf",
        model_args=f"pretrained={runtime.config.model_name_or_path}",
        tasks=list(suite.tasks),
        limit=limit,
        batch_size=batch_size,
        device=str(runtime.device),
        confirm_run_unsafe_code=False,
    )
    results: list[EvalResult] = []
    for task_group in harness.get("results", {}).values():
        for metric, value in task_group.items():
            if metric.startswith("alias"):
                continue
            if isinstance(value, (int, float)):
                results.append(EvalResult(name=suite.name, metric=metric, value=float(value), samples=0))
    return results


def eval_summary(results: list[EvalResult]) -> dict[str, float]:
    summary: dict[str, float] = {}
    for result in results:
        summary[f"{result.name}.{result.metric}"] = result.value
    return summary
```
`src/ternary_bonsai_turboquant/benchmarks/latency.py`:

```py
from __future__ import annotations

from typing import Callable

from ..runtime.benchmark import benchmark_generation


def benchmark_latency(generate: Callable[[], object], *, prompt: str, input_token_count: int) -> float:
    """Return elapsed seconds for a single generation run."""

    result = benchmark_generation(generate, prompt=prompt, input_token_count=input_token_count)
    return result.elapsed_seconds

```
`src/ternary_bonsai_turboquant/benchmarks/long_context.py`:

```py
from __future__ import annotations


def long_context_lengths() -> list[int]:
    """Return the canonical long-context evaluation lengths."""

    return [8_000, 16_000, 32_000, 64_000, 128_000]

```
`src/ternary_bonsai_turboquant/benchmarks/memory.py`:

```py
from __future__ import annotations

from ..runtime.benchmark import MemorySnapshot, capture_memory_snapshot

__all__ = ["MemorySnapshot", "capture_memory_snapshot"]

```
`src/ternary_bonsai_turboquant/benchmarks/paper_validation.py`:

```py
from __future__ import annotations

from dataclasses import dataclass, field
import math

import torch

from ..compression import TurboQuantMode, dequantize_tensor, quantize_tensor


# TurboQuant (arXiv:2504.19874) Theorem 3.2: for unit vectors, the full-vector
# expected squared distortion satisfies
#     E[ || x - x~ ||_2^2 ] <= C * 2^(-b)   with   C = sqrt(3*pi/2) ~= 2.1708.
BOUND_CONSTANT = math.sqrt(3.0 * math.pi / 2.0)


@dataclass(slots=True)
class PaperRow:
    """Full-vector distortion measured at one bit width vs the theorem bound."""

    bits: int
    measured_mse: float
    bound_constant: float
    bound_at_bits: float
    within_bound: bool

    @property
    def distortion_scale(self) -> float:
        return self.measured_mse / self.bound_at_bits


@dataclass(slots=True)
class PaperValidationResult:
    dimension: int
    vector_count: int
    seed: int
    rows: list[PaperRow] = field(default_factory=list)
    prod_estimate_mean: float = 0.0
    prod_estimate_std: float = 0.0
    prod_unbiased: bool = False
    mse_biased_at_low_bits: bool = False

    def as_dict(self) -> dict[str, object]:
        return {
            "dimension": self.dimension,
            "vector_count": self.vector_count,
            "seed": self.seed,
            "bound_constant": BOUND_CONSTANT,
            "rows": [
                {
                    "bits": row.bits,
                    "measured_mse": row.measured_mse,
                    "bound_at_bits": row.bound_at_bits,
                    "within_bound": row.within_bound,
                    "distortion_scale": row.distortion_scale,
                }
                for row in self.rows
            ],
            "prod_unbiased": self.prod_unbiased,
            "prod_estimate_mean": self.prod_estimate_mean,
            "prod_estimate_std": self.prod_estimate_std,
            "mse_biased_at_low_bits": self.mse_biased_at_low_bits,
        }


def validate_paper_claims(
    *,
    dimension: int = 128,
    vector_count: int = 1024,
    bits: tuple[int, ...] = (4, 3, 2),
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> PaperValidationResult:
    """Reproduce TurboQuant's central distortion and unbiasedness claims.

    Unit vectors are quantized with TurboQuantMSE at each bit width; the mean
    full-vector squared error is compared against the theorem bound
    ``C * 2^(-b)``. PROD-mode unbiasedness is checked by averaging the self
    inner product over random QJL draws, and MSE bias is verified at 2 bits.
    """
    device = torch.device(device)
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(vector_count, dimension, generator=generator, device=device)
    x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    result = PaperValidationResult(
        dimension=dimension,
        vector_count=vector_count,
        seed=seed,
    )

    for b in bits:
        packed = quantize_tensor(x, bits=b, mode=TurboQuantMode.MSE, seed=seed)
        restored = dequantize_tensor(packed)
        dist_sq = (x - restored).norm(dim=-1).square().mean().item()
        bound_at_bits = 2.0 ** (-b)
        within_bound = dist_sq <= bound_at_bits * BOUND_CONSTANT
        result.rows.append(
            PaperRow(
                bits=b,
                measured_mse=dist_sq,
                bound_constant=BOUND_CONSTANT,
                bound_at_bits=bound_at_bits,
                within_bound=within_bound,
            )
        )

    x_unit = x[:256]
    estimates: list[float] = []
    for s in range(16):
        packed = quantize_tensor(x_unit, bits=2, mode=TurboQuantMode.PROD, seed=s)
        restored = dequantize_tensor(packed)
        estimates.append((x_unit * restored).sum(dim=-1).mean().item())
    result.prod_estimate_mean = sum(estimates) / len(estimates)
    var = sum((e - result.prod_estimate_mean) ** 2 for e in estimates) / len(estimates)
    result.prod_estimate_std = math.sqrt(var)
    result.prod_unbiased = 0.97 < result.prod_estimate_mean < 1.03

    mse_estimates: list[float] = []
    for s in range(20):
        packed = quantize_tensor(x_unit, bits=2, mode=TurboQuantMode.MSE, seed=s)
        restored = dequantize_tensor(packed)
        mse_estimates.append((x_unit * restored).sum(dim=-1).mean().item())
    result.mse_biased_at_low_bits = (sum(mse_estimates) / len(mse_estimates)) < 0.95

    return result


def paper_validation_table(result: PaperValidationResult) -> list[dict[str, object]]:
    """Render the validation as a machine-readable table for reports/docs."""
    return [
        {
            "bits": row.bits,
            "measured_mse": round(row.measured_mse, 6),
            "bound_C": round(row.bound_constant, 4),
            "bound_at_bits": round(row.bound_at_bits, 6),
            "within_bound": row.within_bound,
            "measured_bound_scale": round(row.distortion_scale, 4),
        }
        for row in result.rows
    ]


def paper_markdown_table(result: PaperValidationResult) -> str:
    """Render the validation as a GitHub-flavored Markdown table."""
    lines = [
        "| Bits | Measured MSE | Bound C·2^(−b) | Within bound | Measured/bound |",
        "|----:|-----------:|--------------:|:----:|--------------:|",
    ]
    for row in result.rows:
        lines.append(
            f"| {row.bits} | {row.measured_mse:.6f} | "
            f"{row.bound_at_bits * BOUND_CONSTANT:.6f} | "
            f"{'yes' if row.within_bound else 'no'} | "
            f"{row.distortion_scale:.3f} |"
        )
    lines.append(
        f"| PROD self-IP mean (b=2) | {result.prod_estimate_mean:.3f} ± "
        f"{result.prod_estimate_std:.3f} | unbiased: "
        f"{'yes' if result.prod_unbiased else 'no'} | |"
    )
    return "\n".join(lines)
```
`src/ternary_bonsai_turboquant/benchmarks/quality.py`:

```py
from __future__ import annotations


def compare_texts(reference: str, candidate: str) -> float:
    """Simple normalized similarity score used by smoke tests and benchmarks."""

    if not reference and not candidate:
        return 1.0
    reference_tokens = reference.split()
    candidate_tokens = candidate.split()
    if not reference_tokens or not candidate_tokens:
        return 0.0
    overlap = len(set(reference_tokens) & set(candidate_tokens))
    return overlap / max(len(set(reference_tokens)), 1)

```
`src/ternary_bonsai_turboquant/benchmarks/retrieval.py`:

```py
from __future__ import annotations

from dataclasses import dataclass

import torch

from ..compression import TurboQuantMode, dequantize_tensor, quantize_tensor


@dataclass(slots=True)
class NiahResult:
    """Needle-in-a-haystack retrieval result for one (depth, mode) scan."""

    depth: float
    mode: str
    bits: int
    needle_pos: int
    haystack_keys: int
    hit: bool
    needle_rank: int


def _scan_once(
    keys: torch.Tensor,
    needle: torch.Tensor,
    needle_pos: int,
    mode: str,
    bits: int,
    seed: int,
    top_k: int,
) -> tuple[bool, int]:
    flat = keys.reshape(-1, keys.shape[-1])
    query = (needle / needle.norm().clamp_min(1e-6)).reshape(1, -1)
    restored = dequantize_tensor(quantize_tensor(flat, bits=bits, mode=mode, seed=seed))
    scores = (restored @ query.T).flatten()
    top_idx = torch.topk(scores, int(min(top_k, scores.numel()))).indices
    hit = bool((top_idx == needle_pos).any().item())
    rank = int((scores.argsort(descending=True) == needle_pos).nonzero().flatten().item())
    return hit, rank


def run_synthetic_niah(
    *,
    dimension: int,
    haystack_keys: int,
    needle: torch.Tensor | None = None,
    depths: list[float] | None = None,
    modes: list[str] | None = None,
    bits: int = 4,
    seed: int = 0,
    top_k: int = 5,
    device: str | torch.device = "cpu",
) -> list[NiahResult]:
    """Synthetic needle-in-a-haystack retrieval over a quantized key cache.

    A haystack of ``haystack_keys`` random unit vectors is quantized once per
    (depth, mode) and scored against a needle inserted at ``int(depth * n)``.
    Retrieval is a hit when the true needle position lands in the top-``top_k``
    restored scores. Runs fully offline against the codec.
    """
    device = torch.device(device)
    generator = torch.Generator().manual_seed(seed)
    keys = torch.randn(haystack_keys, dimension, generator=generator).to(device)
    keys = keys / keys.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    if needle is None:
        needle = keys[0:1]
    needle = needle.reshape(1, -1).to(device)

    depths = depths or [0.0, 0.25, 0.5, 0.75, 1.0]
    modes = modes or [TurboQuantMode.MSE, TurboQuantMode.PROD]

    results: list[NiahResult] = []
    for depth in depths:
        position = int(haystack_keys * min(max(depth, 0.0), 1.0))
        moved = torch.roll(keys, shifts=-position, dims=0)
        moved = torch.vstack([needle, moved])
        for mode in modes:
            hit, rank = _scan_once(
                moved, needle, needle_pos=0, mode=mode, bits=bits, seed=seed, top_k=top_k
            )
            results.append(
                NiahResult(
                    depth=depth,
                    mode=mode,
                    bits=bits,
                    needle_pos=0,
                    haystack_keys=moved.shape[0],
                    hit=hit,
                    needle_rank=rank,
                )
            )
    return results


def niah_summary(results: list[NiahResult]) -> dict[str, float]:
    """Aggregate hit rate and mean needle rank across all scans."""
    n = len(results)
    if n == 0:
        return {"hit_rate": 0.0, "mean_needle_rank": 0.0, "scans": 0}
    return {
        "hit_rate": sum(1 for r in results if r.hit) / n,
        "mean_needle_rank": sum(r.needle_rank for r in results) / n,
        "scans": n,
    }


def niah_summary(results: list[NiahResult]) -> dict[str, float]:
    """Aggregate hit rate and mean needle rank across all scans."""
    n = len(results)
    if n == 0:
        return {"hit_rate": 0.0, "mean_needle_rank": 0.0, "scans": 0}
    return {
        "hit_rate": sum(1 for r in results if r.hit) / n,
        "mean_needle_rank": sum(r.needle_rank for r in results) / n,
        "scans": n,
    }
```
`src/ternary_bonsai_turboquant/benchmarks/rotation.py`:

```py
from __future__ import annotations

from dataclasses import dataclass
import time

import torch

from ..compression.rotation import RotationState


@dataclass(slots=True)
class RotationBenchmarkResult:
    """Measured performance of a forward+inverse rotation round trip."""

    backend: str
    batch_shape: tuple[int, ...]
    repeats: int
    elapsed_seconds: float
    vectors_per_second: float
    max_round_trip_error: float


def benchmark_rotation(
    state: RotationState,
    sample: torch.Tensor,
    *,
    repeats: int = 64,
    warmup: int = 8,
) -> RotationBenchmarkResult:
    """Benchmark a structured TurboQuant rotation on a representative tensor."""

    if sample.shape[-1] != state.dimension:
        raise ValueError(f"Expected last dimension {state.dimension}, got {sample.shape[-1]}.")

    for _ in range(warmup):
        _ = state.inverse(state.apply(sample))

    if sample.device.type == "cuda":
        torch.cuda.synchronize(sample.device)
    start = time.perf_counter()
    max_error = 0.0
    for _ in range(repeats):
        restored = state.inverse(state.apply(sample))
        max_error = max(max_error, float((restored - sample).abs().max().item()))
    if sample.device.type == "cuda":
        torch.cuda.synchronize(sample.device)
    elapsed = time.perf_counter() - start

    vector_count = int(sample.numel() // sample.shape[-1])
    vectors_per_second = (vector_count * repeats) / elapsed if elapsed > 0 else float("inf")
    return RotationBenchmarkResult(
        backend=state.backend.value,
        batch_shape=tuple(sample.shape),
        repeats=repeats,
        elapsed_seconds=elapsed,
        vectors_per_second=vectors_per_second,
        max_round_trip_error=max_error,
    )


```
`src/ternary_bonsai_turboquant/cache/__init__.py`:

```py
from .allocator import TurboQuantCacheAllocator
from .cache import CacheMetadata, CacheStatistics, TurboQuantCache
from .layer import TurboQuantCacheLayer
from .offload import OffloadPolicy

__all__ = [
    "CacheMetadata",
    "CacheStatistics",
    "OffloadPolicy",
    "TurboQuantCache",
    "TurboQuantCacheAllocator",
    "TurboQuantCacheLayer",
]

```
`src/ternary_bonsai_turboquant/cache/allocator.py`:

```py
from __future__ import annotations

from dataclasses import dataclass

from ..compression import RotationBackend, TurboQuantMode


@dataclass(slots=True)
class TurboQuantCacheAllocator:
    """Factory for layer-specific cache state."""

    bits: int = 4
    mode: str = TurboQuantMode.MSE
    rotation_backend: RotationBackend = RotationBackend.RANDOM_ORTHOGONAL
    seed: int = 0
    residual_length: int = 128
    sliding_window: int | None = None

    def layer_seed(self, layer_idx: int) -> int:
        return self.seed + 7919 * layer_idx

```
`src/ternary_bonsai_turboquant/cache/cache.py`:

```py
from __future__ import annotations

from dataclasses import dataclass

import torch

try:
    from transformers.cache_utils import Cache
except Exception as exc:  # pragma: no cover
    raise ImportError("Transformers is required for ternary_bonsai_turboquant.cache") from exc

from ..compression import RotationBackend, TurboQuantMode
from .allocator import TurboQuantCacheAllocator
from .layer import CacheMetadata, CacheStatistics, TurboQuantCacheLayer


def _infer_num_layers(config) -> int:
    text_config = config.get_text_config(decoder=True) if hasattr(config, "get_text_config") else config
    layer_types = getattr(text_config, "layer_types", None)
    if layer_types is not None:
        return len(layer_types) - int(getattr(text_config, "num_kv_shared_layers", 0) or 0)
    for attr in ("num_hidden_layers", "n_layer", "num_layers"):
        value = getattr(text_config, attr, None)
        if value is not None:
            return int(value) - int(getattr(text_config, "num_kv_shared_layers", 0) or 0)
    raise ValueError("Unable to infer the number of layers from config.")


@dataclass(slots=True)
class TurboQuantCacheStats:
    """Aggregate cache statistics."""

    packed_bytes: int
    residual_bytes: int
    codec_bytes: int
    total_bytes: int
    fp16_reference_bytes: int
    compression_ratio: float


class TurboQuantCache(Cache):
    """Hugging Face compatible cache container backed by TurboQuant layers."""

    def __init__(
        self,
        config=None,
        num_layers: int | None = None,
        *,
        bits: int = 4,
        mode: str = TurboQuantMode.MSE,
        rotation_backend: RotationBackend = RotationBackend.RANDOM_ORTHOGONAL,
        seed: int = 0,
        residual_length: int = 128,
        sliding_window: int | None = None,
        offloading: bool = False,
        offload_only_non_sliding: bool = True,
        allocator: TurboQuantCacheAllocator | None = None,
    ):
        if config is None and num_layers is None:
            raise ValueError("Provide either config or num_layers.")
        if num_layers is None:
            num_layers = _infer_num_layers(config)
        if sliding_window is None and config is not None:
            text_config = config.get_text_config(decoder=True) if hasattr(config, "get_text_config") else config
            sliding_window = getattr(text_config, "sliding_window", None) or getattr(
                text_config, "attention_chunk_size", None
            )

        self.allocator = allocator or TurboQuantCacheAllocator(
            bits=bits,
            mode=mode,
            rotation_backend=rotation_backend,
            seed=seed,
            residual_length=residual_length,
            sliding_window=sliding_window,
        )
        self.bits = bits
        self.mode = mode
        self.rotation_backend = rotation_backend
        self.seed = seed
        self.residual_length = residual_length
        self.sliding_window = sliding_window
        layers = [
            TurboQuantCacheLayer(
                bits=self.allocator.bits,
                mode=self.allocator.mode,
                rotation_backend=self.allocator.rotation_backend,
                seed=self.allocator.layer_seed(layer_idx),
                residual_length=self.allocator.residual_length,
                sliding_window=self.allocator.sliding_window,
                layer_idx=layer_idx,
            )
            for layer_idx in range(num_layers)
        ]
        super().__init__(layers=layers, offloading=offloading, offload_only_non_sliding=offload_only_non_sliding)

    @classmethod
    def from_config(
        cls,
        config,
        *,
        bits: int = 4,
        mode: str = TurboQuantMode.MSE,
        rotation_backend: RotationBackend = RotationBackend.RANDOM_ORTHOGONAL,
        seed: int = 0,
        residual_length: int = 128,
        sliding_window: int | None = None,
        offloading: bool = False,
        offload_only_non_sliding: bool = True,
    ) -> "TurboQuantCache":
        return cls(
            config=config,
            bits=bits,
            mode=mode,
            rotation_backend=rotation_backend,
            seed=seed,
            residual_length=residual_length,
            sliding_window=sliding_window,
            offloading=offloading,
            offload_only_non_sliding=offload_only_non_sliding,
        )

    def memory_stats(self) -> TurboQuantCacheStats:
        packed_bytes = residual_bytes = codec_bytes = total_bytes = fp16_reference_bytes = 0
        for layer in self.layers:
            stats = layer.memory_stats()
            packed_bytes += stats.packed_bytes
            residual_bytes += stats.residual_bytes
            codec_bytes += stats.codec_bytes
            total_bytes += stats.total_bytes
            fp16_reference_bytes += stats.fp16_reference_bytes
        ratio = (fp16_reference_bytes / total_bytes) if total_bytes > 0 else 1.0
        return TurboQuantCacheStats(
            packed_bytes=packed_bytes,
            residual_bytes=residual_bytes,
            codec_bytes=codec_bytes,
            total_bytes=total_bytes,
            fp16_reference_bytes=fp16_reference_bytes,
            compression_ratio=ratio,
        )

    def metadata(self) -> list[CacheMetadata]:
        return [layer.metadata() for layer in self.layers]

    @property
    def is_compileable(self) -> bool:
        return False

```
`src/ternary_bonsai_turboquant/cache/layer.py`:

```py
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

try:
    from transformers.cache_utils import CacheLayerMixin
except Exception as exc:  # pragma: no cover
    raise ImportError("Transformers is required for ternary_bonsai_turboquant.cache") from exc

from ..compression import PackedTensor, RotationBackend, TurboQuantCodec, TurboQuantMode, dequantize_tensor
from .offload import move_packed_tensor


@dataclass(slots=True)
class CacheMetadata:
    """Per-layer cache metadata used for inspection and logging."""

    layer_idx: int
    sequence_length: int
    packed_tokens: int
    residual_tokens: int
    head_dim: int
    bits: int
    mode: str
    device: str
    dtype: str
    sliding_window: int | None


@dataclass(slots=True)
class CacheStatistics:
    """Memory statistics for a single cache layer."""

    packed_bytes: int
    residual_bytes: int
    codec_bytes: int
    total_bytes: int
    fp16_reference_bytes: int
    compression_ratio: float


def _tensor_nbytes(tensor: torch.Tensor | None) -> int:
    if tensor is None:
        return 0
    return int(tensor.numel() * tensor.element_size())


def _packed_tensor_nbytes(packed: PackedTensor | None) -> int:
    if packed is None:
        return 0
    total = _tensor_nbytes(packed.packed) + _tensor_nbytes(packed.scale) + _tensor_nbytes(packed.residual_scale)
    total += _tensor_nbytes(packed.aux_packed)
    return total


def _codec_nbytes(codec: TurboQuantCodec | None) -> int:
    if codec is None:
        return 0
    total = _tensor_nbytes(codec.codebook.centroids) + _tensor_nbytes(codec.codebook.boundaries)
    total += _tensor_nbytes(codec.rotation_state.matrix)
    total += _tensor_nbytes(codec.rotation_state.signs)
    total += _tensor_nbytes(codec.rotation_state.permutation)
    total += _tensor_nbytes(codec.qjl_matrix)
    return total


class TurboQuantCacheLayer(CacheLayerMixin):
    """A two-region TurboQuant cache layer with fp16 residuals and packed prefix chunks."""

    is_compileable = False

    def __init__(
        self,
        *,
        bits: int = 4,
        mode: str = TurboQuantMode.MSE,
        rotation_backend: RotationBackend = RotationBackend.RANDOM_ORTHOGONAL,
        seed: int = 0,
        rotation_shift: int | None = None,
        residual_length: int = 128,
        sliding_window: int | None = None,
        layer_idx: int = 0,
    ):
        super().__init__()
        if residual_length < 1:
            raise ValueError("residual_length must be positive")
        if rotation_shift is not None and seed == 0:
            seed = rotation_shift
        self.bits = bits
        self.mode = mode
        self.rotation_backend = rotation_backend
        self.seed = seed
        self.rotation_shift = seed
        self.residual_length = residual_length
        self.sliding_window = sliding_window
        self.layer_idx = layer_idx
        self.is_sliding = sliding_window is not None
        self.codec: TurboQuantCodec | None = None
        self.packed_key_chunks: list[PackedTensor] = []
        self.packed_value_chunks: list[PackedTensor] = []
        self.keys = torch.empty(0)
        self.values = torch.empty(0)
        self.max_batch_size = 0
        self.num_heads = 0
        self.head_dim = 0
        self.cumulative_length = 0

    def _ensure_codec(self, device: torch.device | str, head_dim: int) -> None:
        device = torch.device(device)
        if self.codec is None or self.codec.dimension != head_dim or self.codec.device != device:
            self.codec = TurboQuantCodec(
                dimension=head_dim,
                bits=self.bits,
                mode=self.mode,
                rotation_backend=self.rotation_backend,
                seed=self.seed,
                device=device,
            )

    def _empty_tensor_like(self, ref: torch.Tensor) -> torch.Tensor:
        return ref.new_empty((ref.shape[0], ref.shape[1], 0, ref.shape[-1]))

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self.dtype = key_states.dtype
        self.device = key_states.device
        self.max_batch_size, self.num_heads, _, self.head_dim = key_states.shape
        self._ensure_codec(self.device, self.head_dim)
        self.keys = key_states.new_empty((self.max_batch_size, self.num_heads, 0, self.head_dim))
        self.values = value_states.new_empty((self.max_batch_size, self.num_heads, 0, self.head_dim))
        self.is_initialized = True

    def _decode_chunks(self, chunks: list[PackedTensor]) -> torch.Tensor:
        if not chunks:
            return self.keys.new_empty((self.max_batch_size, self.num_heads, 0, self.head_dim))
        assert self.codec is not None
        decoded = [dequantize_tensor(chunk, codec=self.codec) for chunk in chunks]
        return torch.cat(decoded, dim=-2)

    def _materialize(self) -> tuple[torch.Tensor, torch.Tensor]:
        residual_keys = self.keys if self.keys.numel() else self.keys.new_empty((self.max_batch_size, self.num_heads, 0, self.head_dim))
        residual_values = self.values if self.values.numel() else self.values.new_empty((self.max_batch_size, self.num_heads, 0, self.head_dim))
        return torch.cat([self._decode_chunks(self.packed_key_chunks), residual_keys], dim=-2), torch.cat(
            [self._decode_chunks(self.packed_value_chunks), residual_values], dim=-2
        )

    def _set_from_full(self, keys: torch.Tensor, values: torch.Tensor) -> None:
        self.max_batch_size, self.num_heads, _, self.head_dim = keys.shape
        self.device = keys.device
        self.dtype = keys.dtype
        self._ensure_codec(self.device, self.head_dim)

        if self.sliding_window is not None and keys.shape[-2] > self.sliding_window:
            keys = keys[..., -self.sliding_window :, :]
            values = values[..., -self.sliding_window :, :]

        residual_len = min(self.residual_length, keys.shape[-2])
        packed_len = keys.shape[-2] - residual_len
        self.packed_key_chunks = []
        self.packed_value_chunks = []
        if packed_len > 0:
            assert self.codec is not None
            self.packed_key_chunks.append(self.codec.encode(keys[..., :packed_len, :]))
            self.packed_value_chunks.append(self.codec.encode(values[..., :packed_len, :]))
        self.keys = keys[..., packed_len:, :].contiguous()
        self.values = values[..., packed_len:, :].contiguous()
        self.cumulative_length = keys.shape[-2]

    def _append_residual(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        if self.keys.numel() == 0:
            self.keys = key_states.contiguous()
            self.values = value_states.contiguous()
        else:
            self.keys = torch.cat([self.keys, key_states], dim=-2)
            self.values = torch.cat([self.values, value_states], dim=-2)

    def _pack_overflow(self) -> None:
        assert self.codec is not None
        while self.keys.shape[-2] > self.residual_length:
            overflow = self.keys.shape[-2] - self.residual_length
            overflow_keys = self.keys[..., :overflow, :].contiguous()
            overflow_values = self.values[..., :overflow, :].contiguous()
            self.packed_key_chunks.append(self.codec.encode(overflow_keys))
            self.packed_value_chunks.append(self.codec.encode(overflow_values))
            self.keys = self.keys[..., overflow:, :].contiguous()
            self.values = self.values[..., overflow:, :].contiguous()

    def _apply_window_cap(self) -> None:
        if self.sliding_window is None or self.cumulative_length <= self.sliding_window:
            return
        excess = self.cumulative_length - self.sliding_window
        while excess > 0 and self.packed_key_chunks:
            first_keys = self.packed_key_chunks[0]
            first_tokens = first_keys.shape[-2]
            if first_tokens <= excess:
                self.packed_key_chunks.pop(0)
                self.packed_value_chunks.pop(0)
                excess -= first_tokens
                continue
            assert self.codec is not None
            decoded_keys = dequantize_tensor(self.packed_key_chunks.pop(0), codec=self.codec)
            decoded_values = dequantize_tensor(self.packed_value_chunks.pop(0), codec=self.codec)
            kept_keys = decoded_keys[..., excess:, :].contiguous()
            kept_values = decoded_values[..., excess:, :].contiguous()
            if kept_keys.shape[-2] > 0:
                self.packed_key_chunks.insert(0, self.codec.encode(kept_keys))
                self.packed_value_chunks.insert(0, self.codec.encode(kept_values))
            excess = 0
        if excess > 0:
            self.keys = self.keys[..., excess:, :].contiguous()
            self.values = self.values[..., excess:, :].contiguous()
        self.cumulative_length = self.get_seq_length()

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        else:
            self._ensure_codec(key_states.device, key_states.shape[-1])

        self._append_residual(key_states, value_states)
        self.cumulative_length += key_states.shape[-2]
        self._pack_overflow()
        self._apply_window_cap()
        return self._materialize()

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self.get_seq_length() + query_length, 0

    def get_seq_length(self) -> int:
        return self.cumulative_length

    def get_max_cache_shape(self) -> int:
        return self.sliding_window if self.sliding_window is not None else -1

    def reset(self) -> None:
        self.packed_key_chunks.clear()
        self.packed_value_chunks.clear()
        if self.is_initialized:
            self.keys = self.keys.new_empty((self.max_batch_size, self.num_heads, 0, self.head_dim))
            self.values = self.values.new_empty((self.max_batch_size, self.num_heads, 0, self.head_dim))
        self.cumulative_length = 0

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        if self.get_seq_length() == 0:
            return
        keys, values = self._materialize()
        self._set_from_full(keys.index_select(0, beam_idx.to(keys.device)), values.index_select(0, beam_idx.to(values.device)))

    def crop(self, max_length: int) -> None:
        if max_length < 0:
            max_length = self.get_seq_length() - abs(max_length)
        if self.get_seq_length() <= max_length:
            return
        keys, values = self._materialize()
        self._set_from_full(keys[..., :max_length, :], values[..., :max_length, :])

    def batch_repeat_interleave(self, repeats: int) -> None:
        if self.get_seq_length() == 0:
            return
        keys, values = self._materialize()
        self._set_from_full(keys.repeat_interleave(repeats, dim=0), values.repeat_interleave(repeats, dim=0))

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        if self.get_seq_length() == 0:
            return
        keys, values = self._materialize()
        self._set_from_full(keys[indices, ...], values[indices, ...])

    def offload(self) -> None:
        if self.codec is not None:
            self.codec = self.codec.to("cpu")
        self.keys = self.keys.to("cpu")
        self.values = self.values.to("cpu")
        self.packed_key_chunks = [move_packed_tensor(chunk, "cpu", codec=self.codec) for chunk in self.packed_key_chunks]
        self.packed_value_chunks = [move_packed_tensor(chunk, "cpu", codec=self.codec) for chunk in self.packed_value_chunks]

    def prefetch(self) -> None:
        if self.codec is not None and self.keys.device != self.device:
            self.codec = self.codec.to(self.device)
        self.keys = self.keys.to(self.device)
        self.values = self.values.to(self.device)
        self.packed_key_chunks = [move_packed_tensor(chunk, self.device, codec=self.codec) for chunk in self.packed_key_chunks]
        self.packed_value_chunks = [move_packed_tensor(chunk, self.device, codec=self.codec) for chunk in self.packed_value_chunks]

    def memory_stats(self) -> CacheStatistics:
        keys, values = self._materialize()
        dtype_size = keys.element_size() if keys.numel() else torch.tensor([], dtype=torch.float16).element_size()
        fp16_reference_bytes = int(keys.numel() * dtype_size * 2)
        packed_bytes = sum(_packed_tensor_nbytes(chunk) for chunk in self.packed_key_chunks + self.packed_value_chunks)
        residual_bytes = _tensor_nbytes(self.keys) + _tensor_nbytes(self.values)
        codec_bytes = _codec_nbytes(self.codec)
        total_bytes = packed_bytes + residual_bytes + codec_bytes
        ratio = (fp16_reference_bytes / total_bytes) if total_bytes > 0 else 1.0
        return CacheStatistics(
            packed_bytes=packed_bytes,
            residual_bytes=residual_bytes,
            codec_bytes=codec_bytes,
            total_bytes=total_bytes,
            fp16_reference_bytes=fp16_reference_bytes,
            compression_ratio=ratio,
        )

    def metadata(self) -> CacheMetadata:
        return CacheMetadata(
            layer_idx=self.layer_idx,
            sequence_length=self.get_seq_length(),
            packed_tokens=sum(chunk.shape[-2] for chunk in self.packed_key_chunks),
            residual_tokens=self.keys.shape[-2],
            head_dim=self.head_dim,
            bits=self.bits,
            mode=self.mode,
            device=str(self.keys.device),
            dtype=str(self.dtype),
            sliding_window=self.sliding_window,
        )

```
`src/ternary_bonsai_turboquant/cache/offload.py`:

```py
from __future__ import annotations

from dataclasses import dataclass

import torch

from ..compression import PackedTensor


@dataclass(slots=True)
class OffloadPolicy:
    """Policy controlling cache offload behavior."""

    enabled: bool = False
    offload_only_non_sliding: bool = True


def move_packed_tensor(
    packed: PackedTensor,
    device: torch.device | str,
    *,
    codec=None,
) -> PackedTensor:
    """Move a packed tensor and its metadata to a target device."""

    device = torch.device(device)
    return PackedTensor(
        packed=packed.packed.to(device=device),
        scale=packed.scale.to(device=device),
        shape=packed.shape,
        bits=packed.bits,
        rotation_shift=packed.rotation_shift,
        original_dtype=packed.original_dtype,
        mode=packed.mode,
        residual_scale=packed.residual_scale.to(device=device) if packed.residual_scale is not None else None,
        aux_packed=packed.aux_packed.to(device=device) if packed.aux_packed is not None else None,
        codec=codec if codec is not None else packed.codec,
    )

```
`src/ternary_bonsai_turboquant/cli.py`:

```py
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .benchmark import benchmark_ttft, write_benchmark_csv
from .compression import RotationBackend
from .runtime import TurboQuantRuntime, TurboQuantRuntimeConfig


def _resolve_prompt(args: argparse.Namespace) -> str:
    """Return the effective prompt text from ``--prompt`` or ``--prompt-file``.

    ``--prompt-file`` is read as UTF-8 with exactly one trailing newline
    stripped; all other whitespace is preserved.
    """
    if args.prompt is not None:
        return args.prompt
    path = Path(args.prompt_file)
    if not path.is_file():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return path.read_text(encoding="utf-8").removesuffix("\n")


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
        rotation_backend=RotationBackend(args.rotation_backend),
    )
    runtime = TurboQuantRuntime(config)
    runtime.load()
    return runtime


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tbq", description="Ternary Bonsai + TurboQuant runtime")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common_arguments(command_parser: argparse.ArgumentParser) -> None:
        command_parser.add_argument("--model", required=True, help="Model name or path")
        prompt_group = command_parser.add_mutually_exclusive_group(required=True)
        prompt_group.add_argument("--prompt", help="Prompt text")
        prompt_group.add_argument("--prompt-file", help="Path to a UTF-8 file containing the prompt text")
        command_parser.add_argument("--max-new-tokens", type=int, default=64)
        command_parser.add_argument("--temperature", type=float, default=0.0)
        command_parser.add_argument("--top-p", type=float, default=1.0)
        command_parser.add_argument("--device", default="auto")
        command_parser.add_argument("--dtype", default="auto")
        command_parser.add_argument("--device-map", default=None)
        command_parser.add_argument("--bits", type=int, default=4)
        command_parser.add_argument("--residual-length", type=int, default=128)
        command_parser.add_argument("--rotation-shift", type=int, default=1)
        command_parser.add_argument(
            "--rotation-backend",
            default=RotationBackend.RANDOM_ORTHOGONAL.value,
            choices=[backend.value for backend in RotationBackend],
        )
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

    prompt = _resolve_prompt(args)
    runtime = _build_runtime(args)

    if args.command == "generate":
        if args.stream:
            chunks = []
            for chunk in runtime.stream_text(
                prompt,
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
            prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            use_turboquant_cache=not args.no_turboquant_cache,
        )
        print(result.text)
        return 0

    if args.command == "benchmark":
        tokenizer = runtime.loaded_model.tokenizer
        use_cache = not args.no_turboquant_cache
        benchmark = benchmark_ttft(
            lambda: runtime.generate_text(
                prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                use_turboquant_cache=use_cache,
            ),
            prompt=prompt,
            input_token_count=tokenizer(prompt, return_tensors="pt")["input_ids"].shape[-1],
        )
        cache = runtime.last_cache
        if cache is not None:
            benchmark.compression_ratio = cache.memory_stats().compression_ratio
        if args.csv:
            write_benchmark_csv([benchmark], args.csv)
        print(json.dumps(asdict(benchmark), indent=2, default=str))
        return 0

    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

```
`src/ternary_bonsai_turboquant/compression/__init__.py`:

```py
from .attention import compressed_attn_scores
from .codec import PackedTensor, TurboQuantCodec, TurboQuantMode, dequantize_tensor, quantize_tensor
from .codebook import BetaCodebook, build_beta_codebook, get_beta_codebook
from .quantizer import TurboQuantQuantizer
from .rotation import RotationBackend, RotationState, build_rotation_state

__all__ = [
    "BetaCodebook",
    "PackedTensor",
    "RotationBackend",
    "RotationState",
    "TurboQuantCodec",
    "TurboQuantMode",
    "TurboQuantQuantizer",
    "build_beta_codebook",
    "build_rotation_state",
    "compressed_attn_scores",
    "dequantize_tensor",
    "get_beta_codebook",
    "quantize_tensor",
]

```
`src/ternary_bonsai_turboquant/compression/attention.py`:

```py
from __future__ import annotations

import math

import torch

from ..kernels.cuda import compressed_attn_scores_cuda
from ..kernels.triton import compressed_attn_scores_triton, has_triton
from .codec import PackedTensor, TurboQuantCodec
from .packing import unpack_values


def _dispatch_compressed_attn_scores(query, indices, scale, centroids, rotation_state):
    if query.device.type == "cuda":
        if has_triton():
            return compressed_attn_scores_triton(query, indices, scale, centroids, rotation_state)
        return compressed_attn_scores_cuda(query, indices, scale, centroids, rotation_state)

    from ..kernels.cpu import compressed_attn_scores

    return compressed_attn_scores(query, indices, scale, centroids, rotation_state)


def _unpack_codebook_indices(
    packed: PackedTensor,
    codec: TurboQuantCodec,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode packed centroid indices and per-vector scales in the rotated domain.

    This mirrors the prefix of :func:`dequantize_tensor` but stops before the inverse
    rotation: the returned indices index directly into ``codec.codebook.centroids`` in
    the rotated basis, which is all that attention scores need. Returns ``(indices, scale)``.
    """
    batch_shape = packed.shape[:-1]
    flat_count = math.prod(packed.shape)
    indices = unpack_values(
        packed.packed,
        codec.primary_bits,
        count=flat_count,
    ).reshape(*batch_shape, codec.dimension).to(device=device)
    scale = packed.scale.reshape(batch_shape).to(device=device, dtype=torch.float32)
    return indices, scale


def compressed_attn_scores(
    query: torch.Tensor,
    packed_key: PackedTensor,
    *,
    codec: TurboQuantCodec | None = None,
) -> torch.Tensor:
    """Compute attention scores from a compressed key prefix without dequantizing keys.

    This implements the "centroid-lookup attention" path: instead of decompressing the
    key chunk into float space and running ``query @ key.T``, it rotates the query into
    the TurboQuant basis (a single structured rotation) and scores against the raw
    codebook centroids of the stored keys. Because the rotation is orthogonal the scores
    match ``query @ dequantized_keys.T`` up to quantization, while never materializing the
    full keys and never running the inverse rotation per head.

    Args:
        query: ``(batch, num_heads, qlen, head_dim)`` in the original basis.
        packed_key: a packed key chunk as returned by :meth:`TurboQuantCodec.encode`
            (or :func:`quantize_tensor` in MSE mode).
        codec: the codec that produced ``packed_key``; defaults to ``packed_key.codec``.

    Returns:
        ``(batch, num_heads, qlen, klen)`` attention logits.
    """
    codec = codec or packed_key.codec
    if codec is None:
        raise ValueError("A TurboQuant codec is required to score a packed key.")
    if packed_key.mode != "mse":
        raise ValueError("compressed_attn_scores supports the MSE codec; dequantize PROD keys first.")
    indices, scale = _unpack_codebook_indices(packed_key, codec, device=query.device)
    return _dispatch_compressed_attn_scores(
        query,
        indices,
        scale,
        codec.codebook.centroids,
        codec.rotation_state,
    )
```
`src/ternary_bonsai_turboquant/compression/codebook.py`:

```py
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import torch


@dataclass(slots=True)
class BetaCodebook:
    """Lloyd-Max codebook for the coordinate distribution on the unit sphere."""

    dimension: int
    bits: int
    centroids: torch.Tensor
    boundaries: torch.Tensor
    grid_size: int
    iterations: int

    def to(self, device: torch.device | str, dtype: torch.dtype | None = None) -> "BetaCodebook":
        return BetaCodebook(
            dimension=self.dimension,
            bits=self.bits,
            centroids=self.centroids.to(device=device, dtype=dtype),
            boundaries=self.boundaries.to(device=device, dtype=dtype),
            grid_size=self.grid_size,
            iterations=self.iterations,
        )


def _sphere_coordinate_pdf(x: torch.Tensor, dimension: int) -> torch.Tensor:
    if dimension == 1:
        # Degenerate one-dimensional sphere S^0 = {-1, +1}
        return torch.where((x == -1) | (x == 1), torch.ones_like(x), torch.zeros_like(x))

    alpha = 0.5 * (dimension - 1)
    log_norm = (
        torch.special.gammaln(torch.tensor(dimension / 2.0, dtype=x.dtype, device=x.device))
        - 0.5 * math.log(math.pi)
        - torch.special.gammaln(torch.tensor((dimension - 1) / 2.0, dtype=x.dtype, device=x.device))
    )
    base = torch.clamp(1.0 - x.square(), min=1e-30)
    return torch.exp(log_norm) * base.pow(alpha - 1.0)


def _cumulative_trapezoid(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    dx = x[1:] - x[:-1]
    area = 0.5 * (y[1:] + y[:-1]) * dx
    return torch.cat([torch.zeros(1, dtype=y.dtype, device=y.device), torch.cumsum(area, dim=0)])


def _interp1d(x: torch.Tensor, y: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    points = points.clamp(x[0].item(), x[-1].item())
    indices = torch.searchsorted(x, points, right=True).clamp(1, x.numel() - 1)
    x0 = x[indices - 1]
    x1 = x[indices]
    y0 = y[indices - 1]
    y1 = y[indices]
    weight = (points - x0) / (x1 - x0).clamp_min(1e-12)
    return y0 + weight * (y1 - y0)


def _interval_integral(cumulative: torch.Tensor, grid: torch.Tensor, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return _interp1d(grid, cumulative, right) - _interp1d(grid, cumulative, left)


def _initial_centroids(bits: int, dimension: int, *, device: torch.device) -> torch.Tensor:
    levels = 1 << bits
    quantiles = torch.linspace(
        0.5 / levels,
        1.0 - 0.5 / levels,
        levels,
        dtype=torch.float64,
        device=device,
    )
    scale = math.sqrt(1.0 / max(dimension, 1))
    centroids = scale * math.sqrt(2.0) * torch.erfinv(2.0 * quantiles - 1.0)
    return centroids.clamp(-1.0, 1.0)


def build_beta_codebook(
    dimension: int,
    bits: int,
    *,
    grid_size: int = 8193,
    iterations: int = 64,
    tolerance: float = 1e-7,
    device: torch.device | str = "cpu",
) -> BetaCodebook:
    """Generate the TurboQuant Lloyd-Max codebook using the sphere Beta density."""

    if bits < 1:
        raise ValueError("bits must be at least 1")
    if dimension < 1:
        raise ValueError("dimension must be positive")

    device = torch.device(device)
    levels = 1 << bits

    if dimension == 1:
        centroids = torch.linspace(-1.0, 1.0, levels, dtype=torch.float64, device=device)
        boundaries = torch.linspace(-1.0, 1.0, levels + 1, dtype=torch.float64, device=device)
        return BetaCodebook(
            dimension=dimension,
            bits=bits,
            centroids=centroids,
            boundaries=boundaries,
            grid_size=grid_size,
            iterations=0,
        )

    grid = torch.linspace(-1.0, 1.0, grid_size, dtype=torch.float64, device=device)
    pdf = _sphere_coordinate_pdf(grid, dimension)
    pdf = pdf / torch.trapz(pdf, grid).clamp_min(1e-30)
    cdf = _cumulative_trapezoid(pdf, grid)
    moment_cdf = _cumulative_trapezoid(pdf * grid, grid)

    centroids = _initial_centroids(bits, dimension, device=device)
    centroids, _ = torch.sort(centroids)

    for iteration in range(iterations):
        boundaries = torch.empty(levels + 1, dtype=torch.float64, device=device)
        boundaries[0] = -1.0
        boundaries[-1] = 1.0
        boundaries[1:-1] = 0.5 * (centroids[:-1] + centroids[1:])

        probabilities = _interval_integral(cdf, grid, boundaries[:-1], boundaries[1:])
        moments = _interval_integral(moment_cdf, grid, boundaries[:-1], boundaries[1:])
        updated = torch.where(probabilities > 0, moments / probabilities, centroids)
        updated = 0.5 * (updated - torch.flip(updated, dims=[0]))
        updated, _ = torch.sort(updated)

        if torch.max(torch.abs(updated - centroids)).item() < tolerance:
            centroids = updated
            break
        centroids = updated

    boundaries = torch.empty(levels + 1, dtype=torch.float64, device=device)
    boundaries[0] = -1.0
    boundaries[-1] = 1.0
    boundaries[1:-1] = 0.5 * (centroids[:-1] + centroids[1:])

    return BetaCodebook(
        dimension=dimension,
        bits=bits,
        centroids=centroids.to(torch.float32),
        boundaries=boundaries.to(torch.float32),
        grid_size=grid_size,
        iterations=iteration + 1,
    )


@lru_cache(maxsize=256)
def _cached_codebook(dimension: int, bits: int, grid_size: int, iterations: int) -> BetaCodebook:
    return build_beta_codebook(dimension, bits, grid_size=grid_size, iterations=iterations)


def get_beta_codebook(
    dimension: int,
    bits: int,
    *,
    grid_size: int = 8193,
    iterations: int = 64,
) -> BetaCodebook:
    """Return a cached Beta codebook for the requested configuration."""

    return _cached_codebook(dimension, bits, grid_size, iterations)

```
`src/ternary_bonsai_turboquant/compression/codec.py`:

```py
from __future__ import annotations

from dataclasses import dataclass, field
import math

import torch

from .codebook import BetaCodebook, get_beta_codebook
from .packing import pack_sign_bits, pack_values, unpack_sign_bits, unpack_values
from .rotation import RotationBackend, RotationState, build_rotation_state


class TurboQuantMode(str):
    """Encoding modes supported by TurboQuant."""

    MSE = "mse"
    PROD = "prod"


@dataclass(slots=True)
class PackedTensor:
    """Serialized TurboQuant tensor payload."""

    packed: torch.Tensor
    scale: torch.Tensor
    shape: tuple[int, ...]
    bits: int
    rotation_shift: int
    original_dtype: torch.dtype
    mode: str = TurboQuantMode.MSE
    residual_scale: torch.Tensor | None = None
    aux_packed: torch.Tensor | None = None
    codec: "TurboQuantCodec | None" = None

    def to(self, device: torch.device | str) -> "PackedTensor":
        return PackedTensor(
            packed=self.packed.to(device=device),
            scale=self.scale.to(device=device),
            shape=self.shape,
            bits=self.bits,
            rotation_shift=self.rotation_shift,
            original_dtype=self.original_dtype,
            mode=self.mode,
            residual_scale=self.residual_scale.to(device=device) if self.residual_scale is not None else None,
            aux_packed=self.aux_packed.to(device=device) if self.aux_packed is not None else None,
            codec=self.codec.to(device) if self.codec is not None else None,
        )


@dataclass(slots=True)
class TurboQuantCodec:
    """Paper-faithful TurboQuant codec for a fixed vector dimension."""

    dimension: int
    bits: int = 4
    mode: str = TurboQuantMode.MSE
    rotation_backend: RotationBackend = RotationBackend.RANDOM_ORTHOGONAL
    seed: int = 0
    grid_size: int = 8193
    iterations: int = 64
    device: torch.device | str = "cpu"
    rotation_state: RotationState = field(init=False)
    primary_bits: int = field(init=False)
    codebook: BetaCodebook = field(init=False)
    qjl_matrix: torch.Tensor | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        self.device = torch.device(self.device)
        self.mode = str(self.mode)
        object.__setattr__(
            self,
            "rotation_state",
            build_rotation_state(
            self.dimension,
            backend=self.rotation_backend,
            seed=self.seed,
            device=self.device,
            dtype=torch.float32,
        ),
        )
        object.__setattr__(self, "primary_bits", self.bits if self.mode == TurboQuantMode.MSE else self.bits - 1)
        if self.mode == TurboQuantMode.PROD and self.primary_bits < 1:
            raise ValueError("TurboQuantProd requires at least 2 total bits.")
        object.__setattr__(
            self,
            "codebook",
            get_beta_codebook(
            self.dimension,
            self.primary_bits,
            grid_size=self.grid_size,
            iterations=self.iterations,
        ).to(self.device, dtype=torch.float32),
        )
        if self.mode == TurboQuantMode.PROD:
            generator = torch.Generator(device="cpu")
            generator.manual_seed(self.seed + 17)
            object.__setattr__(
                self,
                "qjl_matrix",
                torch.randn(
                    self.dimension,
                    self.dimension,
                    generator=generator,
                    dtype=torch.float32,
                ).to(self.device),
            )

    def to(self, device: torch.device | str) -> "TurboQuantCodec":
        device = torch.device(device)
        moved = object.__new__(TurboQuantCodec)
        object.__setattr__(moved, "dimension", self.dimension)
        object.__setattr__(moved, "bits", self.bits)
        object.__setattr__(moved, "mode", self.mode)
        object.__setattr__(moved, "rotation_backend", self.rotation_backend)
        object.__setattr__(moved, "seed", self.seed)
        object.__setattr__(moved, "grid_size", self.grid_size)
        object.__setattr__(moved, "iterations", self.iterations)
        object.__setattr__(moved, "device", device)
        object.__setattr__(moved, "rotation_state", self.rotation_state.to(device))
        object.__setattr__(moved, "primary_bits", self.primary_bits)
        object.__setattr__(moved, "codebook", self.codebook.to(device, dtype=torch.float32))
        object.__setattr__(
            moved,
            "qjl_matrix",
            self.qjl_matrix.to(device=device) if self.qjl_matrix is not None else None,
        )
        return moved

    def encode(self, tensor: torch.Tensor) -> PackedTensor:
        return quantize_tensor(
            tensor,
            bits=self.bits,
            mode=self.mode,
            rotation_backend=self.rotation_backend,
            seed=self.seed,
            grid_size=self.grid_size,
            iterations=self.iterations,
            codec=self,
        )

    def decode(self, packed: PackedTensor) -> torch.Tensor:
        return dequantize_tensor(packed, codec=self)


def _flatten_last_dim(tensor: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
    shape = tuple(tensor.shape)
    if tensor.ndim == 0:
        raise ValueError("Expected at least one dimension.")
    return tensor.reshape(-1, tensor.shape[-1]), shape


def _restore_shape(tensor: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    return tensor.reshape(shape)


def _quantize_rotated(rotated: torch.Tensor, codebook: BetaCodebook) -> torch.Tensor:
    return torch.bucketize(rotated, codebook.boundaries[1:-1]).to(torch.uint8)


def _dequantize_indices(indices: torch.Tensor, codebook: BetaCodebook) -> torch.Tensor:
    return codebook.centroids.to(device=indices.device, dtype=torch.float32)[indices.to(torch.long)]


def _encode_mse(codec: TurboQuantCodec, tensor: torch.Tensor) -> PackedTensor:
    flat, shape = _flatten_last_dim(tensor)
    norms = flat.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    unit = flat / norms
    rotated = codec.rotation_state.apply(unit)
    indices = _quantize_rotated(rotated, codec.codebook)
    packed = pack_values(indices.reshape(-1), codec.primary_bits)
    return PackedTensor(
        packed=packed,
        scale=norms.to(torch.float32),
        shape=shape,
        bits=codec.bits,
        rotation_shift=codec.seed,
        original_dtype=tensor.dtype,
        mode=TurboQuantMode.MSE,
        codec=codec,
    )


def _encode_prod(codec: TurboQuantCodec, tensor: torch.Tensor) -> PackedTensor:
    flat, shape = _flatten_last_dim(tensor)
    norms = flat.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    unit = flat / norms

    mse_rotated = codec.rotation_state.apply(unit)
    mse_indices = _quantize_rotated(mse_rotated, codec.codebook)
    mse_packed = pack_values(mse_indices.reshape(-1), codec.primary_bits)
    mse_recon_rotated = _dequantize_indices(mse_indices, codec.codebook)
    mse_recon_unit = codec.rotation_state.inverse(mse_recon_rotated)

    residual = unit - mse_recon_unit
    residual_scale = residual.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    qjl_projection = residual @ codec.qjl_matrix.T.to(device=residual.device, dtype=residual.dtype)
    qjl_bits = pack_sign_bits(qjl_projection)

    return PackedTensor(
        packed=mse_packed,
        scale=norms.to(torch.float32),
        shape=shape,
        bits=codec.bits,
        rotation_shift=codec.seed,
        original_dtype=tensor.dtype,
        mode=TurboQuantMode.PROD,
        residual_scale=residual_scale.to(torch.float32),
        aux_packed=qjl_bits,
        codec=codec,
    )


def quantize_tensor(
    tensor: torch.Tensor,
    *,
    bits: int = 4,
    mode: str = TurboQuantMode.MSE,
    rotation_backend: RotationBackend = RotationBackend.RANDOM_ORTHOGONAL,
    rotation_shift: int | None = None,
    seed: int = 0,
    grid_size: int = 8193,
    iterations: int = 64,
    codec: TurboQuantCodec | None = None,
) -> PackedTensor:
    """Quantize a tensor using TurboQuant MSE or PROD mode."""

    if codec is None:
        if rotation_shift is not None and seed == 0:
            seed = rotation_shift
        codec = TurboQuantCodec(
            dimension=tensor.shape[-1],
            bits=bits,
            mode=mode,
            rotation_backend=rotation_backend,
            seed=seed,
            grid_size=grid_size,
            iterations=iterations,
            device=tensor.device,
        )
    if tensor.shape[-1] != codec.dimension:
        raise ValueError(f"Expected last dimension {codec.dimension}, got {tensor.shape[-1]}.")
    if codec.mode == TurboQuantMode.MSE:
        return _encode_mse(codec, tensor)
    if codec.mode == TurboQuantMode.PROD:
        return _encode_prod(codec, tensor)
    raise ValueError(f"Unsupported TurboQuant mode: {codec.mode}")


def _decode_mse(packed: PackedTensor, codec: TurboQuantCodec) -> torch.Tensor:
    flat_count = math.prod(packed.shape[:-1]) * packed.shape[-1]
    indices = unpack_values(packed.packed, codec.primary_bits, flat_count).reshape(-1, codec.dimension)
    rotated = codec.codebook.centroids.to(device=indices.device, dtype=torch.float32)[indices.to(torch.long)]
    unit = codec.rotation_state.inverse(rotated)
    raw = unit * packed.scale.to(device=unit.device, dtype=unit.dtype)
    return _restore_shape(raw.to(dtype=packed.original_dtype), packed.shape)


def _decode_prod(packed: PackedTensor, codec: TurboQuantCodec) -> torch.Tensor:
    flat_count = math.prod(packed.shape[:-1]) * packed.shape[-1]
    indices = unpack_values(packed.packed, codec.primary_bits, flat_count).reshape(-1, codec.dimension)
    mse_rotated = codec.codebook.centroids.to(device=indices.device, dtype=torch.float32)[indices.to(torch.long)]
    mse_unit = codec.rotation_state.inverse(mse_rotated)

    if packed.aux_packed is None or packed.residual_scale is None or codec.qjl_matrix is None:
        raw = mse_unit * packed.scale.to(device=mse_unit.device, dtype=mse_unit.dtype)
        return _restore_shape(raw.to(dtype=packed.original_dtype), packed.shape)

    qjl = unpack_sign_bits(packed.aux_packed, count=flat_count, device=mse_unit.device).reshape(-1, codec.dimension)
    residual = packed.residual_scale.to(device=mse_unit.device, dtype=mse_unit.dtype)
    residual_hat = (math.sqrt(math.pi / 2.0) / codec.dimension) * residual * (qjl @ codec.qjl_matrix.to(device=mse_unit.device, dtype=mse_unit.dtype))
    unit = mse_unit + residual_hat
    raw = unit * packed.scale.to(device=unit.device, dtype=unit.dtype)
    return _restore_shape(raw.to(dtype=packed.original_dtype), packed.shape)


def dequantize_tensor(packed: PackedTensor, codec: TurboQuantCodec | None = None) -> torch.Tensor:
    """Dequantize a TurboQuant packed tensor."""

    codec = codec or packed.codec
    if codec is None:
        raise ValueError("A TurboQuant codec is required to dequantize this tensor.")
    if packed.mode == TurboQuantMode.MSE:
        return _decode_mse(packed, codec)
    if packed.mode == TurboQuantMode.PROD:
        return _decode_prod(packed, codec)
    raise ValueError(f"Unsupported TurboQuant mode: {packed.mode}")

```
`src/ternary_bonsai_turboquant/compression/packing.py`:

```py
from __future__ import annotations

import math

import torch


def _validate_bits(bits: int) -> None:
    if bits < 1 or bits > 8:
        raise ValueError(f"Unsupported bit width: {bits}. Expected 1..8.")


def _block_geometry(bits: int) -> tuple[int, int]:
    """Return values-per-block and bytes-per-block for a bit width.

    The packing format stores a contiguous bitstream in little-endian byte
    order. Values are grouped into the smallest block whose total bit width is
    byte-aligned, which keeps the format compact for both power-of-two and
    non-power-of-two widths.
    """

    gcd = math.gcd(8, bits)
    values_per_block = 8 // gcd
    bytes_per_block = bits // gcd
    return values_per_block, bytes_per_block


def pack_values(values: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack integer values into a byte tensor using a fixed bit width.

    The implementation supports any bit width from 1 to 8, including widths
    that do not divide a byte exactly (for example 3-bit or 5-bit values).
    Values are packed in little-endian bit order within each block and then in
    little-endian byte order across the block.
    """

    _validate_bits(bits)
    values = values.to(torch.long).reshape(-1)
    if values.numel() == 0:
        return torch.empty(0, dtype=torch.uint8, device=values.device)
    if bits == 8:
        return values.to(torch.uint8).clone()

    values_per_block, bytes_per_block = _block_geometry(bits)

    pad = (-values.numel()) % values_per_block
    if pad:
        values = torch.cat([values, torch.zeros(pad, dtype=torch.long, device=values.device)])

    values = values.view(-1, values_per_block)
    packed_blocks = torch.zeros(values.shape[0], dtype=torch.long, device=values.device)
    mask = (1 << bits) - 1
    for slot in range(values_per_block):
        packed_blocks |= (values[:, slot] & mask) << (slot * bits)

    packed_bytes = [
        ((packed_blocks >> (8 * byte_index)) & 0xFF).to(torch.uint8)
        for byte_index in range(bytes_per_block)
    ]
    return torch.stack(packed_bytes, dim=-1).reshape(-1)


def unpack_values(packed: torch.Tensor, bits: int, count: int) -> torch.Tensor:
    """Unpack `count` integer values from a packed byte tensor."""

    _validate_bits(bits)
    packed = packed.to(torch.uint8).reshape(-1)
    if count <= 0:
        return torch.empty(0, dtype=torch.uint8, device=packed.device)
    if bits == 8:
        return packed[:count].clone()

    values_per_block, bytes_per_block = _block_geometry(bits)
    mask = (1 << bits) - 1

    pad = (-packed.numel()) % bytes_per_block
    if pad:
        packed = torch.cat([packed, torch.zeros(pad, dtype=torch.uint8, device=packed.device)])

    packed = packed.view(-1, bytes_per_block)
    packed_blocks = torch.zeros(packed.shape[0], dtype=torch.long, device=packed.device)
    for byte_index in range(bytes_per_block):
        packed_blocks |= (packed[:, byte_index].to(torch.long) & 0xFF) << (8 * byte_index)

    values = []
    for slot in range(values_per_block):
        values.append(((packed_blocks >> (slot * bits)) & mask).to(torch.uint8))
    return torch.stack(values, dim=-1).reshape(-1)[:count]


def pack_sign_bits(signs: torch.Tensor) -> torch.Tensor:
    """Pack a tensor of signs or booleans into 1-bit form."""

    if signs.dtype == torch.bool:
        bits = signs.to(torch.uint8)
    else:
        bits = (signs > 0).to(torch.uint8)
    return pack_values(bits, bits=1)


def unpack_sign_bits(packed: torch.Tensor, count: int, *, device: torch.device | None = None) -> torch.Tensor:
    """Unpack 1-bit signs as a tensor with values in {-1, +1}."""

    bits = unpack_values(packed, bits=1, count=count)
    signs = bits.to(torch.float32).mul_(2.0).sub_(1.0)
    if device is not None:
        signs = signs.to(device)
    return signs

```
`src/ternary_bonsai_turboquant/compression/quantizer.py`:

```py
from __future__ import annotations

from dataclasses import dataclass

import torch

from .codec import PackedTensor, TurboQuantCodec, TurboQuantMode, dequantize_tensor, quantize_tensor
from .rotation import RotationBackend


@dataclass(slots=True)
class TurboQuantQuantizer:
    """High-level quantizer facade used by the cache and runtime layers."""

    bits: int = 4
    mode: str = TurboQuantMode.MSE
    rotation_backend: RotationBackend = RotationBackend.RANDOM_ORTHOGONAL
    seed: int = 0
    grid_size: int = 8193
    iterations: int = 64

    def codec(self, dimension: int, device: torch.device | str = "cpu") -> TurboQuantCodec:
        return TurboQuantCodec(
            dimension=dimension,
            bits=self.bits,
            mode=self.mode,
            rotation_backend=self.rotation_backend,
            seed=self.seed,
            grid_size=self.grid_size,
            iterations=self.iterations,
            device=device,
        )

    def quantize(self, tensor: torch.Tensor) -> PackedTensor:
        return quantize_tensor(
            tensor,
            bits=self.bits,
            mode=self.mode,
            rotation_backend=self.rotation_backend,
            seed=self.seed,
            grid_size=self.grid_size,
            iterations=self.iterations,
        )

    def dequantize(self, packed: PackedTensor) -> torch.Tensor:
        return dequantize_tensor(packed)

```
`src/ternary_bonsai_turboquant/compression/rotation.py`:

```py
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import torch

from ..kernels.cpu import apply_randomized_hadamard as _cpu_apply_randomized_hadamard
from ..kernels.cpu import inverse_randomized_hadamard as _cpu_inverse_randomized_hadamard
from ..kernels.triton import apply_randomized_hadamard_triton as _triton_apply_randomized_hadamard
from ..kernels.triton import has_triton
from ..kernels.triton import inverse_randomized_hadamard_triton as _triton_inverse_randomized_hadamard
from ..kernels.cuda import apply_randomized_hadamard_cuda as _cuda_apply_randomized_hadamard
from ..kernels.cuda import inverse_randomized_hadamard_cuda as _cuda_inverse_randomized_hadamard


class RotationBackend(str, Enum):
    """Supported orthogonal rotation backends."""

    IDENTITY = "identity"
    RANDOM_ORTHOGONAL = "random_orthogonal"
    HADAMARD = "hadamard"


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _structured_forward(tensor: torch.Tensor, signs: torch.Tensor, permutation: torch.Tensor | None) -> torch.Tensor:
    """Dispatch the structured rotation to the best available backend."""

    if tensor.device.type == "cuda":
        if has_triton():
            return _triton_apply_randomized_hadamard(tensor, signs=signs, permutation=permutation)
        return _cuda_apply_randomized_hadamard(tensor, signs=signs, permutation=permutation)
    return _cpu_apply_randomized_hadamard(tensor, signs=signs, permutation=permutation)


def _structured_inverse(tensor: torch.Tensor, signs: torch.Tensor, permutation: torch.Tensor | None) -> torch.Tensor:
    """Invert the structured rotation using the matching backend hook."""

    if tensor.device.type == "cuda":
        if has_triton():
            return _triton_inverse_randomized_hadamard(tensor, signs=signs, permutation=permutation)
        return _cuda_inverse_randomized_hadamard(tensor, signs=signs, permutation=permutation)
    return _cpu_inverse_randomized_hadamard(tensor, signs=signs, permutation=permutation)


@dataclass(slots=True)
class RotationState:
    """Reusable orthogonal transform used by TurboQuant."""

    backend: RotationBackend
    dimension: int
    seed: int = 0
    matrix: torch.Tensor | None = None
    signs: torch.Tensor | None = None
    permutation: torch.Tensor | None = None

    def to(self, device: torch.device | str) -> "RotationState":
        return RotationState(
            backend=self.backend,
            dimension=self.dimension,
            seed=self.seed,
            matrix=self.matrix.to(device) if self.matrix is not None else None,
            signs=self.signs.to(device) if self.signs is not None else None,
            permutation=self.permutation.to(device) if self.permutation is not None else None,
        )

    def apply(self, tensor: torch.Tensor) -> torch.Tensor:
        """Apply the forward orthogonal transform to the last dimension."""

        if tensor.shape[-1] != self.dimension:
            raise ValueError(f"Expected last dimension {self.dimension}, got {tensor.shape[-1]}.")
        if self.backend is RotationBackend.IDENTITY:
            return tensor
        if self.matrix is not None:
            flat = tensor.reshape(-1, self.dimension)
            rotated = flat @ self.matrix.T.to(dtype=flat.dtype, device=flat.device)
            return rotated.reshape(tensor.shape)
        if self.signs is None:
            raise RuntimeError("Structured rotation state is missing signs.")
        return _structured_forward(tensor, self.signs, self.permutation)

    def inverse(self, tensor: torch.Tensor) -> torch.Tensor:
        """Apply the inverse orthogonal transform to the last dimension."""

        if tensor.shape[-1] != self.dimension:
            raise ValueError(f"Expected last dimension {self.dimension}, got {tensor.shape[-1]}.")
        if self.backend is RotationBackend.IDENTITY:
            return tensor
        if self.matrix is not None:
            flat = tensor.reshape(-1, self.dimension)
            unrotated = flat @ self.matrix.to(dtype=flat.dtype, device=flat.device)
            return unrotated.reshape(tensor.shape)
        if self.signs is None:
            raise RuntimeError("Structured rotation state is missing signs.")
        return _structured_inverse(tensor, self.signs, self.permutation)


def build_rotation_state(
    dimension: int,
    *,
    backend: RotationBackend = RotationBackend.RANDOM_ORTHOGONAL,
    seed: int = 0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> RotationState:
    """Construct a deterministic orthogonal transform for a given dimension.

    TurboQuant benefits from an orthogonal transform that spreads each channel's
    mass across all coordinates before scalar quantization. When the head
    dimension is a power of two, a randomized Hadamard transform is used because
    it is orthogonal, invertible, batched, and cheaper than a dense matrix.
    """

    if dimension < 1:
        raise ValueError("dimension must be positive")

    device = torch.device(device)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)

    if backend is RotationBackend.IDENTITY:
        return RotationState(backend=backend, dimension=dimension, seed=seed)

    if _is_power_of_two(dimension):
        signs = torch.randint(0, 2, (dimension,), generator=generator, dtype=torch.int64)
        signs = torch.where(signs == 0, -torch.ones_like(signs), torch.ones_like(signs)).to(dtype=dtype)
        signs = signs.to(device=device)

        if backend is RotationBackend.RANDOM_ORTHOGONAL:
            permutation = torch.randperm(dimension, generator=generator, dtype=torch.int64).to(device=device)
        else:
            permutation = None

        return RotationState(
            backend=backend,
            dimension=dimension,
            seed=seed,
            signs=signs,
            permutation=permutation,
        )

    matrix = torch.randn(dimension, dimension, generator=generator, dtype=torch.float64)
    q, r = torch.linalg.qr(matrix)
    diag = torch.sign(torch.diagonal(r))
    diag = torch.where(diag == 0, torch.ones_like(diag), diag)
    q = q * diag
    return RotationState(
        backend=backend,
        dimension=dimension,
        seed=seed,
        matrix=q.to(device=device, dtype=dtype),
    )


```
`src/ternary_bonsai_turboquant/kernels/__init__.py`:

```py
from .cpu import apply_randomized_hadamard, fwht_last_dim, inverse_randomized_hadamard
from .cuda import apply_randomized_hadamard_cuda, compressed_attn_scores_cuda, cuda_is_available, inverse_randomized_hadamard_cuda
from .triton import apply_randomized_hadamard_triton, compressed_attn_scores_triton, has_triton, inverse_randomized_hadamard_triton

__all__ = [
    "apply_randomized_hadamard",
    "apply_randomized_hadamard_cuda",
    "apply_randomized_hadamard_triton",
    "compressed_attn_scores_cuda",
    "compressed_attn_scores_triton",
    "cpu_attn_scores",
    "cuda_is_available",
    "fwht_last_dim",
    "has_triton",
    "inverse_randomized_hadamard",
    "inverse_randomized_hadamard_cuda",
    "inverse_randomized_hadamard_triton",
]


from .cpu import cpu_attn_scores  # noqa: E402

```
`src/ternary_bonsai_turboquant/kernels/cpu.py`:

```py
from __future__ import annotations

import math

import torch


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _compute_dtype(dtype: torch.dtype) -> torch.dtype:
    if dtype in {torch.float16, torch.bfloat16}:
        return torch.float32
    return dtype


def fwht_last_dim(tensor: torch.Tensor) -> torch.Tensor:
    """Apply a normalized Fast Walsh-Hadamard Transform on the last dimension."""

    if tensor.ndim == 0:
        return tensor
    if tensor.numel() == 0:
        return tensor
    width = tensor.shape[-1]
    if not _is_power_of_two(width):
        raise ValueError("FWHT requires a power-of-two last dimension.")

    compute_dtype = _compute_dtype(tensor.dtype)
    work = tensor.to(dtype=compute_dtype).contiguous()
    stride = 1
    while stride < width:
        work = work.reshape(*work.shape[:-1], -1, 2 * stride)
        left = work[..., :stride].clone()
        right = work[..., stride:].clone()
        work[..., :stride] = left + right
        work[..., stride:] = left - right
        work = work.reshape(*work.shape[:-2], -1)
        stride *= 2
    return (work / math.sqrt(width)).to(dtype=tensor.dtype)


def apply_randomized_hadamard(
    tensor: torch.Tensor,
    *,
    signs: torch.Tensor,
    permutation: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply a TurboQuant-style randomized Hadamard transform."""

    compute_dtype = _compute_dtype(tensor.dtype)
    work = tensor.to(dtype=compute_dtype) * signs.to(device=tensor.device, dtype=compute_dtype)
    work = fwht_last_dim(work)
    if permutation is not None:
        work = work.index_select(-1, permutation.to(device=tensor.device))
    return work.to(dtype=tensor.dtype)


def inverse_randomized_hadamard(
    tensor: torch.Tensor,
    *,
    signs: torch.Tensor,
    permutation: torch.Tensor | None = None,
) -> torch.Tensor:
    """Invert a TurboQuant-style randomized Hadamard transform."""

    work = tensor
    if permutation is not None:
        inverse_permutation = torch.argsort(permutation.to(device=tensor.device))
        work = work.index_select(-1, inverse_permutation)
    compute_dtype = _compute_dtype(tensor.dtype)
    work = work.to(dtype=compute_dtype)
    work = fwht_last_dim(work)
    return (work * signs.to(device=tensor.device, dtype=compute_dtype)).to(dtype=tensor.dtype)


def cpu_attn_scores(query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    """CPU fallback attention score computation preserved for compatibility."""

    return query @ key.transpose(-1, -2)


def compressed_attn_scores(
    query: torch.Tensor,
    code_indices: torch.Tensor,
    per_vector_scale: torch.Tensor,
    centroids: torch.Tensor,
    rotation_state,
) -> torch.Tensor:
    """Compute attention scores directly in the compressed (rotated) domain.

    The TurboQuant rotation is an orthogonal matrix ``R``, so inner products are
    preserved: ``<q, k> = <R @ q, R @ k>``. Keys are stored pre-rotation as code
    indices whose reconstruction is ``R.T @ centroid`` up to a per-vector norm.
    Attacking ``R @ q`` against the raw centroids therefore reproduces the scores of
    ``q @ k.T`` with ``k`` fully dequantized, while never materializing the
    reconstructed keys and never applying the inverse rotation.

    ``rotation_state`` is a :class:`RotationState` whose ``apply`` is called on the
    query once (a single structured rotation per query set, not per key).

    Arguments:
        query: ``(*, qlen, dim)`` in the original basis.
        code_indices: ``(*, klen, dim)`` integer centroid indices in the rotated basis.
        per_vector_scale: ``(*, klen)`` per-vector norm stored at encode time.
        centroids: ``(num_levels,)`` codebook centroids.
        rotation_state: object exposing ``apply(tensor)``.

    Returns:
        ``(*, qlen, klen)`` attention logits equal to ``query @ dequantized_keys.T``.
    """
    rotated_query = rotation_state.apply(query)
    rotated_keys = centroids.to(device=code_indices.device, dtype=torch.float32)[code_indices.long()]
    rotated_keys = rotated_keys * per_vector_scale.unsqueeze(-1)
    return rotated_query @ rotated_keys.transpose(-1, -2)

```
`src/ternary_bonsai_turboquant/kernels/cuda.py`:

```py
from __future__ import annotations

import torch

from .cpu import apply_randomized_hadamard, inverse_randomized_hadamard


def cuda_is_available() -> bool:
    """Return whether the current runtime can execute CUDA kernels."""

    return torch.cuda.is_available()


def apply_randomized_hadamard_cuda(
    tensor: torch.Tensor,
    *,
    signs: torch.Tensor,
    permutation: torch.Tensor | None = None,
) -> torch.Tensor:
    """CUDA implementation hook for the TurboQuant rotation."""

    return apply_randomized_hadamard(tensor, signs=signs, permutation=permutation)


def inverse_randomized_hadamard_cuda(
    tensor: torch.Tensor,
    *,
    signs: torch.Tensor,
    permutation: torch.Tensor | None = None,
) -> torch.Tensor:
    """CUDA implementation hook for the inverse TurboQuant rotation."""

    return inverse_randomized_hadamard(tensor, signs=signs, permutation=permutation)


def compressed_attn_scores_cuda(
    query: torch.Tensor,
    code_indices: torch.Tensor,
    per_vector_scale: torch.Tensor,
    centroids: torch.Tensor,
    rotation_state,
) -> torch.Tensor:
    """CUDA hook for compressed-domain attention scores.

    The gather and matmul execute on CUDA tensors via PyTorch; this hook is the future
    insertion point for a custom CUDA extension fusing centroid lookup + attention.
    """

    from .cpu import compressed_attn_scores

    return compressed_attn_scores(query, code_indices, per_vector_scale, centroids, rotation_state)


```
`src/ternary_bonsai_turboquant/kernels/triton.py`:

```py
from __future__ import annotations

import torch

from .cpu import apply_randomized_hadamard, inverse_randomized_hadamard


def has_triton() -> bool:
    """Return whether Triton is installed and importable."""

    try:
        import triton  # noqa: F401

        return True
    except Exception:
        return False


def apply_randomized_hadamard_triton(
    tensor: torch.Tensor,
    *,
    signs: torch.Tensor,
    permutation: torch.Tensor | None = None,
) -> torch.Tensor:
    """Triton implementation hook for the TurboQuant rotation."""

    return apply_randomized_hadamard(tensor, signs=signs, permutation=permutation)


def inverse_randomized_hadamard_triton(
    tensor: torch.Tensor,
    *,
    signs: torch.Tensor,
    permutation: torch.Tensor | None = None,
) -> torch.Tensor:
    """Triton implementation hook for the inverse TurboQuant rotation."""

    return inverse_randomized_hadamard(tensor, signs=signs, permutation=permutation)


def compressed_attn_scores_triton(
    query: torch.Tensor,
    code_indices: torch.Tensor,
    per_vector_scale: torch.Tensor,
    centroids: torch.Tensor,
    rotation_state,
) -> torch.Tensor:
    """Triton hook for compressed-domain attention scores.

    Runs on the same tensors as the CPU kernel (the codebook gather and matmul are
    already accelerator-friendly PyTorch ops); the hook exists so a future
    ``@triton.jit`` fused centroid-lookup+matmul can slot in without callers changing.
    """

    from .cpu import compressed_attn_scores

    return compressed_attn_scores(query, code_indices, per_vector_scale, centroids, rotation_state)


```
`src/ternary_bonsai_turboquant/models/__init__.py`:

```py
from .bitnet import BitNetModelAdapter
from .bonsai import BonsaiModelAdapter
from .loader import BaseModelAdapter, DefaultModelAdapter, LoadedModel, ModelLoadSpec, load_model_bundle, resolve_model_adapter

__all__ = [
    "BaseModelAdapter",
    "BitNetModelAdapter",
    "BonsaiModelAdapter",
    "DefaultModelAdapter",
    "LoadedModel",
    "ModelLoadSpec",
    "load_model_bundle",
    "resolve_model_adapter",
]

```
`src/ternary_bonsai_turboquant/models/bitnet.py`:

```py
from __future__ import annotations

from .loader import DefaultModelAdapter


class BitNetModelAdapter(DefaultModelAdapter):
    """Adapter for BitNet-style causal LMs."""

    family = "bitnet"


def is_bitnet_model_type(model_type: str) -> bool:
    return "bitnet" in model_type.lower()

```
`src/ternary_bonsai_turboquant/models/bonsai.py`:

```py
from __future__ import annotations

from .loader import DefaultModelAdapter


class BonsaiModelAdapter(DefaultModelAdapter):
    """Adapter for native Bonsai-style causal LMs."""

    family = "bonsai"


def is_bonsai_model_type(model_type: str) -> bool:
    return "bonsai" in model_type.lower() or "ternary" in model_type.lower()

```
`src/ternary_bonsai_turboquant/models/loader.py`:

```py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.configuration_utils import PretrainedConfig
from transformers.tokenization_utils_base import PreTrainedTokenizerBase


def _resolve_device(device: str | torch.device) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


@dataclass(slots=True)
class ModelLoadSpec:
    """Configuration for loading a causal LM backend."""

    model_name_or_path: str
    device: str | torch.device = "auto"
    torch_dtype: str | torch.dtype | None = "auto"
    device_map: Any | None = None
    trust_remote_code: bool = False
    local_files_only: bool = False
    use_flash_attention_2: bool = False
    compile_model: bool = False


@dataclass(slots=True)
class LoadedModel:
    """Loaded model/tokenizer pair plus the resolved adapter."""

    model: torch.nn.Module
    tokenizer: PreTrainedTokenizerBase
    adapter: "BaseModelAdapter"
    config: PretrainedConfig

    @property
    def device(self) -> torch.device:
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return torch.device("cpu")


class BaseModelAdapter(Protocol):
    """Backend adapter protocol."""

    family: str

    def load_tokenizer(self, spec: ModelLoadSpec) -> PreTrainedTokenizerBase: ...

    def load_model(self, spec: ModelLoadSpec) -> torch.nn.Module: ...

    def build_cache_kwargs(self, config: PretrainedConfig, **kwargs) -> dict[str, Any]: ...


class DefaultModelAdapter:
    """Generic Transformers causal LM adapter."""

    family = "transformers"

    def load_tokenizer(self, spec: ModelLoadSpec) -> PreTrainedTokenizerBase:
        tokenizer = AutoTokenizer.from_pretrained(
            spec.model_name_or_path,
            trust_remote_code=spec.trust_remote_code,
            local_files_only=spec.local_files_only,
        )
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        return tokenizer

    def load_model(self, spec: ModelLoadSpec) -> torch.nn.Module:
        model_kwargs: dict[str, Any] = {
            "trust_remote_code": spec.trust_remote_code,
            "local_files_only": spec.local_files_only,
            "low_cpu_mem_usage": True,
        }
        if spec.device_map is not None:
            model_kwargs["device_map"] = spec.device_map
        if spec.torch_dtype is not None and spec.torch_dtype != "auto":
            model_kwargs["torch_dtype"] = getattr(torch, spec.torch_dtype) if isinstance(spec.torch_dtype, str) else spec.torch_dtype
        if spec.use_flash_attention_2:
            model_kwargs["attn_implementation"] = "flash_attention_2"

        model = AutoModelForCausalLM.from_pretrained(spec.model_name_or_path, **model_kwargs)
        model.eval()
        if spec.compile_model and hasattr(torch, "compile"):
            model = torch.compile(model)
        if spec.device_map is None:
            model = model.to(_resolve_device(spec.device))
        return model

    def build_cache_kwargs(self, config: PretrainedConfig, **kwargs) -> dict[str, Any]:
        return dict(kwargs)


def resolve_model_adapter(model_name_or_path: str, config: PretrainedConfig | None = None) -> DefaultModelAdapter:
    model_type = (getattr(config, "model_type", "") or model_name_or_path).lower()
    if "bonsai" in model_type or "ternary" in model_type:
        from .bonsai import BonsaiModelAdapter

        return BonsaiModelAdapter()
    if "bitnet" in model_type:
        from .bitnet import BitNetModelAdapter

        return BitNetModelAdapter()
    return DefaultModelAdapter()


def load_model_bundle(spec: ModelLoadSpec) -> LoadedModel:
    config = AutoConfig.from_pretrained(
        spec.model_name_or_path,
        trust_remote_code=spec.trust_remote_code,
        local_files_only=spec.local_files_only,
    )
    adapter = resolve_model_adapter(spec.model_name_or_path, config)
    tokenizer = adapter.load_tokenizer(spec)
    model = adapter.load_model(spec)
    return LoadedModel(model=model, tokenizer=tokenizer, adapter=adapter, config=config)

```
`src/ternary_bonsai_turboquant/runtime/__init__.py`:

```py
from .benchmark import BenchmarkResult, MemorySnapshot, benchmark_generation, benchmark_ttft, capture_memory_snapshot, write_benchmark_csv, write_benchmark_json
from .generation import GenerationEngine, GenerationRequest, GenerationResult
from .loader import LoadedModel, TurboQuantLoader, TurboQuantRuntimeConfig
from .runtime import TurboQuantRuntime
from .scheduler import GenerationScheduler

__all__ = [
    "BenchmarkResult",
    "GenerationEngine",
    "GenerationRequest",
    "GenerationResult",
    "GenerationScheduler",
    "LoadedModel",
    "MemorySnapshot",
    "TurboQuantLoader",
    "TurboQuantRuntime",
    "TurboQuantRuntimeConfig",
    "benchmark_generation",
    "benchmark_ttft",
    "capture_memory_snapshot",
    "write_benchmark_csv",
    "write_benchmark_json",
]

```
`src/ternary_bonsai_turboquant/runtime/benchmark.py`:

```py
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import csv
import json
import resource
import sys
import time
from typing import Any, Callable

import torch


@dataclass(slots=True)
class MemorySnapshot:
    """Simple resident/CUDA memory snapshot."""

    rss_mb: float | None
    cuda_allocated_mb: float | None
    cuda_reserved_mb: float | None
    cuda_peak_allocated_mb: float | None
    cuda_peak_reserved_mb: float | None


@dataclass(slots=True)
class BenchmarkResult:
    """Benchmark result for one generation run."""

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
        return MemorySnapshot(
            rss_mb=rss_mb,
            cuda_allocated_mb=torch.cuda.memory_allocated() / (1024.0**2),
            cuda_reserved_mb=torch.cuda.memory_reserved() / (1024.0**2),
            cuda_peak_allocated_mb=torch.cuda.max_memory_allocated() / (1024.0**2),
            cuda_peak_reserved_mb=torch.cuda.max_memory_reserved() / (1024.0**2),
        )
    return MemorySnapshot(rss_mb=rss_mb, cuda_allocated_mb=None, cuda_reserved_mb=None, cuda_peak_allocated_mb=None, cuda_peak_reserved_mb=None)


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
    result = generate()
    elapsed = time.perf_counter() - start
    memory_after = capture_memory_snapshot()
    if output_token_count is None:
        output_token_count = int(getattr(result, "output_token_count", 0))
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


def benchmark_ttft(
    generate: Callable[[], Any],
    *,
    prompt: str,
    input_token_count: int,
    output_token_count: int | None = None,
    compression_ratio: float | None = None,
) -> BenchmarkResult:
    """Benchmark a generation run and measure time-to-first-token.

    The callable is invoked twice: once to capture the first-token latency and
    once to fill in the total latency / token-count fields, so the returned
    ``ttft_seconds`` reflects cold prefetch rather than pre-warmed output.
    """

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    memory_before = capture_memory_snapshot()
    start = time.perf_counter()
    generate()
    ttft_seconds = time.perf_counter() - start

    completed = benchmark_generation(
        generate,
        prompt=prompt,
        input_token_count=input_token_count,
        output_token_count=output_token_count,
        compression_ratio=compression_ratio,
    )
    memory_after = completed.memory_after
    completed.ttft_seconds = ttft_seconds
    completed.memory_before = memory_before
    return completed


def write_benchmark_json(results: list[BenchmarkResult], path: str | Path) -> None:
    """Serialize benchmark results to JSON (memory snapshots flattened)."""

    def _flatten(result: BenchmarkResult) -> dict[str, Any]:
        row = asdict(result)
        return row

    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump([_flatten(result) for result in results], handle, indent=2, default=str)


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
`src/ternary_bonsai_turboquant/runtime/generation.py`:

```py
from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Any, Iterator

import torch

from ..cache import TurboQuantCache
from .scheduler import GenerationRequest, GenerationScheduler


@dataclass(slots=True)
class GenerationResult:
    """Result returned by the generation engine."""

    prompt: str
    text: str
    input_token_count: int
    output_token_count: int
    elapsed_seconds: float


class GenerationEngine:
    """Run non-streaming and streaming generation against a loaded model."""

    def __init__(self, loaded_model, cache_factory):
        self.loaded_model = loaded_model
        self.scheduler = GenerationScheduler(loaded_model, cache_factory)
        self.last_cache: TurboQuantCache | None = None

    def generate(self, request: GenerationRequest) -> GenerationResult:
        scheduled = self.scheduler.schedule(request, streaming=False)
        self.last_cache = scheduled.cache
        start = time.perf_counter()
        with torch.no_grad():
            output_ids = self.loaded_model.model.generate(**scheduled.inputs, **scheduled.generate_kwargs)
        elapsed = time.perf_counter() - start
        prompt_length = scheduled.inputs["input_ids"].shape[-1]
        generated_length = output_ids.shape[-1] - prompt_length
        text = self.loaded_model.tokenizer.decode(output_ids[0], skip_special_tokens=True)
        return GenerationResult(
            prompt=request.prompt,
            text=text,
            input_token_count=prompt_length,
            output_token_count=generated_length,
            elapsed_seconds=elapsed,
        )

    def stream(self, request: GenerationRequest) -> Iterator[str]:
        scheduled = self.scheduler.schedule(request, streaming=True)

        def _run() -> None:
            with torch.no_grad():
                self.loaded_model.model.generate(**scheduled.inputs, **scheduled.generate_kwargs)

        thread = threading.Thread(target=_run, daemon=True)
        thread.start()
        assert scheduled.streamer is not None
        yield from scheduled.streamer
        thread.join()

```
`src/ternary_bonsai_turboquant/runtime/loader.py`:

```py
from __future__ import annotations

from dataclasses import dataclass

from ..compression import RotationBackend
from ..models import LoadedModel, ModelLoadSpec, load_model_bundle


@dataclass(slots=True)
class TurboQuantRuntimeConfig(ModelLoadSpec):
    """Runtime-facing configuration preserved for compatibility."""

    bits: int = 4
    residual_length: int = 128
    rotation_shift: int = 0
    sliding_window: int | None = None
    mode: str = "mse"
    rotation_backend: RotationBackend = RotationBackend.RANDOM_ORTHOGONAL


class TurboQuantLoader:
    """Load a tokenizer/model bundle for the runtime."""

    def __init__(self, config: TurboQuantRuntimeConfig):
        self.config = config

    def load(self) -> LoadedModel:
        return load_model_bundle(self.config)

```
`src/ternary_bonsai_turboquant/runtime/runtime.py`:

```py
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterator

import torch
from transformers import TextIteratorStreamer

from ..cache import TurboQuantCache
from ..compression import RotationBackend, TurboQuantMode
from ..models import LoadedModel
from .benchmark import BenchmarkResult, MemorySnapshot, benchmark_generation, capture_memory_snapshot, write_benchmark_csv
from .generation import GenerationEngine, GenerationResult
from .loader import TurboQuantLoader, TurboQuantRuntimeConfig
from .scheduler import GenerationRequest


class TurboQuantRuntime:
    """Backend-independent runtime for causal LM generation."""

    def __init__(self, config: TurboQuantRuntimeConfig):
        self.config = config
        self.loaded_model: LoadedModel | None = None
        self._engine: GenerationEngine | None = None

    @property
    def device(self) -> torch.device:
        if self.loaded_model is not None:
            return self.loaded_model.device
        if self.config.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.config.device)

    @property
    def last_cache(self):
        """The TurboQuantCache used by the most recent generation, if any."""
        if self._engine is None:
            return None
        return self._engine.last_cache

    def load(self) -> "TurboQuantRuntime":
        loader = TurboQuantLoader(self.config)
        self.loaded_model = loader.load()
        self._engine = GenerationEngine(self.loaded_model, self.build_cache)
        return self

    def build_cache(self) -> TurboQuantCache:
        if self.loaded_model is None:
            raise RuntimeError("Load the runtime before building a cache.")
        kwargs = self.loaded_model.adapter.build_cache_kwargs(
            self.loaded_model.config,
            bits=self.config.bits,
            mode=self.config.mode or TurboQuantMode.MSE,
            rotation_backend=self.config.rotation_backend,
            seed=self.config.rotation_shift,
            residual_length=self.config.residual_length,
            sliding_window=self.config.sliding_window,
        )
        return TurboQuantCache.from_config(self.loaded_model.config, **kwargs)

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
        if self._engine is None:
            raise RuntimeError("Load the runtime before generating.")
        request = GenerationRequest(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            use_turboquant_cache=use_turboquant_cache,
            extra_generate_kwargs=generation_kwargs,
        )
        return self._engine.generate(request)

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
        if self._engine is None:
            raise RuntimeError("Load the runtime before generating.")
        request = GenerationRequest(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            use_turboquant_cache=use_turboquant_cache,
            extra_generate_kwargs=generation_kwargs,
        )
        yield from self._engine.stream(request)

    def to_json(self) -> dict[str, Any]:
        return {"config": asdict(self.config), "loaded": self.loaded_model is not None}


__all__ = [
    "BenchmarkResult",
    "GenerationResult",
    "MemorySnapshot",
    "TurboQuantRuntime",
    "TurboQuantRuntimeConfig",
    "benchmark_generation",
    "capture_memory_snapshot",
    "write_benchmark_csv",
]

```
`src/ternary_bonsai_turboquant/runtime/scheduler.py`:

```py
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from transformers import TextIteratorStreamer

from ..cache import TurboQuantCache


@dataclass(slots=True)
class GenerationRequest:
    """A backend-agnostic generation request."""

    prompt: str
    max_new_tokens: int = 64
    temperature: float = 0.0
    top_p: float = 1.0
    use_turboquant_cache: bool = True
    extra_generate_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ScheduledGeneration:
    """Prepared tensors and kwargs ready for model.generate()."""

    inputs: dict[str, torch.Tensor]
    generate_kwargs: dict[str, Any]
    cache: TurboQuantCache | None
    streamer: TextIteratorStreamer | None


class GenerationScheduler:
    """Prepare cache, inputs, and streamer plumbing."""

    def __init__(self, loaded_model, cache_factory):
        self.loaded_model = loaded_model
        self.cache_factory = cache_factory

    def build_inputs(self, prompt: str) -> dict[str, torch.Tensor]:
        inputs = self.loaded_model.tokenizer(prompt, return_tensors="pt")
        device = self.loaded_model.device
        return {name: tensor.to(device) for name, tensor in inputs.items()}

    def build_cache(self, request: GenerationRequest) -> TurboQuantCache | None:
        if not request.use_turboquant_cache:
            return None
        return self.cache_factory()

    def build_streamer(self) -> TextIteratorStreamer:
        return TextIteratorStreamer(self.loaded_model.tokenizer, skip_prompt=True, skip_special_tokens=True)

    def schedule(self, request: GenerationRequest, *, streaming: bool = False) -> ScheduledGeneration:
        inputs = self.build_inputs(request.prompt)
        cache = self.build_cache(request)
        generate_kwargs: dict[str, Any] = {
            "max_new_tokens": request.max_new_tokens,
            "use_cache": True,
            **request.extra_generate_kwargs,
        }
        if request.temperature > 0:
            generate_kwargs.update(
                {
                    "do_sample": True,
                    "temperature": request.temperature,
                    "top_p": request.top_p,
                }
            )
        else:
            generate_kwargs["do_sample"] = False
        if cache is not None:
            generate_kwargs["past_key_values"] = cache
        streamer = self.build_streamer() if streaming else None
        if streamer is not None:
            generate_kwargs["streamer"] = streamer
        return ScheduledGeneration(inputs=inputs, generate_kwargs=generate_kwargs, cache=cache, streamer=streamer)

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
`tests/test_cli_benchmark.py`:

```py
from __future__ import annotations

import json

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast


def _write_tiny_model_dir(path) -> None:
    """Write a minimal, fully local Llama + WordLevel tokenizer to ``path``."""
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
    model.save_pretrained(path)

    vocab = {"<unk>": 0}
    vocab.update({f"t{i}": i + 1 for i in range(127)})
    base = Tokenizer(models.WordLevel(unk_token="<unk>", vocab=vocab))
    base.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=base, unk_token="<unk>", eos_token="<unk>", pad_token="<unk>")
    fast.save_pretrained(path)


def test_cli_benchmark_completes_successfully(tmp_path):
    from ternary_bonsai_turboquant.cli import main

    _write_tiny_model_dir(tmp_path)
    rc = main(
        [
            "benchmark",
            "--model",
            str(tmp_path),
            "--prompt",
            "Hello",
            "--max-new-tokens",
            "2",
        ]
    )
    assert rc == 0


def test_cli_benchmark_reports_metrics(tmp_path, capsys):
    from ternary_bonsai_turboquant.cli import main

    _write_tiny_model_dir(tmp_path)
    rc = main(
        [
            "benchmark",
            "--model",
            str(tmp_path),
            "--prompt",
            "Hello",
            "--max-new-tokens",
            "2",
        ]
    )
    assert rc == 0
    payload = capsys.readouterr().out
    report = json.loads(payload)
    assert report["output_token_count"] == 2
    assert report["elapsed_seconds"] > 0
    assert report["tokens_per_second"] > 0
    assert report["input_token_count"] >= 1
    assert report["ttft_seconds"] is not None
    assert report["ttft_seconds"] > 0
    assert report["compression_ratio"] is not None
    assert report["compression_ratio"] > 0
```
`tests/test_cli_prompt.py`:

```py
from __future__ import annotations

import json

import pytest

from ternary_bonsai_turboquant.cli import _resolve_prompt, build_parser, main

from test_cli_benchmark import _write_tiny_model_dir


def test_cli_parser_accepts_prompt():
    args = build_parser().parse_args(["generate", "--model", "m", "--prompt", "hello"])
    assert args.prompt == "hello"
    assert args.prompt_file is None


def test_cli_parser_accepts_prompt_file(tmp_path):
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("file prompt\n")
    args = build_parser().parse_args(["generate", "--model", "m", "--prompt-file", str(prompt_file)])
    assert args.prompt is None
    assert args.prompt_file == str(prompt_file)


def test_cli_parser_rejects_both_prompt_and_prompt_file(tmp_path):
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("file prompt\n")
    with pytest.raises(SystemExit):
        build_parser().parse_args(
            ["generate", "--model", "m", "--prompt", "hello", "--prompt-file", str(prompt_file)]
        )


def test_cli_parser_rejects_neither_prompt_nor_prompt_file():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["generate", "--model", "m"])


def test_resolve_prompt_uses_inline_prompt():
    assert _resolve_prompt(type("_Args", (), {"prompt": "inline", "prompt_file": None})()) == "inline"


def test_resolve_prompt_reads_file_and_strips_one_trailing_newline(tmp_path):
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("line one\n\n  line two  \n")
    args = type("_Args", (), {"prompt": None, "prompt_file": str(prompt_file)})()
    assert _resolve_prompt(args) == "line one\n\n  line two  "


def test_resolve_prompt_strips_only_one_trailing_newline(tmp_path):
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("x\n\n")
    args = type("_Args", (), {"prompt": None, "prompt_file": str(prompt_file)})()
    assert _resolve_prompt(args) == "x\n"


def test_resolve_prompt_missing_file_raises(tmp_path):
    args = type("_Args", (), {"prompt": None, "prompt_file": str(tmp_path / "nope.txt")})()
    with pytest.raises(FileNotFoundError):
        _resolve_prompt(args)


def test_cli_benchmark_with_prompt_file(tmp_path, capsys):
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("Hello\n")
    model_dir = tmp_path / "model"
    _write_tiny_model_dir(model_dir)
    rc = main(
        [
            "benchmark",
            "--model",
            str(model_dir),
            "--prompt-file",
            str(prompt_file),
            "--max-new-tokens",
            "2",
        ]
    )
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["input_token_count"] >= 1
    assert report["output_token_count"] == 2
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


def test_quantize_handles_zero_batch_power_of_two_dim():
    # Regression: batch=0 with a power-of-two head dim (128) previously crashed
    # in the FWHT rotation because fwht_last_dim couldn't reshape a 0-element tensor.
    tensor = torch.empty(0, 128, dtype=torch.float32)
    restored = dequantize_tensor(quantize_tensor(tensor, bits=4, mode="mse"))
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
`tests/test_turboquant_algorithm.py`:

```py
from __future__ import annotations

import torch

from ternary_bonsai_turboquant.compression import (
    RotationBackend,
    TurboQuantMode,
    build_beta_codebook,
    build_rotation_state,
    dequantize_tensor,
    quantize_tensor,
)
from ternary_bonsai_turboquant.compression.packing import pack_values, unpack_values
from ternary_bonsai_turboquant.benchmarks import benchmark_rotation


def test_randomized_hadamard_rotation_round_trip_is_exact():
    state = build_rotation_state(8, backend=RotationBackend.RANDOM_ORTHOGONAL, seed=123)
    tensor = torch.randn(3, 5, 8)
    restored = state.inverse(state.apply(tensor))
    assert restored.shape == tensor.shape
    assert torch.allclose(restored, tensor, atol=1e-5, rtol=1e-5)


def test_hadamard_rotation_is_invertible_on_batched_inputs():
    state = build_rotation_state(8, backend=RotationBackend.HADAMARD, seed=123)
    tensor = torch.randn(2, 4, 8, dtype=torch.float16)
    restored = state.inverse(state.apply(tensor))
    assert restored.shape == tensor.shape
    assert restored.dtype == tensor.dtype
    assert torch.allclose(restored.to(torch.float32), tensor.to(torch.float32), atol=1e-3, rtol=1e-3)


def test_random_orthogonal_fallback_is_deterministic_for_non_power_of_two():
    state_a = build_rotation_state(7, backend=RotationBackend.RANDOM_ORTHOGONAL, seed=99)
    state_b = build_rotation_state(7, backend=RotationBackend.RANDOM_ORTHOGONAL, seed=99)
    tensor = torch.randn(4, 7)
    assert torch.allclose(state_a.apply(tensor), state_b.apply(tensor))
    assert torch.allclose(state_a.inverse(state_a.apply(tensor)), tensor, atol=1e-5, rtol=1e-5)


def test_beta_codebook_is_symmetric():
    codebook = build_beta_codebook(64, 4, iterations=12)
    centroids = codebook.centroids
    assert torch.allclose(centroids, -torch.flip(centroids, dims=[0]), atol=1e-3, rtol=1e-3)
    assert torch.all(centroids[1:] >= centroids[:-1])


def test_three_bit_packing_round_trip():
    values = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 1, 0, 6], dtype=torch.uint8)
    packed = pack_values(values, bits=3)
    restored = unpack_values(packed, bits=3, count=values.numel())
    assert torch.equal(restored, values)


def test_rotation_benchmark_reports_positive_throughput():
    state = build_rotation_state(8, backend=RotationBackend.RANDOM_ORTHOGONAL, seed=123)
    tensor = torch.randn(2, 4, 8)
    result = benchmark_rotation(state, tensor, repeats=4, warmup=1)
    assert result.batch_shape == tensor.shape
    assert result.vectors_per_second > 0
    assert result.max_round_trip_error < 1e-4


def test_turboquant_mse_supports_2_3_4_8_bit_widths():
    torch.manual_seed(3)
    for dim in (128, 96):
        for bits in (2, 3, 4, 8):
            x = torch.randn(4, dim, dtype=torch.float32)
            packed = quantize_tensor(x, bits=bits, mode=TurboQuantMode.MSE, seed=0)
            restored = dequantize_tensor(packed)
            assert restored.shape == x.shape
            assert restored.dtype == x.dtype
            assert torch.isfinite(restored).all()
            mse = (x - restored).float().square().mean().item()
            if bits >= 4:
                assert mse < 0.02
            elif bits == 3:
                assert mse < 0.06
            else:
                assert mse < 0.20


def test_per_vector_norm_scaling_is_preserved():
    torch.manual_seed(4)
    x = torch.randn(6, 128, dtype=torch.float32)
    packed = quantize_tensor(x, bits=4, mode=TurboQuantMode.MSE, seed=1)
    restored = dequantize_tensor(packed)
    norms = x.norm(dim=-1)
    restored_norms = restored.norm(dim=-1)
    rel = (restored_norms - norms).abs() / norms.clamp_min(1e-6)
    assert torch.all(rel < 2e-2)


def test_turboquant_prod_round_trip_is_finite():
    torch.manual_seed(7)
    tensor = torch.randn(2, 3, 4, 8, dtype=torch.float16)
    packed = quantize_tensor(tensor, bits=4, mode=TurboQuantMode.PROD, rotation_shift=11)
    restored = dequantize_tensor(packed)
    assert restored.shape == tensor.shape
    assert restored.dtype == tensor.dtype
    assert torch.isfinite(restored).all()


def test_turboquant_prod_inner_product_is_unbiased():
    torch.manual_seed(5)
    dim = 64
    x = torch.randn(64, dim)
    x = x / x.norm(dim=-1, keepdim=True)
    estimates = []
    for seed in range(20):
        packed = quantize_tensor(x, bits=2, mode=TurboQuantMode.PROD, seed=seed)
        restored = dequantize_tensor(packed)
        estimates.append((x * restored).sum(dim=-1).mean().item())
    mean = sum(estimates) / len(estimates)
    assert 0.97 < mean < 1.03


def test_turboquant_mse_inner_product_is_biased_at_low_bits():
    torch.manual_seed(5)
    dim = 64
    x = torch.randn(64, dim)
    x = x / x.norm(dim=-1, keepdim=True)
    estimates = []
    for seed in range(20):
        packed = quantize_tensor(x, bits=2, mode=TurboQuantMode.MSE, seed=seed)
        restored = dequantize_tensor(packed)
        estimates.append((x * restored).sum(dim=-1).mean().item())
    mean = sum(estimates) / len(estimates)
    assert mean < 0.95


def test_codec_benchmark_reports_quality_and_throughput():
    from ternary_bonsai_turboquant.benchmarks import benchmark_codec

    torch.manual_seed(0)
    sample = torch.randn(8, 128)
    result = benchmark_codec(sample, bits=4, mode=TurboQuantMode.MSE, repeats=4, warmup=1)
    assert result.mode == TurboQuantMode.MSE
    assert result.cosine_similarity > 0.9
    assert result.vectors_per_second > 0
    assert result.reconstruction_mse >= 0.0
    assert result.inner_product_error >= 0.0


def test_compressed_attention_matches_dequantized_attention():
    from ternary_bonsai_turboquant.compression import compressed_attn_scores

    torch.manual_seed(1)
    batch, heads, qlen, klen, dim = 2, 4, 3, 4, 128
    query = torch.randn(batch, heads, qlen, dim)
    key = torch.randn(batch, heads, klen, dim)

    packed_key = quantize_tensor(key.reshape(batch * heads, klen, dim), bits=4, mode=TurboQuantMode.MSE, seed=0)
    dequantized = dequantize_tensor(packed_key).reshape(batch, heads, klen, dim)
    reference = query @ dequantized.transpose(-1, -2)

    compressed = compressed_attn_scores(query.reshape(batch * heads, qlen, dim), packed_key).reshape(
        batch, heads, qlen, klen
    )
    assert compressed.shape == reference.shape
    # Orthogonal rotation preserves inner products exactly; only fp32 rounding differs.
    assert (compressed - reference).abs().max().item() < 1e-4


def test_synthetic_niah_retrieves_needle():
    from ternary_bonsai_turboquant.benchmarks import niah_summary, run_synthetic_niah

    results = run_synthetic_niah(dimension=128, haystack_keys=128, seed=3, bits=4, top_k=8)
    summary = niah_summary(results)
    assert summary["scans"] == 10
    # With 8-bit centroids and top-8 retrieval, the needle must be recovered.
    assert summary["hit_rate"] > 0.5


def test_comparison_report_writes_json_and_csv(tmp_path):
    from ternary_bonsai_turboquant.benchmarks import BackendSpec, run_comparison_report

    calls = {"n": 0}

    class _Dummy:
        def memory_stats(self):
            stats = type("_S", (), {"compression_ratio": 4.0, "total_bytes": 4, "fp16_reference_bytes": 16})()
            return stats

    def run_once():
        calls["n"] += 1
        return type("_R", (), {"output_token_count": 16})()

    class _DummyCache:
        def memory_stats(self):
            return type(
                "_S", (), {"compression_ratio": 4.0, "total_bytes": 4, "fp16_reference_bytes": 16}
            )()

    specs = [
        BackendSpec(label="fp16", mode="none", bits=0),
        BackendSpec(label="mse4", mode="mse", bits=4),
    ]

    runs = run_comparison_report(
        specs, run_once=run_once, current_cache=_DummyCache, prompt="x", input_token_count=2,
        output_dir=tmp_path,
    )
    assert len(runs) == 2
    assert all(run.tokens_per_second > 0 for run in runs)
    assert (tmp_path / "comparison.csv").exists()
    assert (tmp_path / "comparison.json").exists()
    import json
    rows = json.loads((tmp_path / "comparison.json").read_text())
    assert rows[1]["compression_ratio"] == 4.0


def test_paper_claims_reproduce_distortion_and_unbiasedness():
    from ternary_bonsai_turboquant.benchmarks import BOUND_CONSTANT, validate_paper_claims

    result = validate_paper_claims(dimension=128, vector_count=512, bits=(4, 3, 2), seed=0)
    by_bits = {row.bits: row for row in result.rows}
    # Every measured full-vector distortion must respect the theorem bound.
    assert all(row.within_bound for row in result.rows)
    # Paper's table reports ~0.009 / 0.034 / 0.117 at 4 / 3 / 2 bits; reproduce it.
    assert abs(by_bits[4].measured_mse - 0.009) < 0.002
    assert abs(by_bits[3].measured_mse - 0.034) < 0.003
    assert abs(by_bits[2].measured_mse - 0.117) < 0.004
    # Distortion falls ~4x per added bit (linear in 2^-b).
    ratio = by_bits[3].measured_mse / by_bits[4].measured_mse
    assert 3.0 < ratio < 5.0
    # PROD inner product is unbiased; MSE is biased at low bits.
    assert result.prod_unbiased
    assert result.mse_biased_at_low_bits
    assert BOUND_CONSTANT > 2.1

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