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
    """Simple resident/CUDA memory snapshot.

    The first five fields are always populated; the model-aware breakdown
    fields (weights/kv/activations) are populated by ``measure_memory_breakdown``
    and remain ``None`` for raw snapshots used elsewhere.
    """

    rss_mb: float | None
    cuda_allocated_mb: float | None
    cuda_reserved_mb: float | None
    cuda_peak_allocated_mb: float | None
    cuda_peak_reserved_mb: float | None
    weights_mb: float | None = None
    kv_cache_mb: float | None = None
    activation_mb: float | None = None
    turboquant_kv_bytes: int | None = None
    fp16_kv_bytes: int | None = None
    compression_ratio: float | None = None
    memory_saved_pct: float | None = None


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
    # Split-stage timing (prefill vs decode), populated when instrumented.
    prefill_seconds: float | None = None
    decode_seconds: float | None = None
    prefill_tokens_per_second: float | None = None
    decode_tokens_per_second: float | None = None
    total_tokens_per_second: float | None = None
    # Model-aware memory breakdown (populated when a model/cache is available).
    weights_mb: float | None = None
    kv_cache_mb: float | None = None
    activation_mb: float | None = None
    cuda_allocated_mb: float | None = None
    cuda_reserved_mb: float | None = None
    cuda_peak_allocated_mb: float | None = None
    cuda_peak_reserved_mb: float | None = None
    rss_mb: float | None = None
    turboquant_kv_bytes: int | None = None
    fp16_kv_bytes: int | None = None
    memory_saved_pct: float | None = None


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
    base_result = BenchmarkResult(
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
    breakdown = getattr(result, "memory_breakdown", None)
    if breakdown is not None:
        base_result.weights_mb = breakdown.get("weights_mb")
        base_result.kv_cache_mb = breakdown.get("kv_cache_mb")
        base_result.activation_mb = breakdown.get("activation_mb")
        base_result.cuda_allocated_mb = breakdown.get("cuda_allocated_mb")
        base_result.cuda_reserved_mb = breakdown.get("cuda_reserved_mb")
        base_result.cuda_peak_allocated_mb = breakdown.get("cuda_peak_allocated_mb")
        base_result.cuda_peak_reserved_mb = breakdown.get("cuda_peak_reserved_mb")
        base_result.rss_mb = breakdown.get("rss_mb")
        base_result.turboquant_kv_bytes = breakdown.get("turboquant_kv_bytes")
        base_result.fp16_kv_bytes = breakdown.get("fp16_kv_bytes")
        base_result.memory_saved_pct = breakdown.get("memory_saved_pct")
        if base_result.compression_ratio is None:
            base_result.compression_ratio = breakdown.get("compression_ratio")
    staged = getattr(result, "staged_timing", None)
    if staged is not None:
        base_result.prefill_seconds = staged.get("prefill_seconds")
        base_result.decode_seconds = staged.get("decode_seconds")
        base_result.prefill_tokens_per_second = staged.get("prefill_tokens_per_second")
        base_result.decode_tokens_per_second = staged.get("decode_tokens_per_second")
        base_result.total_tokens_per_second = staged.get("total_tokens_per_second")
    return base_result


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
        "weights_mb",
        "kv_cache_mb",
        "activation_mb",
        "cuda_allocated_mb",
        "cuda_reserved_mb",
        "cuda_peak_allocated_mb",
        "cuda_peak_reserved_mb",
        "rss_mb",
        "turboquant_kv_bytes",
        "fp16_kv_bytes",
        "memory_saved_pct",
        "prefill_seconds",
        "decode_seconds",
        "prefill_tokens_per_second",
        "decode_tokens_per_second",
        "total_tokens_per_second",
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
                    "weights_mb": result.weights_mb,
                    "kv_cache_mb": result.kv_cache_mb,
                    "activation_mb": result.activation_mb,
                    "cuda_allocated_mb": result.cuda_allocated_mb,
                    "cuda_reserved_mb": result.cuda_reserved_mb,
                    "cuda_peak_allocated_mb": result.cuda_peak_allocated_mb,
                    "cuda_peak_reserved_mb": result.cuda_peak_reserved_mb,
                    "rss_mb": result.rss_mb,
                    "turboquant_kv_bytes": result.turboquant_kv_bytes,
                    "fp16_kv_bytes": result.fp16_kv_bytes,
                    "memory_saved_pct": result.memory_saved_pct,
                    "prefill_seconds": result.prefill_seconds,
                    "decode_seconds": result.decode_seconds,
                    "prefill_tokens_per_second": result.prefill_tokens_per_second,
                    "decode_tokens_per_second": result.decode_tokens_per_second,
                    "total_tokens_per_second": result.total_tokens_per_second,
                }
            )
