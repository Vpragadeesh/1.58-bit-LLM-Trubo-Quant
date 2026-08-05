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

