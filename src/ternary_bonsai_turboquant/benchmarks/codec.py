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