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