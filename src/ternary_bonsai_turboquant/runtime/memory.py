from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import csv
import resource
import sys
import threading
import time
from typing import Any

import torch

from ..cache import TurboQuantCache
from .benchmark import MemorySnapshot, capture_memory_snapshot


def model_weights_bytes(model: torch.nn.Module) -> int:
    """Total bytes owned by the model's parameters (deduplicated)."""
    seen: set[int] = set()
    total = 0
    for param in model.parameters():
        if id(param) in seen:
            continue
        seen.add(id(param))
        total += int(param.numel()) * param.element_size()
    return total


def _bytes_to_mb(value: int | float | None) -> float | None:
    if value is None:
        return None
    return float(value) / (1024.0 ** 2)


def config_kv_bytes(
    model: torch.nn.Module,
    config: Any,
    sequence_length: int,
) -> tuple[int, int]:
    """FP16 KV capacity for the full ``sequence_length`` from the model config.

    Returns ``(fp16_bytes, turboquant_bytes)``. When TurboQuant is active the
    turboquant bytes are filled from the live cache elsewhere; here only the
    FP16 reference is computed (codec/packing overhead is ignored for the FP16
    baseline since FP16 KV is the uncompressed reference).
    """
    text_config = config.get_text_config(decoder=True) if hasattr(config, "get_text_config") else config
    num_layers = (
        getattr(text_config, "num_hidden_layers", None)
        or getattr(text_config, "n_layer", None)
        or getattr(text_config, "num_layers", 1)
    )
    num_kv_heads = (
        getattr(text_config, "num_key_value_heads", None)
        or getattr(text_config, "num_key_value_heads", None)
        or getattr(text_config, "num_attention_heads", None)
    )
    hidden_size = getattr(text_config, "hidden_size", None) or getattr(text_config, "n_embd", 1)
    num_heads = getattr(text_config, "num_attention_heads", 1)
    head_dim = hidden_size // num_heads if num_heads else 1
    # KV tensors are fp16 (2 bytes) after the 2024 quantization convention.
    fp16_bytes = int(num_layers * num_kv_heads * sequence_length * head_dim * 2 * 2)
    return fp16_bytes, 0


def measure_memory_breakdown(
    model: torch.nn.Module,
    config: Any,
    cache: TurboQuantCache | None,
    sequence_length: int,
    *,
    reset_peak: bool = True,
) -> dict[str, Any]:
    """Build a model-aware memory breakdown for a completed generation.

    Weights are counted from parameters; KV-cache from the TurboQuant cache (or
    an FP16 config projection when no cache is active); activations are inferred
    as the CUDA allocation delta above weights + kv after generation.
    """
    if reset_peak and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    snapshot = capture_memory_snapshot()
    weights_mb = _bytes_to_mb(model_weights_bytes(model))

    fp16_kv_bytes = 0
    turboquant_kv_bytes = 0
    ratio = 1.0
    if cache is not None:
        stats = cache.memory_stats()
        fp16_kv_bytes = int(stats.fp16_reference_bytes)
        turboquant_kv_bytes = int(stats.total_bytes)
        ratio = stats.compression_ratio
    else:
        fp16_kv_bytes, _ = config_kv_bytes(model, config, sequence_length)

    kv_cache_mb = _bytes_to_mb(turboquant_kv_bytes if cache is not None else fp16_kv_bytes)

    allocated_mb = snapshot.cuda_allocated_mb
    reserved_mb = snapshot.cuda_reserved_mb
    peak_allocated = snapshot.cuda_peak_allocated_mb
    activation_bytes = 0.0
    if weights_mb is not None and allocated_mb is not None:
        baseline = weights_mb + (kv_cache_mb if kv_cache_mb else 0.0)
        activation_bytes = max(0.0, (allocated_mb - baseline))

    memory_saved_pct = None
    if fp16_kv_bytes > 0 and turboquant_kv_bytes > 0:
        memory_saved_pct = float((fp16_kv_bytes - turboquant_kv_bytes) / fp16_kv_bytes * 100.0)

    return {
        "weights_mb": weights_mb,
        "kv_cache_mb": kv_cache_mb,
        "activation_mb": activation_bytes,
        "cuda_allocated_mb": allocated_mb,
        "cuda_reserved_mb": reserved_mb,
        "cuda_peak_allocated_mb": peak_allocated,
        "cuda_peak_reserved_mb": snapshot.cuda_peak_reserved_mb,
        "rss_mb": snapshot.rss_mb,
        "turboquant_kv_bytes": turboquant_kv_bytes,
        "fp16_kv_bytes": fp16_kv_bytes,
        "compression_ratio": ratio,
        "memory_saved_pct": memory_saved_pct,
    }


@dataclass(slots=True)
class MemorySample:
    elapsed_seconds: float
    rss_mb: float
    cuda_allocated_mb: float | None
    cuda_reserved_mb: float | None


class MemoryMonitor:
    """Record CUDA/RSS memory snapshots on a background thread."""

    def __init__(self, interval_seconds: float = 0.01):
        self.interval_seconds = interval_seconds
        self.samples: list[MemorySample] = []
        self._start_time: float | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._start_time is not None:
            return
        self._start_time = time.perf_counter()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        assert self._start_time is not None
        while not self._stop_event.is_set():
            elapsed = time.perf_counter() - self._start_time
            snapshot = capture_memory_snapshot()
            self.samples.append(
                MemorySample(
                    elapsed_seconds=round(elapsed, 6),
                    rss_mb=snapshot.rss_mb or 0.0,
                    cuda_allocated_mb=snapshot.cuda_allocated_mb,
                    cuda_reserved_mb=snapshot.cuda_reserved_mb,
                )
            )
            self._stop_event.wait(self.interval_seconds)

    def stop(self) -> None:
        if self._start_time is None:
            return
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(self.interval_seconds * 10, 0.1))
        self._thread = None
        self._start_time = None

    def to_csv(self, path: str | Path) -> None:
        """Persist the recorded timeline as CSV (elapsed,rss_mb,alloc,reserve)."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with Path(path).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["elapsed_seconds", "rss_mb", "cuda_allocated_mb", "cuda_reserved_mb"],
            )
            writer.writeheader()
            for sample in self.samples:
                writer.writerow({"elapsed_seconds": sample.elapsed_seconds, "rss_mb": sample.rss_mb, "cuda_allocated_mb": sample.cuda_allocated_mb, "cuda_reserved_mb": sample.cuda_reserved_mb})

    def summary(self) -> dict[str, float | None]:
        if not self.samples:
            return {"duration_seconds": 0.0, "max_cuda_allocated_mb": None, "max_cuda_reserved_mb": None, "max_rss_mb": 0.0}
        alloc = [s.cuda_allocated_mb for s in self.samples if s.cuda_allocated_mb is not None]
        reserve = [s.cuda_reserved_mb for s in self.samples if s.cuda_reserved_mb is not None]
        return {
            "duration_seconds": self.samples[-1].elapsed_seconds,
            "max_cuda_allocated_mb": max(alloc) if alloc else None,
            "max_cuda_reserved_mb": max(reserve) if reserve else None,
            "max_rss_mb": max(s.rss_mb for s in self.samples),
        }