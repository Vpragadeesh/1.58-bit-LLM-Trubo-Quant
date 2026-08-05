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
