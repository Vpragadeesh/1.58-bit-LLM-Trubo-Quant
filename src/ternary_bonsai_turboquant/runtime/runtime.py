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
            key_bits=self.config.key_bits,
            value_bits=self.config.value_bits,
            rotation_backend=self.config.rotation_backend,
            seed=self.config.rotation_shift,
            residual_length=self.config.residual_length,
            sink_tokens=self.config.sink_tokens,
            sliding_window=self.config.sliding_window,
            defer_materialization=self.config.use_compressed_attention,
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
