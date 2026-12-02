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
        key_bits: int | None = None,
        value_bits: int | None = None,
        rotation_backend: RotationBackend = RotationBackend.RANDOM_ORTHOGONAL,
        seed: int = 0,
        residual_length: int = 128,
        sink_tokens: int = 4,
        sliding_window: int | None = None,
        offloading: bool = False,
        offload_only_non_sliding: bool = True,
        allocator: TurboQuantCacheAllocator | None = None,
        defer_materialization: bool = False,
    ):
        if config is None and num_layers is None:
            raise ValueError("Provide either config or num_layers.")
        if num_layers is None:
            num_layers = _infer_num_layers(config)
        if sliding_window is None and config is not None:
            text_config = config.get_text_config(decoder=True) if hasattr(config, "get_text_config") else config
            sliding_window = getattr(text_config, "sliding_window", None)
            if sliding_window is not None and not getattr(text_config, "use_sliding_window", True):
                sliding_window = None
            if sliding_window is None:
                sliding_window = getattr(text_config, "attention_chunk_size", None)

        self.allocator = allocator or TurboQuantCacheAllocator(
            bits=bits,
            mode=mode,
            key_bits=key_bits,
            value_bits=value_bits,
            rotation_backend=rotation_backend,
            seed=seed,
            residual_length=residual_length,
            sink_tokens=sink_tokens,
            sliding_window=sliding_window,
        )
        self.bits = bits
        self.mode = mode
        self.key_bits = key_bits
        self.value_bits = value_bits
        self.rotation_backend = rotation_backend
        self.seed = seed
        self.residual_length = residual_length
        self.sink_tokens = sink_tokens
        self.sliding_window = sliding_window
        self.defer_materialization = defer_materialization
        layers = [
            TurboQuantCacheLayer(
                bits=self.allocator.bits,
                mode=self.allocator.mode,
                rotation_backend=self.allocator.rotation_backend,
                seed=self.allocator.layer_seed(layer_idx),
                key_bits=self.allocator.key_bits,
                value_bits=self.allocator.value_bits,
                residual_length=self.allocator.residual_length,
                sink_tokens=self.allocator.sink_tokens,
                sliding_window=self.allocator.sliding_window,
                layer_idx=layer_idx,
                defer_materialization=defer_materialization,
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
        key_bits: int | None = None,
        value_bits: int | None = None,
        rotation_backend: RotationBackend = RotationBackend.RANDOM_ORTHOGONAL,
        seed: int = 0,
        residual_length: int = 128,
        sink_tokens: int = 4,
        sliding_window: int | None = None,
        offloading: bool = False,
        offload_only_non_sliding: bool = True,
        defer_materialization: bool = False,
    ) -> "TurboQuantCache":
        return cls(
            config=config,
            bits=bits,
            mode=mode,
            key_bits=key_bits,
            value_bits=value_bits,
            rotation_backend=rotation_backend,
            seed=seed,
            residual_length=residual_length,
            sink_tokens=sink_tokens,
            sliding_window=sliding_window,
            offloading=offloading,
            offload_only_non_sliding=offload_only_non_sliding,
            defer_materialization=defer_materialization,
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
