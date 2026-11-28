from __future__ import annotations

from dataclasses import dataclass

from ..compression import RotationBackend, TurboQuantMode


@dataclass(slots=True)
class TurboQuantCacheAllocator:
    """Factory for layer-specific cache state."""

    bits: int = 4
    mode: str = TurboQuantMode.MSE
    key_bits: int | None = None
    value_bits: int | None = None
    rotation_backend: RotationBackend = RotationBackend.RANDOM_ORTHOGONAL
    seed: int = 0
    residual_length: int = 128
    sink_tokens: int = 4
    sliding_window: int | None = None

    def layer_seed(self, layer_idx: int) -> int:
        return self.seed + 7919 * layer_idx
