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
