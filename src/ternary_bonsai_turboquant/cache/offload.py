from __future__ import annotations

from dataclasses import dataclass

import torch

from ..compression import PackedTensor


@dataclass(slots=True)
class OffloadPolicy:
    """Policy controlling cache offload behavior."""

    enabled: bool = False
    offload_only_non_sliding: bool = True


def move_packed_tensor(
    packed: PackedTensor,
    device: torch.device | str,
    *,
    codec=None,
) -> PackedTensor:
    """Move a packed tensor and its metadata to a target device."""

    device = torch.device(device)
    return PackedTensor(
        packed=packed.packed.to(device=device),
        scale=packed.scale.to(device=device),
        shape=packed.shape,
        bits=packed.bits,
        rotation_shift=packed.rotation_shift,
        original_dtype=packed.original_dtype,
        mode=packed.mode,
        residual_scale=packed.residual_scale.to(device=device) if packed.residual_scale is not None else None,
        aux_packed=packed.aux_packed.to(device=device) if packed.aux_packed is not None else None,
        codec=codec if codec is not None else packed.codec,
    )
