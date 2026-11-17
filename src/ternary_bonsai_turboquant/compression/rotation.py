from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import torch

from ..kernels.cpu import apply_randomized_hadamard as _cpu_apply_randomized_hadamard
from ..kernels.cpu import inverse_randomized_hadamard as _cpu_inverse_randomized_hadamard
from ..kernels.triton import apply_randomized_hadamard_triton as _triton_apply_randomized_hadamard
from ..kernels.triton import has_triton
from ..kernels.triton import inverse_randomized_hadamard_triton as _triton_inverse_randomized_hadamard
from ..kernels.cuda import apply_randomized_hadamard_cuda as _cuda_apply_randomized_hadamard
from ..kernels.cuda import inverse_randomized_hadamard_cuda as _cuda_inverse_randomized_hadamard


class RotationBackend(str, Enum):
    """Supported orthogonal rotation backends."""

    IDENTITY = "identity"
    RANDOM_ORTHOGONAL = "random_orthogonal"
    HADAMARD = "hadamard"


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _structured_forward(tensor: torch.Tensor, signs: torch.Tensor, permutation: torch.Tensor | None) -> torch.Tensor:
    """Dispatch the structured rotation to the best available backend."""

    if tensor.device.type == "cuda":
        if has_triton():
            return _triton_apply_randomized_hadamard(tensor, signs=signs, permutation=permutation)
        return _cuda_apply_randomized_hadamard(tensor, signs=signs, permutation=permutation)
    return _cpu_apply_randomized_hadamard(tensor, signs=signs, permutation=permutation)


def _structured_inverse(tensor: torch.Tensor, signs: torch.Tensor, permutation: torch.Tensor | None) -> torch.Tensor:
    """Invert the structured rotation using the matching backend hook."""

    if tensor.device.type == "cuda":
        if has_triton():
            return _triton_inverse_randomized_hadamard(tensor, signs=signs, permutation=permutation)
        return _cuda_inverse_randomized_hadamard(tensor, signs=signs, permutation=permutation)
    return _cpu_inverse_randomized_hadamard(tensor, signs=signs, permutation=permutation)


@dataclass(slots=True)
class RotationState:
    """Reusable orthogonal transform used by TurboQuant."""

    backend: RotationBackend
    dimension: int
    seed: int = 0
    matrix: torch.Tensor | None = None
    signs: torch.Tensor | None = None
    permutation: torch.Tensor | None = None

    def to(self, device: torch.device | str) -> "RotationState":
        return RotationState(
            backend=self.backend,
            dimension=self.dimension,
            seed=self.seed,
            matrix=self.matrix.to(device) if self.matrix is not None else None,
            signs=self.signs.to(device) if self.signs is not None else None,
            permutation=self.permutation.to(device) if self.permutation is not None else None,
        )

    def apply(self, tensor: torch.Tensor) -> torch.Tensor:
        """Apply the forward orthogonal transform to the last dimension."""

        if tensor.shape[-1] != self.dimension:
            raise ValueError(f"Expected last dimension {self.dimension}, got {tensor.shape[-1]}.")
        if self.backend is RotationBackend.IDENTITY:
            return tensor
        if self.matrix is not None:
            flat = tensor.reshape(-1, self.dimension)
            rotated = flat @ self.matrix.T.to(dtype=flat.dtype, device=flat.device)
            return rotated.reshape(tensor.shape)
        if self.signs is None:
            raise RuntimeError("Structured rotation state is missing signs.")
        return _structured_forward(tensor, self.signs, self.permutation)

    def inverse(self, tensor: torch.Tensor) -> torch.Tensor:
        """Apply the inverse orthogonal transform to the last dimension."""

        if tensor.shape[-1] != self.dimension:
            raise ValueError(f"Expected last dimension {self.dimension}, got {tensor.shape[-1]}.")
        if self.backend is RotationBackend.IDENTITY:
            return tensor
        if self.matrix is not None:
            flat = tensor.reshape(-1, self.dimension)
            unrotated = flat @ self.matrix.to(dtype=flat.dtype, device=flat.device)
            return unrotated.reshape(tensor.shape)
        if self.signs is None:
            raise RuntimeError("Structured rotation state is missing signs.")
        return _structured_inverse(tensor, self.signs, self.permutation)


def build_rotation_state(
    dimension: int,
    *,
    backend: RotationBackend = RotationBackend.RANDOM_ORTHOGONAL,
    seed: int = 0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> RotationState:
    """Construct a deterministic orthogonal transform for a given dimension.

    TurboQuant benefits from an orthogonal transform that spreads each channel's
    mass across all coordinates before scalar quantization. When the head
    dimension is a power of two, a randomized Hadamard transform is used because
    it is orthogonal, invertible, batched, and cheaper than a dense matrix.
    """

    if dimension < 1:
        raise ValueError("dimension must be positive")

    device = torch.device(device)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)

    if backend is RotationBackend.IDENTITY:
        return RotationState(backend=backend, dimension=dimension, seed=seed)

    if _is_power_of_two(dimension):
        signs = torch.randint(0, 2, (dimension,), generator=generator, dtype=torch.int64)
        signs = torch.where(signs == 0, -torch.ones_like(signs), torch.ones_like(signs)).to(dtype=dtype)
        signs = signs.to(device=device)

        if backend is RotationBackend.RANDOM_ORTHOGONAL:
            permutation = torch.randperm(dimension, generator=generator, dtype=torch.int64).to(device=device)
        else:
            permutation = None

        # Precompute the dense operator M = P @ H @ diag(signs) once so that
        # apply/inverse are a single batched matmul instead of the multi-stage
        # FWHT butterfly (which allocates per stage and dominates decode cost).
        # H is symmetric and orthogonal, so inverse(x) = x @ M holds exactly.
        from ..kernels.cpu import fwht_last_dim as _fwht
        hadamard = _fwht(torch.eye(dimension, dtype=dtype))
        if permutation is not None:
            hadamard = hadamard.index_select(0, permutation.to("cpu"))
        dense = (hadamard * signs.to("cpu", dtype=dtype)).to(device=device, dtype=dtype)

        return RotationState(
            backend=backend,
            dimension=dimension,
            seed=seed,
            matrix=dense,
            signs=signs,
            permutation=permutation,
        )

    matrix = torch.randn(dimension, dimension, generator=generator, dtype=torch.float64)
    q, r = torch.linalg.qr(matrix)
    diag = torch.sign(torch.diagonal(r))
    diag = torch.where(diag == 0, torch.ones_like(diag), diag)
    q = q * diag
    return RotationState(
        backend=backend,
        dimension=dimension,
        seed=seed,
        matrix=q.to(device=device, dtype=dtype),
    )

