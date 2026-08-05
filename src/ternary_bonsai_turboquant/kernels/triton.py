from __future__ import annotations

import torch

from .cpu import apply_randomized_hadamard, inverse_randomized_hadamard


def has_triton() -> bool:
    """Return whether Triton is installed and importable."""

    try:
        import triton  # noqa: F401

        return True
    except Exception:
        return False


def apply_randomized_hadamard_triton(
    tensor: torch.Tensor,
    *,
    signs: torch.Tensor,
    permutation: torch.Tensor | None = None,
) -> torch.Tensor:
    """Triton implementation hook for the TurboQuant rotation."""

    return apply_randomized_hadamard(tensor, signs=signs, permutation=permutation)


def inverse_randomized_hadamard_triton(
    tensor: torch.Tensor,
    *,
    signs: torch.Tensor,
    permutation: torch.Tensor | None = None,
) -> torch.Tensor:
    """Triton implementation hook for the inverse TurboQuant rotation."""

    return inverse_randomized_hadamard(tensor, signs=signs, permutation=permutation)


def compressed_attn_scores_triton(
    query: torch.Tensor,
    code_indices: torch.Tensor,
    per_vector_scale: torch.Tensor,
    centroids: torch.Tensor,
    rotation_state,
) -> torch.Tensor:
    """Triton hook for compressed-domain attention scores.

    Runs on the same tensors as the CPU kernel (the codebook gather and matmul are
    already accelerator-friendly PyTorch ops); the hook exists so a future
    ``@triton.jit`` fused centroid-lookup+matmul can slot in without callers changing.
    """

    from .cpu import compressed_attn_scores

    return compressed_attn_scores(query, code_indices, per_vector_scale, centroids, rotation_state)

