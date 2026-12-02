from __future__ import annotations

import torch

from .cpu import apply_randomized_hadamard, inverse_randomized_hadamard


def cuda_is_available() -> bool:
    """Return whether the current runtime can execute CUDA kernels."""

    return torch.cuda.is_available()


def apply_randomized_hadamard_cuda(
    tensor: torch.Tensor,
    *,
    signs: torch.Tensor,
    permutation: torch.Tensor | None = None,
) -> torch.Tensor:
    """CUDA implementation hook for the TurboQuant rotation."""

    return apply_randomized_hadamard(tensor, signs=signs, permutation=permutation)


def inverse_randomized_hadamard_cuda(
    tensor: torch.Tensor,
    *,
    signs: torch.Tensor,
    permutation: torch.Tensor | None = None,
) -> torch.Tensor:
    """CUDA implementation hook for the inverse TurboQuant rotation."""

    return inverse_randomized_hadamard(tensor, signs=signs, permutation=permutation)


def compressed_attn_scores_cuda(
    query: torch.Tensor,
    code_indices: torch.Tensor,
    per_vector_scale: torch.Tensor,
    centroids: torch.Tensor,
    rotation_state,
) -> torch.Tensor:
    """CUDA hook for compressed-domain attention scores.

    The gather and matmul execute on CUDA tensors via PyTorch; this hook is the future
    insertion point for a custom CUDA extension fusing centroid lookup + attention.
    """

    from .cpu import compressed_attn_scores

    return compressed_attn_scores(query, code_indices, per_vector_scale, centroids, rotation_state)



def compressed_attn_values_cuda(weights, code_indices, per_vector_scale, centroids):
    from .cpu import compressed_attn_values

    return compressed_attn_values(weights, code_indices, per_vector_scale, centroids)
