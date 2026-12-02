from __future__ import annotations

import math

import torch


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _compute_dtype(dtype: torch.dtype) -> torch.dtype:
    if dtype in {torch.float16, torch.bfloat16}:
        return torch.float32
    return dtype


def fwht_last_dim(tensor: torch.Tensor) -> torch.Tensor:
    """Apply a normalized Fast Walsh-Hadamard Transform on the last dimension."""

    if tensor.ndim == 0:
        return tensor
    if tensor.numel() == 0:
        return tensor
    width = tensor.shape[-1]
    if not _is_power_of_two(width):
        raise ValueError("FWHT requires a power-of-two last dimension.")

    compute_dtype = _compute_dtype(tensor.dtype)
    work = tensor.to(dtype=compute_dtype).contiguous().clone()
    stride = 1
    while stride < width:
        work = work.reshape(*work.shape[:-1], -1, 2 * stride)
        left = work[..., :stride].clone()
        right = work[..., stride:].clone()
        work[..., :stride] = left + right
        work[..., stride:] = left - right
        work = work.reshape(*work.shape[:-2], -1)
        stride *= 2
    return (work / math.sqrt(width)).to(dtype=tensor.dtype)


def apply_randomized_hadamard(
    tensor: torch.Tensor,
    *,
    signs: torch.Tensor,
    permutation: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply a TurboQuant-style randomized Hadamard transform."""

    compute_dtype = _compute_dtype(tensor.dtype)
    work = tensor.to(dtype=compute_dtype) * signs.to(device=tensor.device, dtype=compute_dtype)
    work = fwht_last_dim(work)
    if permutation is not None:
        work = work.index_select(-1, permutation.to(device=tensor.device))
    return work.to(dtype=tensor.dtype)


def inverse_randomized_hadamard(
    tensor: torch.Tensor,
    *,
    signs: torch.Tensor,
    permutation: torch.Tensor | None = None,
) -> torch.Tensor:
    """Invert a TurboQuant-style randomized Hadamard transform."""

    compute_dtype = _compute_dtype(tensor.dtype)
    work = tensor.to(dtype=compute_dtype).clone()
    if permutation is not None:
        inverse_permutation = torch.argsort(permutation.to(device=tensor.device))
        work = work.index_select(-1, inverse_permutation)
    work = fwht_last_dim(work)
    return (work * signs.to(device=tensor.device, dtype=compute_dtype)).to(dtype=tensor.dtype)


def cpu_attn_scores(query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    """CPU fallback attention score computation preserved for compatibility."""

    return query @ key.transpose(-1, -2)


def compressed_attn_scores(
    query: torch.Tensor,
    code_indices: torch.Tensor,
    per_vector_scale: torch.Tensor,
    centroids: torch.Tensor,
    rotation_state,
) -> torch.Tensor:
    """Compute attention scores directly in the compressed (rotated) domain.

    The TurboQuant rotation is an orthogonal matrix ``R``, so inner products are
    preserved: ``<q, k> = <R @ q, R @ k>``. Keys are stored pre-rotation as code
    indices whose reconstruction is ``R.T @ centroid`` up to a per-vector norm.
    Attacking ``R @ q`` against the raw centroids therefore reproduces the scores of
    ``q @ k.T`` with ``k`` fully dequantized, while never materializing the
    reconstructed keys and never applying the inverse rotation.

    ``rotation_state`` is a :class:`RotationState` whose ``apply`` is called on the
    query once (a single structured rotation per query set, not per key).

    Arguments:
        query: ``(*, qlen, dim)`` in the original basis.
        code_indices: ``(*, klen, dim)`` integer centroid indices in the rotated basis.
        per_vector_scale: ``(*, klen)`` per-vector norm stored at encode time.
        centroids: ``(num_levels,)`` codebook centroids.
        rotation_state: object exposing ``apply(tensor)``.

    Returns:
        ``(*, qlen, klen)`` attention logits equal to ``query @ dequantized_keys.T``.
    """
    rotated_query = rotation_state.apply(query).to(device=code_indices.device, dtype=torch.float32)
    rotated_keys = centroids.to(device=code_indices.device, dtype=torch.float32)[code_indices.long()]
    rotated_keys = rotated_keys * per_vector_scale.unsqueeze(-1)
    return rotated_query @ rotated_keys.transpose(-1, -2)


def compressed_attn_values(
    weights: torch.Tensor,
    code_indices: torch.Tensor,
    per_vector_scale: torch.Tensor,
    centroids: torch.Tensor,
) -> torch.Tensor:
    """Weighted sum of compressed values in the rotated domain.

    ``weights`` is ``(*, qlen, klen)``; ``code_indices`` is ``(*, klen, dim)``.
    Returns ``(*, qlen, dim)`` in the rotated basis (caller applies inverse
    rotation once).
    """
    rotated_values = centroids.to(device=code_indices.device, dtype=torch.float32)[code_indices.long()]
    rotated_values = rotated_values * per_vector_scale.unsqueeze(-1).to(dtype=torch.float32)
    return weights.to(dtype=torch.float32) @ rotated_values.to(dtype=torch.float32)
