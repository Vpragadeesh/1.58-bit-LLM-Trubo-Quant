from __future__ import annotations

import math

import torch

from ..kernels.cuda import compressed_attn_scores_cuda
from ..kernels.triton import compressed_attn_scores_triton, has_triton
from .codec import PackedTensor, TurboQuantCodec
from .packing import unpack_values


def _dispatch_compressed_attn_scores(query, indices, scale, centroids, rotation_state):
    if query.device.type == "cuda":
        if has_triton():
            return compressed_attn_scores_triton(query, indices, scale, centroids, rotation_state)
        return compressed_attn_scores_cuda(query, indices, scale, centroids, rotation_state)

    from ..kernels.cpu import compressed_attn_scores

    return compressed_attn_scores(query, indices, scale, centroids, rotation_state)


def _unpack_codebook_indices(
    packed: PackedTensor,
    codec: TurboQuantCodec,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode packed centroid indices and per-vector scales in the rotated domain.

    This mirrors the prefix of :func:`dequantize_tensor` but stops before the inverse
    rotation: the returned indices index directly into ``codec.codebook.centroids`` in
    the rotated basis, which is all that attention scores need. Returns ``(indices, scale)``.
    """
    batch_shape = packed.shape[:-1]
    flat_count = math.prod(packed.shape)
    indices = unpack_values(
        packed.packed,
        codec.primary_bits,
        count=flat_count,
    ).reshape(*batch_shape, codec.dimension).to(device=device)
    scale = packed.scale.reshape(batch_shape).to(device=device, dtype=torch.float32)
    return indices, scale


def compressed_attn_scores(
    query: torch.Tensor,
    packed_key: PackedTensor,
    *,
    codec: TurboQuantCodec | None = None,
) -> torch.Tensor:
    """Compute attention scores from a compressed key prefix without dequantizing keys.

    This implements the "centroid-lookup attention" path: instead of decompressing the
    key chunk into float space and running ``query @ key.T``, it rotates the query into
    the TurboQuant basis (a single structured rotation) and scores against the raw
    codebook centroids of the stored keys. Because the rotation is orthogonal the scores
    match ``query @ dequantized_keys.T`` up to quantization, while never materializing the
    full keys and never running the inverse rotation per head.

    Args:
        query: ``(batch, num_heads, qlen, head_dim)`` in the original basis.
        packed_key: a packed key chunk as returned by :meth:`TurboQuantCodec.encode`
            (or :func:`quantize_tensor` in MSE mode).
        codec: the codec that produced ``packed_key``; defaults to ``packed_key.codec``.

    Returns:
        ``(batch, num_heads, qlen, klen)`` attention logits.
    """
    codec = codec or packed_key.codec
    if codec is None:
        raise ValueError("A TurboQuant codec is required to score a packed key.")
    if packed_key.mode != "mse":
        raise ValueError("compressed_attn_scores supports the MSE codec; dequantize PROD keys first.")
    indices, scale = _unpack_codebook_indices(packed_key, codec, device=query.device)
    return _dispatch_compressed_attn_scores(
        query,
        indices,
        scale,
        codec.codebook.centroids,
        codec.rotation_state,
    )