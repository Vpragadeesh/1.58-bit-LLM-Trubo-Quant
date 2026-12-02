from __future__ import annotations

import math

import torch

from ..kernels.cuda import compressed_attn_scores_cuda, compressed_attn_values_cuda
from ..kernels.triton import (
    compressed_attn_scores_packed_triton,
    compressed_attn_scores_triton,
    compressed_attn_values_packed_triton,
    compressed_attn_values_triton,
    has_triton,
)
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


def _layer_attention_cache(layer, device):
    """Return device-resident fp32 codebook centroids for this layer.

    The cache is keyed by codec identity and device so a rebuilt codec (for
    example after a device change) invalidates it automatically. This keeps the
    decode loop free of per-step ``.to(device)`` conversions.
    """

    key_codec = layer.codec
    value_codec = layer.value_codec
    cache_key = (
        id(key_codec),
        id(value_codec),
        device.type,
        device.index,
    )
    cached = getattr(layer, "_tbq_attention_cache", None)
    if cached is not None and cached[0] == cache_key:
        return cached[1]

    key_centroids = key_codec.codebook.centroids.to(device=device, dtype=torch.float32)
    value_centroids = value_codec.codebook.centroids.to(device=device, dtype=torch.float32)
    layer._tbq_attention_cache = (cache_key, (key_centroids, value_centroids))
    return key_centroids, value_centroids


def _apply_attention_mask(
    logits: torch.Tensor,
    attention_mask: torch.Tensor | None,
    batch_size: int,
    q_len: int,
    total_k: int,
) -> torch.Tensor:
    if attention_mask is None:
        return logits
    am = attention_mask
    if am.dim() == 4:
        if am.shape[2] == 1 and q_len != 1:
            am = am.expand(-1, -1, q_len, -1)
    elif am.dim() == 2:
        am = am.view(batch_size, 1, 1, total_k)
    else:
        return logits
    if am.dtype == torch.bool:
        return logits.masked_fill(~am, float("-inf"))
    return logits + am.to(torch.float32)


def _format_sdpa_mask(attention_mask: torch.Tensor | None) -> torch.Tensor | None:
    if attention_mask is None:
        return None
    if attention_mask.dtype == torch.bool:
        return attention_mask
    return attention_mask.to(torch.float32)


def compressed_attention_forward(layer, query_states, attention_mask, scaling, *, dropout=0.0):
    B, Hq, Q, D = query_states.shape
    device = query_states.device
    dtype = query_states.dtype
    Hkv = max(1, layer.num_heads)
    group = max(1, Hq // Hkv)

    # Fast prefill path (Q > 1): SDPA on temporarily materialized keys.
    if Q > 1:
        sink_len = min(getattr(layer, "sink_tokens", 0), layer.keys.shape[-2]) if layer.keys.numel() else 0
        residual_keys = layer.keys[..., sink_len:, :] if layer.keys.numel() else layer.keys
        residual_values = layer.values[..., sink_len:, :] if layer.values.numel() else layer.values
        sink_keys = layer.keys[..., :sink_len, :] if layer.keys.numel() else layer.keys
        sink_values = layer.values[..., :sink_len, :] if layer.values.numel() else layer.values
        if getattr(layer, "packed_key_chunks", []):
            prefix_k = layer._decode_chunks(layer.packed_key_chunks, layer.codec)
            prefix_v = layer._decode_chunks(layer.packed_value_chunks, layer.value_codec)
        else:
            prefix_k = layer.keys.new_empty((B, Hkv, 0, D))
            prefix_v = layer.values.new_empty((B, Hkv, 0, D))
        full_k = torch.cat([sink_keys, prefix_k.to(device), residual_keys], dim=-2)
        full_v = torch.cat([sink_values, prefix_v.to(device), residual_values], dim=-2)
        Kref = full_k.repeat_interleave(group, dim=1)
        Vref = full_v.repeat_interleave(group, dim=1)
        if attention_mask is None:
            K = full_k.shape[-2]
            if K == Q:
                mask = None
                is_causal = True
            else:
                mask = torch.ones((Q, K), device=device, dtype=torch.bool).tril(diagonal=K - Q)
                is_causal = False
        else:
            mask = _format_sdpa_mask(attention_mask)
            is_causal = False
        ref = torch.nn.functional.scaled_dot_product_attention(
            query_states.to(torch.float32), Kref.to(torch.float32), Vref.to(torch.float32),
            attn_mask=mask, is_causal=is_causal, scale=scaling,
        )
        layer._decoded_prefix_k = None
        layer._decoded_prefix_v = None
        del full_k, full_v, Kref, Vref
        return ref.transpose(1, 2).contiguous().to(dtype), None

    # Zero-materialization decode path for MSE with packed chunks.
    if getattr(layer, "mode", "mse") != "prod" and getattr(layer, "packed_key_chunks", []):
        sink_len = min(getattr(layer, "sink_tokens", 0), layer.keys.shape[-2]) if layer.keys.numel() else 0
        residual_keys = layer.keys[..., sink_len:, :] if layer.keys.numel() else layer.keys
        residual_values = layer.values[..., sink_len:, :] if layer.values.numel() else layer.values
        sink_keys = layer.keys[..., :sink_len, :] if layer.keys.numel() else layer.keys
        sink_values = layer.values[..., :sink_len, :] if layer.keys.numel() else layer.values
        residual_len = residual_keys.shape[-2] if residual_keys.numel() else 0
        key_chunks = layer.packed_key_chunks
        value_chunks = layer.packed_value_chunks
        total_k = sink_len + sum(c.shape[-2] for c in key_chunks) + residual_len

        key_centroids, value_centroids = _layer_attention_cache(layer, device)

        # Rotate the query once per layer; packed kernels consume it as-is.
        q_float = query_states.to(torch.float32)
        q_rot = layer.codec.rotation_state.apply(q_float)

        # Sink + residual keys are stored in the original basis and are scored
        # with the unrotated query; only packed chunks use ``q_rot``.
        # Shape: (B, H_kv, group, Q, D) @ (B, H_kv, 1, L, D)^T.
        q_grouped = q_float.view(B, Hkv, group, Q, D)

        def _broadcast_scores(keys, length):
            if length == 0:
                return None
            k_g = keys.unsqueeze(2).to(torch.float32)
            return torch.matmul(q_grouped, k_g.transpose(-1, -2)).reshape(B, Hq, Q, length)

        parts = []
        sink_logits = _broadcast_scores(sink_keys, sink_len)
        if sink_logits is not None:
            parts.append(sink_logits)

        for packed_key in key_chunks:
            chunk_len = packed_key.shape[-2]
            if chunk_len == 0:
                continue
            scales = packed_key.scale.reshape(B, Hkv, chunk_len)
            parts.append(
                compressed_attn_scores_packed_triton(
                    q_rot,
                    packed_key.packed,
                    scales,
                    key_centroids,
                    bits=layer.codec.primary_bits,
                    num_kv_groups=group,
                    D=D,
                )
            )

        residual_logits = _broadcast_scores(residual_keys, residual_len)
        if residual_logits is not None:
            parts.append(residual_logits)

        logits = torch.cat(parts, dim=-1) * scaling
        logits = _apply_attention_mask(logits, attention_mask, B, Q, total_k)

        weights = torch.softmax(logits, dim=-1).to(torch.float32)

        out = torch.zeros((B, Hq, Q, D), device=device, dtype=torch.float32)
        w_offset = 0

        if sink_len > 0:
            sv = sink_values.unsqueeze(2).to(torch.float32)
            w_sink = weights[..., w_offset:w_offset + sink_len].view(B, Hkv, group, Q, sink_len)
            out += torch.matmul(w_sink, sv).reshape(B, Hq, Q, D)
            w_offset += sink_len

        packed_out_rot = torch.zeros((B, Hq, Q, D), device=device, dtype=torch.float32)
        for packed_value in value_chunks:
            chunk_len = packed_value.shape[-2]
            if chunk_len == 0:
                continue
            w_chunk = weights[..., w_offset:w_offset + chunk_len]
            scales = packed_value.scale.reshape(B, Hkv, chunk_len)
            packed_out_rot += compressed_attn_values_packed_triton(
                w_chunk,
                packed_value.packed,
                scales,
                value_centroids,
                bits=layer.value_codec.primary_bits,
                num_kv_groups=group,
                D=D,
            )
            w_offset += chunk_len

        if value_chunks:
            out += layer.value_codec.rotation_state.inverse(packed_out_rot).to(torch.float32)

        if residual_len > 0:
            rv = residual_values.unsqueeze(2).to(torch.float32)
            w_res = weights[..., w_offset:w_offset + residual_len].view(B, Hkv, group, Q, residual_len)
            out += torch.matmul(w_res, rv).reshape(B, Hq, Q, D)
            w_offset += residual_len

        layer._decoded_prefix_k = None
        layer._decoded_prefix_v = None
        return out.transpose(1, 2).contiguous().to(dtype), None

    # Fallback decode for PROD mode or an empty packed cache. This path never
    # calls ``layer._materialize()`` (which would create a persistent CPU memo).
    sink_len = min(getattr(layer, "sink_tokens", 0), layer.keys.shape[-2]) if layer.keys.numel() else 0
    sink_keys = layer.keys[..., :sink_len, :] if layer.keys.numel() else layer.keys
    sink_values = layer.values[..., :sink_len, :] if layer.keys.numel() else layer.values
    residual_keys = layer.keys[..., sink_len:, :] if layer.keys.numel() else layer.keys
    residual_values = layer.values[..., sink_len:, :] if layer.keys.numel() else layer.values
    has_packed = bool(getattr(layer, "packed_key_chunks", []))
    q_float = query_states.to(torch.float32)

    if not has_packed:
        # Pure [sink, residual] attention with GQA broadcasting.
        full_k = torch.cat([sink_keys, residual_keys], dim=-2).to(torch.float32)
        full_v = torch.cat([sink_values, residual_values], dim=-2).to(torch.float32)
        total = full_k.shape[-2]
        q_grouped = q_float.view(B, Hkv, group, Q, D)
        logits = torch.matmul(q_grouped, full_k.unsqueeze(2).transpose(-1, -2)).reshape(
            B, Hq, Q, total
        ) * scaling
        logits = _apply_attention_mask(logits, attention_mask, B, Q, total)
        weights = torch.softmax(logits, dim=-1).to(torch.float32).view(B, Hkv, group, Q, total)
        out = torch.matmul(weights, full_v.unsqueeze(2)).reshape(B, Hq, Q, D)
        layer._decoded_prefix_k = None
        layer._decoded_prefix_v = None
        return out.transpose(1, 2).contiguous().to(dtype), None

    # PROD mode still needs real keys/values for the QJL residual term, so
    # decode the chunks once (never via ``_materialize``).
    prefix_k = layer._decode_chunks(layer.packed_key_chunks, layer.codec).to(device)
    prefix_v = layer._decode_chunks(layer.packed_value_chunks, layer.value_codec).to(device)
    full_k = torch.cat([sink_keys, prefix_k, residual_keys], dim=-2)
    full_v = torch.cat([sink_values, prefix_v, residual_values], dim=-2)
    Kref = full_k.repeat_interleave(group, dim=1).to(torch.float32)
    Vref = full_v.repeat_interleave(group, dim=1).to(torch.float32)
    mask = _format_sdpa_mask(attention_mask)
    ref = torch.nn.functional.scaled_dot_product_attention(
        q_float, Kref, Vref, attn_mask=mask, is_causal=False, scale=scaling,
    )
    layer._decoded_prefix_k = None
    layer._decoded_prefix_v = None
    return ref.transpose(1, 2).contiguous().to(dtype), None


def register_turboquant_attention():
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    def turboquant_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kwargs):
        layer_idx = getattr(module, "layer_idx", None)
        layer = None
        if layer_idx is not None:
            try:
                from ..cache.layer import pop_pending_compressed_layer

                layer = pop_pending_compressed_layer(layer_idx)
            except Exception:
                layer = None
        if layer is None:
            if scaling is None:
                scaling = getattr(module, "scaling", 1.0)
            sdpa_fn = None
            try:
                sdpa_fn = ALL_ATTENTION_FUNCTIONS.get("sdpa")
            except Exception:
                sdpa_fn = None
            if sdpa_fn is not None:
                attn_output, attn_weights = sdpa_fn(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs)
                return attn_output.to(query.dtype) if hasattr(attn_output, "to") else attn_output, attn_weights
            out = torch.nn.functional.scaled_dot_product_attention(query, key, value, attn_mask=attention_mask, dropout_p=dropout, scale=scaling, is_causal=bool(is_causal))
            return out.transpose(1, 2).contiguous().to(query.dtype), None
        if scaling is None:
            scaling = getattr(module, "scaling", 1.0)
        return compressed_attention_forward(layer, query, attention_mask, scaling, dropout=dropout)

    try:
        ALL_ATTENTION_FUNCTIONS.register("turboquant", turboquant_attention)
    except Exception:
        pass

    try:
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS

        sdpa_mask = ALL_MASK_ATTENTION_FUNCTIONS.get("sdpa")
        if sdpa_mask is not None:
            try:
                ALL_MASK_ATTENTION_FUNCTIONS.register("turboquant", sdpa_mask)
            except Exception:
                pass
    except Exception:
        pass

    return turboquant_attention