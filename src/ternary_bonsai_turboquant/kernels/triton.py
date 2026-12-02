from __future__ import annotations

import math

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


_TRITON_AVAILABLE = has_triton()
if _TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    @triton.jit
    def _compressed_attn_scores_kernel(
        rotated_q_ptr,
        code_indices_ptr,
        scales_ptr,
        centroids_ptr,
        out_ptr,
        Q,
        K,
        D,
        stride_qb,
        stride_qq,
        stride_qd,
        stride_ib,
        stride_ik,
        stride_id,
        stride_sb,
        stride_sk,
        stride_ob,
        stride_oq,
        stride_ok,
        BLOCK_K: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_bq = tl.program_id(0)
        pid_k = tl.program_id(1)
        b = pid_bq // Q
        q = pid_bq % Q
        k_start = pid_k * BLOCK_K
        k_offsets = k_start + tl.arange(0, BLOCK_K)
        mask_k = k_offsets < K
        d_offsets = tl.arange(0, BLOCK_D)
        mask_d = d_offsets < D

        q_vec = tl.load(
            rotated_q_ptr + b * stride_qb + q * stride_qq + d_offsets * stride_qd,
            mask=mask_d,
            other=0.0,
        )

        ci_ptrs = (
            code_indices_ptr
            + b * stride_ib
            + k_offsets[:, None] * stride_ik
            + d_offsets[None, :] * stride_id
        )
        ci = tl.load(ci_ptrs, mask=mask_k[:, None] & mask_d[None, :], other=0)
        cent = tl.load(centroids_ptr + ci.to(tl.int32))

        sc = tl.load(scales_ptr + b * stride_sb + k_offsets * stride_sk, mask=mask_k, other=0.0)

        dots = tl.sum(q_vec[None, :] * cent, axis=1)
        dots = dots * sc
        tl.store(out_ptr + b * stride_ob + q * stride_oq + k_offsets * stride_ok, dots, mask=mask_k)

    @triton.jit
    def _compressed_attn_values_kernel(
        weights_ptr,
        code_indices_ptr,
        scales_ptr,
        centroids_ptr,
        out_ptr,
        Q,
        K,
        D,
        stride_wb,
        stride_wq,
        stride_wk,
        stride_ib,
        stride_ik,
        stride_id,
        stride_sb,
        stride_sk,
        stride_ob,
        stride_oq,
        stride_od,
        BLOCK_K: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b = pid // Q
        q = pid % Q
        d_offsets = tl.arange(0, BLOCK_D)
        mask_d = d_offsets < D
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

        for k_start in range(0, K, BLOCK_K):
            k_offsets = k_start + tl.arange(0, BLOCK_K)
            mask_k = k_offsets < K

            w = tl.load(
                weights_ptr + b * stride_wb + q * stride_wq + k_offsets * stride_wk,
                mask=mask_k,
                other=0.0,
            )
            sc = tl.load(
                scales_ptr + b * stride_sb + k_offsets * stride_sk,
                mask=mask_k,
                other=0.0,
            )
            ci_ptrs = (
                code_indices_ptr
                + b * stride_ib
                + k_offsets[:, None] * stride_ik
                + d_offsets[None, :] * stride_id
            )
            ci = tl.load(ci_ptrs, mask=mask_k[:, None] & mask_d[None, :], other=0)
            cent = tl.load(centroids_ptr + ci.to(tl.int32))

            acc += tl.sum(w[:, None] * sc[:, None] * cent, axis=0)

        tl.store(out_ptr + b * stride_ob + q * stride_oq + d_offsets * stride_od, acc, mask=mask_d)

    @triton.jit
    def _compressed_attn_scores_packed_kernel(
        rotated_q_ptr,
        packed_ptr,
        scales_ptr,
        centroids_ptr,
        out_ptr,
        Hq,
        Q,
        K,
        D,
        num_kv_groups,
        stride_qb,
        stride_qh,
        stride_qq,
        stride_qd,
        stride_sb,
        stride_sh,
        stride_sk,
        stride_ob,
        stride_oh,
        stride_oq,
        stride_ok,
        BITS: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_bhq = tl.program_id(0)
        pid_k = tl.program_id(1)
        b = pid_bhq // (Hq * Q)
        rem = pid_bhq % (Hq * Q)
        hq = rem // Q
        q = rem % Q
        hkv = hq // num_kv_groups

        k_offsets = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_k = k_offsets < K
        d_offsets = tl.arange(0, BLOCK_D)
        mask_d = d_offsets < D
        mask_kd = mask_k[:, None] & mask_d[None, :]

        q_vec = tl.load(
            rotated_q_ptr
            + b * stride_qb
            + hq * stride_qh
            + q * stride_qq
            + d_offsets * stride_qd,
            mask=mask_d,
            other=0.0,
        )

        bytes_per_vec = (D * BITS + 7) // 8
        row_base = ((b * (Hq // num_kv_groups) + hkv) * K + k_offsets) * bytes_per_vec
        bit_pos = d_offsets * BITS
        byte_off = bit_pos // 8
        shift = bit_pos % 8

        ptrs = packed_ptr + row_base[:, None] + byte_off[None, :]
        lo = tl.load(ptrs, mask=mask_kd, other=0).to(tl.int32)
        hi = tl.load(
            ptrs + 1,
            mask=mask_kd & (shift + BITS > 8)[None, :],
            other=0,
        ).to(tl.int32)
        word = lo | (hi << 8)
        idx = (word >> shift[None, :]) & ((1 << BITS) - 1)
        cent = tl.load(centroids_ptr + idx)

        sc = tl.load(
            scales_ptr + b * stride_sb + hkv * stride_sh + k_offsets * stride_sk,
            mask=mask_k,
            other=0.0,
        )
        dots = tl.sum(q_vec[None, :] * cent, axis=1) * sc
        tl.store(
            out_ptr
            + b * stride_ob
            + hq * stride_oh
            + q * stride_oq
            + k_offsets * stride_ok,
            dots,
            mask=mask_k,
        )

    @triton.jit
    def _compressed_attn_values_packed_kernel(
        weights_ptr,
        packed_ptr,
        scales_ptr,
        centroids_ptr,
        out_ptr,
        Hq,
        Q,
        K,
        D,
        num_kv_groups,
        stride_wb,
        stride_wh,
        stride_wq,
        stride_wk,
        stride_sb,
        stride_sh,
        stride_sk,
        stride_ob,
        stride_oh,
        stride_oq,
        stride_od,
        BITS: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_bhq = tl.program_id(0)
        b = pid_bhq // (Hq * Q)
        rem = pid_bhq % (Hq * Q)
        hq = rem // Q
        q = rem % Q
        hkv = hq // num_kv_groups

        d_offsets = tl.arange(0, BLOCK_D)
        mask_d = d_offsets < D
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

        bytes_per_vec = (D * BITS + 7) // 8
        bit_pos = d_offsets * BITS
        byte_off = bit_pos // 8
        shift = bit_pos % 8

        for k_start in range(0, K, BLOCK_K):
            k_offsets = k_start + tl.arange(0, BLOCK_K)
            mask_k = k_offsets < K
            mask_kd = mask_k[:, None] & mask_d[None, :]

            w = tl.load(
                weights_ptr
                + b * stride_wb
                + hq * stride_wh
                + q * stride_wq
                + k_offsets * stride_wk,
                mask=mask_k,
                other=0.0,
            )
            sc = tl.load(
                scales_ptr + b * stride_sb + hkv * stride_sh + k_offsets * stride_sk,
                mask=mask_k,
                other=0.0,
            )
            row_base = ((b * (Hq // num_kv_groups) + hkv) * K + k_offsets) * bytes_per_vec
            ptrs = packed_ptr + row_base[:, None] + byte_off[None, :]
            lo = tl.load(ptrs, mask=mask_kd, other=0).to(tl.int32)
            hi = tl.load(
                ptrs + 1,
                mask=mask_kd & (shift + BITS > 8)[None, :],
                other=0,
            ).to(tl.int32)
            word = lo | (hi << 8)
            idx = (word >> shift[None, :]) & ((1 << BITS) - 1)
            cent = tl.load(centroids_ptr + idx)

            acc += tl.sum((w * sc)[:, None] * cent, axis=0)

        tl.store(
            out_ptr
            + b * stride_ob
            + hq * stride_oh
            + q * stride_oq
            + d_offsets * stride_od,
            acc,
            mask=mask_d,
        )


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def compressed_attn_scores_triton(query, code_indices, per_vector_scale, centroids, rotation_state):
    from .cpu import compressed_attn_scores

    if query.device.type != "cuda" or not has_triton():
        return compressed_attn_scores(query, code_indices, per_vector_scale, centroids, rotation_state)

    D = query.shape[-1]
    if not _is_power_of_two(D) or D > 256:
        return compressed_attn_scores(query, code_indices, per_vector_scale, centroids, rotation_state)

    rotated_query = rotation_state.apply(query).to(dtype=torch.float32).contiguous()
    code_indices = code_indices.to(torch.uint8).contiguous()
    scale = per_vector_scale.to(dtype=torch.float32).contiguous()
    centroids = centroids.to(dtype=torch.float32).contiguous()

    lead = rotated_query.shape[:-2]
    Q = rotated_query.shape[-2]
    K = code_indices.shape[-2]
    B_flat = math.prod(lead) if lead else 1
    rq = rotated_query.reshape(B_flat, Q, D)
    ci = code_indices.reshape(B_flat, K, D)
    sc = scale.reshape(B_flat, K)
    out = torch.empty((B_flat, Q, K), device=query.device, dtype=torch.float32)

    BLOCK_K = 32
    BLOCK_D = D
    grid = (B_flat * Q, (K + BLOCK_K - 1) // BLOCK_K) if K > 0 else (B_flat * Q, 1)
    _compressed_attn_scores_kernel[grid](
        rq,
        ci,
        sc,
        centroids,
        out,
        Q,
        K,
        D,
        rq.stride(0),
        rq.stride(1),
        rq.stride(2),
        ci.stride(0),
        ci.stride(1),
        ci.stride(2),
        sc.stride(0),
        sc.stride(1),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        BLOCK_K=BLOCK_K,
        BLOCK_D=BLOCK_D,
    )
    return out.reshape(*lead, Q, K).to(dtype=query.dtype if query.dtype.is_floating_point else torch.float32)


def _packed_dims(rotated_q, scales, D):
    shape = rotated_q.shape
    B, Hq, Q = shape[0], shape[1], shape[2]
    Hkv = scales.shape[1]
    K = scales.shape[2]
    return B, Hq, Q, Hkv, K, D


def _unpack_packed_indices(packed_bytes, bits, B, Hkv, K, D, device):
    from ..compression.packing import unpack_values

    flat = packed_bytes.reshape(-1)
    idx = unpack_values(flat, bits, count=B * Hkv * K * D).to(device)
    return idx.reshape(B, Hkv, K, D)


def compressed_attn_scores_packed_triton(
    rotated_q, packed_bytes, scales, centroids, *, bits, num_kv_groups=1, D=None
):
    """GQA-aware attention scores read directly from bit-packed key bytes.

    ``rotated_q`` must already be in the codec's rotated basis and is not
    rotated again. ``scales`` is ``(B, H_kv, K)``; ``num_kv_groups`` maps each
    query head to its KV head with ``hq // num_kv_groups``.
    """

    if D is None:
        D = rotated_q.shape[-1]
    B, Hq, Q, Hkv, K, D = _packed_dims(rotated_q, scales, D)
    if bits not in (1, 2, 3, 4, 5, 6, 7, 8):
        raise ValueError(f"Unsupported bit width: {bits}")
    if K == 0:
        return rotated_q.new_empty((B, Hq, Q, 0), dtype=torch.float32)

    use_triton = rotated_q.device.type == "cuda" and has_triton() and _is_power_of_two(D) and D <= 256
    if not use_triton:
        idx = _unpack_packed_indices(packed_bytes, bits, B, Hkv, K, D, rotated_q.device)
        cent = centroids.to(device=rotated_q.device, dtype=torch.float32)[idx.long()]
        cent = cent * scales.to(device=rotated_q.device, dtype=torch.float32).unsqueeze(-1)
        grouped = cent.repeat_interleave(num_kv_groups, dim=1) if num_kv_groups > 1 else cent
        return rotated_q.to(torch.float32) @ grouped.transpose(-1, -2)

    rq = rotated_q.to(dtype=torch.float32).contiguous()
    packed = packed_bytes.reshape(-1)
    if packed.device != rq.device:
        packed = packed.to(rq.device)
    packed = packed.to(torch.uint8).contiguous()
    sc = scales.to(device=rq.device, dtype=torch.float32).contiguous()
    cents = centroids.to(device=rq.device, dtype=torch.float32).contiguous()
    out = torch.empty((B, Hq, Q, K), device=rq.device, dtype=torch.float32)

    BLOCK_K = 32
    BLOCK_D = D
    grid = (B * Hq * Q, (K + BLOCK_K - 1) // BLOCK_K)
    _compressed_attn_scores_packed_kernel[grid](
        rq,
        packed,
        sc,
        cents,
        out,
        Hq,
        Q,
        K,
        D,
        num_kv_groups,
        rq.stride(0),
        rq.stride(1),
        rq.stride(2),
        rq.stride(3),
        sc.stride(0),
        sc.stride(1),
        sc.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        BITS=bits,
        BLOCK_K=BLOCK_K,
        BLOCK_D=BLOCK_D,
    )
    return out.to(dtype=rotated_q.dtype if rotated_q.dtype.is_floating_point else torch.float32)


def compressed_attn_values_packed_triton(
    weights, packed_bytes, scales, centroids, *, bits, num_kv_groups=1, D=None
):
    """GQA-aware weighted value sum read directly from bit-packed value bytes.

    Returns the result in the value codec's rotated basis; the caller applies
    the inverse rotation once for the whole layer.
    """

    if D is None:
        raise ValueError("compressed_attn_values_packed_triton requires the head dimension D.")
    B, Hq, Q, K = weights.shape
    Hkv = scales.shape[1]
    if bits not in (1, 2, 3, 4, 5, 6, 7, 8):
        raise ValueError(f"Unsupported bit width: {bits}")
    if K == 0:
        return weights.new_zeros((B, Hq, Q, D), dtype=torch.float32)

    use_triton = weights.device.type == "cuda" and has_triton() and _is_power_of_two(D) and D <= 256
    if not use_triton:
        idx = _unpack_packed_indices(packed_bytes, bits, B, Hkv, K, D, weights.device)
        cent = centroids.to(device=weights.device, dtype=torch.float32)[idx.long()]
        cent = cent * scales.to(device=weights.device, dtype=torch.float32).unsqueeze(-1)
        grouped = cent.repeat_interleave(num_kv_groups, dim=1) if num_kv_groups > 1 else cent
        return weights.to(torch.float32) @ grouped

    w = weights.to(dtype=torch.float32).contiguous()
    packed = packed_bytes.reshape(-1)
    if packed.device != w.device:
        packed = packed.to(w.device)
    packed = packed.to(torch.uint8).contiguous()
    sc = scales.to(device=w.device, dtype=torch.float32).contiguous()
    cents = centroids.to(device=w.device, dtype=torch.float32).contiguous()
    out = torch.empty((B, Hq, Q, D), device=w.device, dtype=torch.float32)

    BLOCK_K = 32
    BLOCK_D = D
    grid = (B * Hq * Q,)
    _compressed_attn_values_packed_kernel[grid](
        w,
        packed,
        sc,
        cents,
        out,
        Hq,
        Q,
        K,
        D,
        num_kv_groups,
        w.stride(0),
        w.stride(1),
        w.stride(2),
        w.stride(3),
        sc.stride(0),
        sc.stride(1),
        sc.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        BITS=bits,
        BLOCK_K=BLOCK_K,
        BLOCK_D=BLOCK_D,
    )
    return out.to(dtype=weights.dtype if weights.dtype.is_floating_point else torch.float32)


def compressed_attn_values_triton(weights, code_indices, per_vector_scale, centroids):

    if weights.device.type != "cuda" or not has_triton():
        return compressed_attn_values(weights, code_indices, per_vector_scale, centroids)

    D = code_indices.shape[-1]
    if not _is_power_of_two(D) or D > 256:
        return compressed_attn_values(weights, code_indices, per_vector_scale, centroids)

    weights = weights.to(dtype=torch.float32).contiguous()
    code_indices = code_indices.to(torch.uint8).contiguous()
    scale = per_vector_scale.to(dtype=torch.float32).contiguous()
    centroids = centroids.to(dtype=torch.float32).contiguous()

    lead = weights.shape[:-2]
    Q = weights.shape[-2]
    K = weights.shape[-1]
    B_flat = math.prod(lead) if lead else 1
    w = weights.reshape(B_flat, Q, K)
    ci = code_indices.reshape(B_flat, K, D)
    sc = scale.reshape(B_flat, K)
    out = torch.empty((B_flat, Q, D), device=weights.device, dtype=torch.float32)

    BLOCK_K = 32
    BLOCK_D = D
    grid = (B_flat * Q,)
    _compressed_attn_values_kernel[grid](
        w,
        ci,
        sc,
        centroids,
        out,
        Q,
        K,
        D,
        w.stride(0),
        w.stride(1),
        w.stride(2),
        ci.stride(0),
        ci.stride(1),
        ci.stride(2),
        sc.stride(0),
        sc.stride(1),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        BLOCK_K=BLOCK_K,
        BLOCK_D=BLOCK_D,
    )
    return out.reshape(*lead, Q, D).to(dtype=weights.dtype if weights.dtype.is_floating_point else torch.float32)