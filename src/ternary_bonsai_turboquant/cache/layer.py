from __future__ import annotations

from dataclasses import dataclass
import math

import torch

try:
    from transformers.cache_utils import CacheLayerMixin
except Exception as exc:  # pragma: no cover
    raise ImportError("Transformers is required for ternary_bonsai_turboquant.cache") from exc

from ..compression import PackedTensor, RotationBackend, TurboQuantCodec, TurboQuantMode, dequantize_tensor
from .offload import move_packed_tensor

_PENDING_COMPRESSED_LAYERS: dict[int, "TurboQuantCacheLayer"] = {}


def register_pending_compressed_layer(layer: "TurboQuantCacheLayer") -> None:
    _PENDING_COMPRESSED_LAYERS[layer.layer_idx] = layer


def pop_pending_compressed_layer(layer_idx: int) -> "TurboQuantCacheLayer | None":
    return _PENDING_COMPRESSED_LAYERS.pop(layer_idx, None)


def get_pending_compressed_layer(layer_idx: int) -> "TurboQuantCacheLayer | None":
    return _PENDING_COMPRESSED_LAYERS.get(layer_idx)


@dataclass(slots=True)
class CacheMetadata:
    """Per-layer cache metadata used for inspection and logging."""

    layer_idx: int
    sequence_length: int
    packed_tokens: int
    residual_tokens: int
    head_dim: int
    bits: int
    mode: str
    device: str
    dtype: str
    sliding_window: int | None
    sink_tokens: int = 4
    key_bits: int | None = None
    value_bits: int | None = None

@dataclass(slots=True)
class CacheStatistics:
    """Memory statistics for a single cache layer."""

    packed_bytes: int
    residual_bytes: int
    codec_bytes: int
    total_bytes: int
    fp16_reference_bytes: int
    compression_ratio: float


def _tensor_nbytes(tensor: torch.Tensor | None) -> int:
    if tensor is None:
        return 0
    return int(tensor.numel() * tensor.element_size())


def _packed_tensor_nbytes(packed: PackedTensor | None) -> int:
    if packed is None:
        return 0
    total = _tensor_nbytes(packed.packed) + _tensor_nbytes(packed.scale) + _tensor_nbytes(packed.residual_scale)
    total += _tensor_nbytes(packed.aux_packed)
    return total


def _codec_nbytes(codec: TurboQuantCodec | None) -> int:
    if codec is None:
        return 0
    total = _tensor_nbytes(codec.codebook.centroids) + _tensor_nbytes(codec.codebook.boundaries)
    total += _tensor_nbytes(codec.rotation_state.matrix)
    total += _tensor_nbytes(codec.rotation_state.signs)
    total += _tensor_nbytes(codec.rotation_state.permutation)
    total += _tensor_nbytes(codec.qjl_matrix)
    return total


class TurboQuantCacheLayer(CacheLayerMixin):
    """A two-region TurboQuant cache layer with fp16 residuals and packed prefix chunks."""

    is_compileable = False

    def __init__(
        self,
        *,
        bits: int = 4,
        mode: str = TurboQuantMode.MSE,
        key_bits: int | None = None,
        value_bits: int | None = None,
        rotation_backend: RotationBackend = RotationBackend.RANDOM_ORTHOGONAL,
        seed: int = 0,
        rotation_shift: int | None = None,
        residual_length: int = 128,
        sink_tokens: int = 4,
        sliding_window: int | None = None,
        layer_idx: int = 0,
        defer_materialization: bool = False,
    ):
        super().__init__()
        if residual_length < 1:
            raise ValueError("residual_length must be positive")
        if sink_tokens < 0:
            raise ValueError("sink_tokens must be non-negative")
        if rotation_shift is not None and seed == 0:
            seed = rotation_shift
        self.bits = bits
        self.mode = mode
        self.key_bits = bits if key_bits is None else key_bits
        self.value_bits = bits if value_bits is None else value_bits
        if self.key_bits < 1:
            raise ValueError("key_bits must be at least 1")
        if self.value_bits < 1:
            raise ValueError("value_bits must be at least 1")
        if self.mode == TurboQuantMode.PROD and self.key_bits < 2:
            raise ValueError("TurboQuantProd requires at least 2 total key bits.")
        self.rotation_backend = rotation_backend
        self.seed = seed
        self.rotation_shift = seed
        self.residual_length = residual_length
        self.sink_tokens = sink_tokens
        self.sliding_window = sliding_window
        self.layer_idx = layer_idx
        self.defer_materialization = defer_materialization
        self.is_sliding = sliding_window is not None
        self.codec: TurboQuantCodec | None = None
        self.value_codec: TurboQuantCodec | None = None
        self.packed_key_chunks: list[PackedTensor] = []
        self.packed_value_chunks: list[PackedTensor] = []
        self.keys = torch.empty(0)
        self.values = torch.empty(0)
        self.max_batch_size = 0
        self.num_heads = 0
        self.head_dim = 0
        self.cumulative_length = 0
        # Decoded-prefix memoization: packed chunks are immutable between
        # overflow/window mutations, so their dequantized form is reused until
        # invalidated. This turns per-step O(n) re-decoding into O(1) amortized.
        self._decoded_prefix_k: torch.Tensor | None = None
        self._decoded_prefix_v: torch.Tensor | None = None
        # (decoded-prefix memoization is handled by _decoded_prefix_k/_decoded_prefix_v)

    def _ensure_codec(self, device: torch.device | str, head_dim: int) -> None:
        device = torch.device(device)
        key_mode = TurboQuantMode.PROD if self.mode == TurboQuantMode.PROD else TurboQuantMode.MSE

        def _needs_rebuild(codec: TurboQuantCodec | None, mode: str, bits: int) -> bool:
            return (
                codec is None
                or codec.dimension != head_dim
                or codec.device != device
                or codec.mode != mode
                or codec.bits != bits
            )

        # Symmetric MSE shares one codec so static per-layer state
        # (rotation matrix, codebook) is not doubled.
        shared = self.mode == TurboQuantMode.MSE and self.key_bits == self.value_bits

        if shared:
            if _needs_rebuild(self.codec, key_mode, self.key_bits):
                self.codec = TurboQuantCodec(
                    dimension=head_dim,
                    bits=self.key_bits,
                    mode=key_mode,
                    rotation_backend=self.rotation_backend,
                    seed=self.seed,
                    device=device,
                )
            self.value_codec = self.codec
        else:
            # PROD mode: QJL (aux_packed) is applied to Keys only; Values
            # always use MSE, matching the TurboQuant paper.
            if _needs_rebuild(self.codec, key_mode, self.key_bits):
                self.codec = TurboQuantCodec(
                    dimension=head_dim,
                    bits=self.key_bits,
                    mode=key_mode,
                    rotation_backend=self.rotation_backend,
                    seed=self.seed,
                    device=device,
                )
            if _needs_rebuild(self.value_codec, TurboQuantMode.MSE, self.value_bits):
                self.value_codec = TurboQuantCodec(
                    dimension=head_dim,
                    bits=self.value_bits,
                    mode=TurboQuantMode.MSE,
                    rotation_backend=self.rotation_backend,
                    seed=self.seed,
                    device=device,
                )

    def _empty_tensor_like(self, ref: torch.Tensor) -> torch.Tensor:
        return ref.new_empty((ref.shape[0], ref.shape[1], 0, ref.shape[-1]))

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self.dtype = key_states.dtype
        self.device = key_states.device
        self.max_batch_size, self.num_heads, _, self.head_dim = key_states.shape
        self._ensure_codec(self.device, self.head_dim)
        self.keys = key_states.new_empty((self.max_batch_size, self.num_heads, 0, self.head_dim))
        self.values = value_states.new_empty((self.max_batch_size, self.num_heads, 0, self.head_dim))
        self.is_initialized = True

    def _merge_packed_chunks(self, chunks: list[PackedTensor]) -> PackedTensor | None:
        if not chunks:
            return None
        if len(chunks) == 1:
            return chunks[0]
            
        first = chunks[0]
        B, H, _, D = first.shape
        
        primary_bits = first.codec.primary_bits if first.codec is not None else first.bits
        gcd = math.gcd(8, primary_bits)
        values_per_block = 8 // gcd
        bytes_per_block = primary_bits // gcd
        
        if D % values_per_block != 0:
            return None
            
        bytes_per_row = (D // values_per_block) * bytes_per_block
        merged_shape_S = sum(c.shape[2] for c in chunks)
        new_shape = (B, H, merged_shape_S, D)
        
        packed_reshaped = [c.packed.view(B, H, c.shape[2], bytes_per_row) for c in chunks]
        merged_packed = torch.cat(packed_reshaped, dim=2).reshape(-1)
        
        scale_reshaped = [c.scale.view(B, H, c.shape[2], 1) for c in chunks]
        merged_scale = torch.cat(scale_reshaped, dim=2).reshape(-1, 1)
        
        merged_residual_scale = None
        if first.residual_scale is not None:
            rscale_reshaped = [c.residual_scale.view(B, H, c.shape[2], 1) for c in chunks]
            merged_residual_scale = torch.cat(rscale_reshaped, dim=2).reshape(-1, 1)
            
        merged_aux_packed = None
        if first.aux_packed is not None:
            aux_values_per_block = 8
            aux_bytes_per_block = 1
            if D % aux_values_per_block != 0:
                return None
            aux_bytes_per_row = (D // aux_values_per_block) * aux_bytes_per_block
            aux_reshaped = [c.aux_packed.view(B, H, c.shape[2], aux_bytes_per_row) for c in chunks]
            merged_aux_packed = torch.cat(aux_reshaped, dim=2).reshape(-1)
            
        return PackedTensor(
            packed=merged_packed,
            scale=merged_scale,
            shape=new_shape,
            bits=first.bits,
            rotation_shift=first.rotation_shift,
            original_dtype=first.original_dtype,
            mode=first.mode,
            residual_scale=merged_residual_scale,
            aux_packed=merged_aux_packed,
            codec=first.codec
        )

    def _decode_chunks(self, chunks: list[PackedTensor], codec: TurboQuantCodec) -> torch.Tensor:
        if not chunks:
            return self.keys.new_empty((self.max_batch_size, self.num_heads, 0, self.head_dim))
        assert codec is not None

        merged = self._merge_packed_chunks(chunks)
        if merged is not None:
            return dequantize_tensor(merged, codec=codec)

        decoded = [dequantize_tensor(chunk, codec=codec) for chunk in chunks]
        return torch.cat(decoded, dim=-2)

    def _invalidate_decode_cache(self) -> None:
        self._decoded_prefix_k = None
        self._decoded_prefix_v = None

    def _materialize(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.keys.numel():
            sink_len = min(self.sink_tokens, self.keys.shape[-2])
            sink_keys = self.keys[..., :sink_len, :]
            sink_values = self.values[..., :sink_len, :]
            residual_keys = self.keys[..., sink_len:, :]
            residual_values = self.values[..., sink_len:, :]
        else:
            sink_keys = self.keys
            sink_values = self.values
            residual_keys = self.keys
            residual_values = self.values

        prefix_k = self._decoded_prefix_k
        prefix_v = self._decoded_prefix_v
        if prefix_k is None or prefix_v is None:
            if self.packed_key_chunks:
                # Decode and store on CPU to save VRAM, avoiding O(N^2) decode overhead
                prefix_k = self._decode_chunks(self.packed_key_chunks, self.codec).to(device="cpu", copy=True)
                prefix_v = self._decode_chunks(self.packed_value_chunks, self.value_codec).to(device="cpu", copy=True)
                # Use pin_memory if available to speed up host-to-device transfers
                if torch.cuda.is_available():
                    prefix_k = prefix_k.pin_memory()
                    prefix_v = prefix_v.pin_memory()
                self._decoded_prefix_k = prefix_k
                self._decoded_prefix_v = prefix_v
            else:
                prefix_k = self.keys.new_empty((self.max_batch_size, self.num_heads, 0, self.head_dim))
                prefix_v = self.values.new_empty((self.max_batch_size, self.num_heads, 0, self.head_dim))

        # Move to GPU for the current layer's attention pass
        prefix_k_dev = prefix_k.to(self.device, non_blocking=True)
        prefix_v_dev = prefix_v.to(self.device, non_blocking=True)

        return (
            torch.cat([sink_keys, prefix_k_dev, residual_keys], dim=-2),
            torch.cat([sink_values, prefix_v_dev, residual_values], dim=-2),
        )

    def _set_from_full(self, keys: torch.Tensor, values: torch.Tensor) -> None:
        self.max_batch_size, self.num_heads, _, self.head_dim = keys.shape
        self.device = keys.device
        self.dtype = keys.dtype
        self._ensure_codec(self.device, self.head_dim)

        # Attention sinks are the first `sink_tokens` entries and stay exact.
        sink_len = min(self.sink_tokens, keys.shape[-2])
        sink_keys = keys[..., :sink_len, :].contiguous()
        sink_values = values[..., :sink_len, :].contiguous()
        body_keys = keys[..., sink_len:, :]
        body_values = values[..., sink_len:, :]

        if self.sliding_window is not None:
            body_budget = max(self.sliding_window - sink_len, 0)
            if body_keys.shape[-2] > body_budget:
                body_keys = body_keys[..., -body_budget:, :]
                body_values = body_values[..., -body_budget:, :]

        residual_len = min(self.residual_length, body_keys.shape[-2])
        packed_len = body_keys.shape[-2] - residual_len
        self.packed_key_chunks = []
        self.packed_value_chunks = []
        self._invalidate_decode_cache()
        if packed_len > 0:
            assert self.codec is not None
            assert self.value_codec is not None
            self.packed_key_chunks.append(self.codec.encode(body_keys[..., :packed_len, :]))
            self.packed_value_chunks.append(self.value_codec.encode(body_values[..., :packed_len, :]))
        self.keys = torch.cat([sink_keys, body_keys[..., packed_len:, :]], dim=-2).contiguous()
        self.values = torch.cat([sink_values, body_values[..., packed_len:, :]], dim=-2).contiguous()
        self.cumulative_length = packed_len + self.keys.shape[-2]

    def _append_residual(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        if self.keys.numel() == 0:
            self.keys = key_states.contiguous()
            self.values = value_states.contiguous()
        else:
            if self.keys.device != key_states.device:
                self.keys = self.keys.to(key_states.device)
            if self.values.device != value_states.device:
                self.values = self.values.to(value_states.device)
            self.keys = torch.cat([self.keys, key_states], dim=-2)
            self.values = torch.cat([self.values, value_states], dim=-2)

    def _coalesce_deferred_chunks(self) -> None:
        """Keep the deferred decode path at two packed chunks or fewer.

        A freshly appended small chunk (``< 64`` tokens) is merged into its
        predecessor while that predecessor is still ``< 256`` tokens. Any
        remaining leading chunks are merged pairwise once they are all large
        (``>= 64`` tokens), so the decode loop only ever walks a bounded number
        of chunks. Chunk merging concatenates packed bytes; it never
        re-quantizes.
        """

        key_chunks = self.packed_key_chunks
        value_chunks = self.packed_value_chunks
        changed = False

        if (
            len(key_chunks) >= 2
            and key_chunks[-1].shape[-2] < 64
            and key_chunks[-2].shape[-2] < 256
        ):
            merged_k = self._merge_packed_chunks(key_chunks[-2:])
            merged_v = self._merge_packed_chunks(value_chunks[-2:])
            if merged_k is not None and merged_v is not None:
                self.packed_key_chunks = key_chunks[:-2] + [merged_k]
                self.packed_value_chunks = value_chunks[:-2] + [merged_v]
                changed = True

        key_chunks = self.packed_key_chunks
        value_chunks = self.packed_value_chunks
        while len(key_chunks) > 2:
            leading = key_chunks[:-1]
            if len(leading) >= 2 and all(chunk.shape[-2] >= 64 for chunk in leading):
                start, count = 0, len(leading)
            else:
                start, count = len(key_chunks) - 2, 2

            merged_k = self._merge_packed_chunks(key_chunks[start : start + count])
            merged_v = self._merge_packed_chunks(value_chunks[start : start + count])
            if merged_k is None or merged_v is None:
                break

            key_chunks = key_chunks[:start] + [merged_k] + key_chunks[start + count :]
            value_chunks = value_chunks[:start] + [merged_v] + value_chunks[start + count :]
            changed = True

        self.packed_key_chunks = key_chunks
        self.packed_value_chunks = value_chunks
        if changed:
            self._decoded_prefix_k = None
            self._decoded_prefix_v = None

    def _pack_overflow(self) -> None:
        assert self.codec is not None
        floor = self.sink_tokens + self.residual_length
        while self.keys.shape[-2] > floor:
            overflow = self.keys.shape[-2] - floor
            # Never quantize the leading attention-sink tokens.
            start = min(self.sink_tokens, self.keys.shape[-2] - overflow)
            overflow_keys = self.keys[..., start : start + overflow, :].contiguous()
            overflow_values = self.values[..., start : start + overflow, :].contiguous()

            # Encode first so the packed chunks carry the quantized representation.
            enc_k = self.codec.encode(overflow_keys)
            enc_v = self.value_codec.encode(overflow_values)

            # Append the dequantized (quantized) tensors to the CPU memo, NOT the
            # raw unquantized overflow, so incremental decode stays consistent.
            if self._decoded_prefix_k is not None and self._decoded_prefix_v is not None:
                dec_k = dequantize_tensor(enc_k, codec=self.codec).to(device="cpu", copy=True)
                dec_v = dequantize_tensor(enc_v, codec=self.value_codec).to(device="cpu", copy=True)
                if torch.cuda.is_available():
                    dec_k = dec_k.pin_memory()
                    dec_v = dec_v.pin_memory()
                self._decoded_prefix_k = torch.cat([self._decoded_prefix_k, dec_k], dim=-2)
                self._decoded_prefix_v = torch.cat([self._decoded_prefix_v, dec_v], dim=-2)

            self.packed_key_chunks.append(enc_k)
            self.packed_value_chunks.append(enc_v)

            if self.defer_materialization:
                self._coalesce_deferred_chunks()
            else:
                if len(self.packed_key_chunks) >= 16:
                    merged_k = self._merge_packed_chunks(self.packed_key_chunks)
                    if merged_k is not None:
                        self.packed_key_chunks = [merged_k]
                        self._decoded_prefix_k = None
                    merged_v = self._merge_packed_chunks(self.packed_value_chunks)
                    if merged_v is not None:
                        self.packed_value_chunks = [merged_v]
                        self._decoded_prefix_v = None
            
            self.keys = torch.cat(
                [self.keys[..., :start, :], self.keys[..., start + overflow :, :]], dim=-2
            ).contiguous()
            self.values = torch.cat(
                [self.values[..., :start, :], self.values[..., start + overflow :, :]], dim=-2
            ).contiguous()

    def _apply_window_cap(self) -> None:
        if self.sliding_window is None or self.cumulative_length <= self.sliding_window:
            return
        excess = self.cumulative_length - self.sliding_window
        while excess > 0 and self.packed_key_chunks:
            first_keys = self.packed_key_chunks[0]
            first_tokens = first_keys.shape[-2]
            if first_tokens <= excess:
                self.packed_key_chunks.pop(0)
                self.packed_value_chunks.pop(0)
                excess -= first_tokens
                continue
            assert self.codec is not None
            decoded_keys = dequantize_tensor(self.packed_key_chunks.pop(0), codec=self.codec)
            decoded_values = dequantize_tensor(self.packed_value_chunks.pop(0), codec=self.value_codec)
            kept_keys = decoded_keys[..., excess:, :].contiguous()
            kept_values = decoded_values[..., excess:, :].contiguous()
            if kept_keys.shape[-2] > 0:
                self.packed_key_chunks.insert(0, self.codec.encode(kept_keys))
                self.packed_value_chunks.insert(0, self.value_codec.encode(kept_values))
            excess = 0
        if excess > 0:
            # Trim only the non-sink region; attention sinks are never dropped.
            sink_len = min(self.sink_tokens, self.keys.shape[-2])
            rest_keys = self.keys[..., sink_len:, :]
            rest_values = self.values[..., sink_len:, :]
            trim = min(excess, rest_keys.shape[-2])
            self.keys = torch.cat(
                [self.keys[..., :sink_len, :], rest_keys[..., trim:, :]], dim=-2
            ).contiguous()
            self.values = torch.cat(
                [self.values[..., :sink_len, :], rest_values[..., trim:, :]], dim=-2
            ).contiguous()
        self._invalidate_decode_cache()
        self.cumulative_length = (
            sum(chunk.shape[-2] for chunk in self.packed_key_chunks) + self.keys.shape[-2]
        )

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        else:
            self._ensure_codec(key_states.device, key_states.shape[-1])

        self._append_residual(key_states, value_states)
        self.cumulative_length += key_states.shape[-2]
        self._pack_overflow()
        self._apply_window_cap()
        if self.defer_materialization:
            _PENDING_COMPRESSED_LAYERS[self.layer_idx] = self
            return key_states, value_states
        return self._materialize()

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self.get_seq_length() + query_length, 0

    def get_seq_length(self) -> int:
        return self.cumulative_length

    def get_max_cache_shape(self) -> int:
        return self.sliding_window if self.sliding_window is not None else -1

    def get_max_length(self) -> int | None:
        return self.sliding_window

    def reset(self) -> None:
        self.packed_key_chunks.clear()
        self.packed_value_chunks.clear()
        self._invalidate_decode_cache()
        if self.is_initialized:
            self.keys = self.keys.new_empty((self.max_batch_size, self.num_heads, 0, self.head_dim))
            self.values = self.values.new_empty((self.max_batch_size, self.num_heads, 0, self.head_dim))
        self.cumulative_length = 0

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        if self.get_seq_length() == 0:
            return
        keys, values = self._materialize()
        self._set_from_full(keys.index_select(0, beam_idx.to(keys.device)), values.index_select(0, beam_idx.to(values.device)))

    def crop(self, max_length: int) -> None:
        if max_length < 0:
            max_length = self.get_seq_length() - abs(max_length)
        if self.get_seq_length() <= max_length:
            return
        keys, values = self._materialize()
        self._set_from_full(keys[..., :max_length, :], values[..., :max_length, :])

    def batch_repeat_interleave(self, repeats: int) -> None:
        if self.get_seq_length() == 0:
            return
        keys, values = self._materialize()
        self._set_from_full(keys.repeat_interleave(repeats, dim=0), values.repeat_interleave(repeats, dim=0))

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        if self.get_seq_length() == 0:
            return
        keys, values = self._materialize()
        self._set_from_full(keys[indices, ...], values[indices, ...])

    def offload(self) -> None:
        was_shared = self.value_codec is self.codec
        if self.codec is not None:
            self.codec = self.codec.to("cpu")
        if was_shared:
            self.value_codec = self.codec
        elif self.value_codec is not None:
            self.value_codec = self.value_codec.to("cpu")
        self.keys = self.keys.to("cpu")
        self.values = self.values.to("cpu")
        self.packed_key_chunks = [move_packed_tensor(chunk, "cpu", codec=self.codec) for chunk in self.packed_key_chunks]
        self.packed_value_chunks = [move_packed_tensor(chunk, "cpu", codec=self.value_codec) for chunk in self.packed_value_chunks]
        self._invalidate_decode_cache()

    def prefetch(self) -> None:
        was_shared = self.value_codec is self.codec
        if self.codec is not None and self.keys.device != self.device:
            self.codec = self.codec.to(self.device)
        if was_shared:
            self.value_codec = self.codec
        elif self.value_codec is not None:
            self.value_codec = self.value_codec.to(self.device)
        self.keys = self.keys.to(self.device)
        self.values = self.values.to(self.device)
        self.packed_key_chunks = [move_packed_tensor(chunk, self.device, codec=self.codec) for chunk in self.packed_key_chunks]
        self.packed_value_chunks = [move_packed_tensor(chunk, self.device, codec=self.value_codec) for chunk in self.packed_value_chunks]
        self._invalidate_decode_cache()

    def memory_stats(self) -> CacheStatistics:
        if self.keys.numel():
            dtype_size = self.keys.element_size()
        else:
            dtype_size = 2
        if self.max_batch_size and self.num_heads and self.head_dim:
            fp16_reference_bytes = int(self.max_batch_size * self.num_heads * self.cumulative_length * self.head_dim * dtype_size * 2)
        else:
            fp16_reference_bytes = 0
        packed_bytes = sum(_packed_tensor_nbytes(chunk) for chunk in self.packed_key_chunks + self.packed_value_chunks)
        residual_bytes = _tensor_nbytes(self.keys) + _tensor_nbytes(self.values)
        codec_bytes = _codec_nbytes(self.codec)
        if self.value_codec is not self.codec:
            codec_bytes += _codec_nbytes(self.value_codec)
        total_bytes = packed_bytes + residual_bytes
        ratio = (fp16_reference_bytes / total_bytes) if total_bytes > 0 else 1.0
        return CacheStatistics(
            packed_bytes=packed_bytes,
            residual_bytes=residual_bytes,
            codec_bytes=codec_bytes,
            total_bytes=total_bytes,
            fp16_reference_bytes=fp16_reference_bytes,
            compression_ratio=ratio,
        )

    def metadata(self) -> CacheMetadata:
        return CacheMetadata(
            layer_idx=self.layer_idx,
            sequence_length=self.get_seq_length(),
            packed_tokens=sum(chunk.shape[-2] for chunk in self.packed_key_chunks),
            residual_tokens=self.keys.shape[-2],
            head_dim=self.head_dim,
            bits=self.bits,
            mode=self.mode,
            device=str(self.keys.device),
            dtype=str(self.dtype),
            sliding_window=self.sliding_window,
            sink_tokens=self.sink_tokens,
            key_bits=self.key_bits,
            value_bits=self.value_bits,
        )
