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
        rotation_backend: RotationBackend = RotationBackend.RANDOM_ORTHOGONAL,
        seed: int = 0,
        rotation_shift: int | None = None,
        residual_length: int = 128,
        sliding_window: int | None = None,
        layer_idx: int = 0,
    ):
        super().__init__()
        if residual_length < 1:
            raise ValueError("residual_length must be positive")
        if rotation_shift is not None and seed == 0:
            seed = rotation_shift
        self.bits = bits
        self.mode = mode
        self.rotation_backend = rotation_backend
        self.seed = seed
        self.rotation_shift = seed
        self.residual_length = residual_length
        self.sliding_window = sliding_window
        self.layer_idx = layer_idx
        self.is_sliding = sliding_window is not None
        self.codec: TurboQuantCodec | None = None
        self.packed_key_chunks: list[PackedTensor] = []
        self.packed_value_chunks: list[PackedTensor] = []
        self.keys = torch.empty(0)
        self.values = torch.empty(0)
        self.max_batch_size = 0
        self.num_heads = 0
        self.head_dim = 0
        self.cumulative_length = 0

    def _ensure_codec(self, device: torch.device | str, head_dim: int) -> None:
        device = torch.device(device)
        if self.codec is None or self.codec.dimension != head_dim or self.codec.device != device:
            self.codec = TurboQuantCodec(
                dimension=head_dim,
                bits=self.bits,
                mode=self.mode,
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

    def _decode_chunks(self, chunks: list[PackedTensor]) -> torch.Tensor:
        if not chunks:
            return self.keys.new_empty((self.max_batch_size, self.num_heads, 0, self.head_dim))
        assert self.codec is not None
        decoded = [dequantize_tensor(chunk, codec=self.codec) for chunk in chunks]
        return torch.cat(decoded, dim=-2)

    def _materialize(self) -> tuple[torch.Tensor, torch.Tensor]:
        residual_keys = self.keys if self.keys.numel() else self.keys.new_empty((self.max_batch_size, self.num_heads, 0, self.head_dim))
        residual_values = self.values if self.values.numel() else self.values.new_empty((self.max_batch_size, self.num_heads, 0, self.head_dim))
        return torch.cat([self._decode_chunks(self.packed_key_chunks), residual_keys], dim=-2), torch.cat(
            [self._decode_chunks(self.packed_value_chunks), residual_values], dim=-2
        )

    def _set_from_full(self, keys: torch.Tensor, values: torch.Tensor) -> None:
        self.max_batch_size, self.num_heads, _, self.head_dim = keys.shape
        self.device = keys.device
        self.dtype = keys.dtype
        self._ensure_codec(self.device, self.head_dim)

        if self.sliding_window is not None and keys.shape[-2] > self.sliding_window:
            keys = keys[..., -self.sliding_window :, :]
            values = values[..., -self.sliding_window :, :]

        residual_len = min(self.residual_length, keys.shape[-2])
        packed_len = keys.shape[-2] - residual_len
        self.packed_key_chunks = []
        self.packed_value_chunks = []
        if packed_len > 0:
            assert self.codec is not None
            self.packed_key_chunks.append(self.codec.encode(keys[..., :packed_len, :]))
            self.packed_value_chunks.append(self.codec.encode(values[..., :packed_len, :]))
        self.keys = keys[..., packed_len:, :].contiguous()
        self.values = values[..., packed_len:, :].contiguous()
        self.cumulative_length = keys.shape[-2]

    def _append_residual(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        if self.keys.numel() == 0:
            self.keys = key_states.contiguous()
            self.values = value_states.contiguous()
        else:
            self.keys = torch.cat([self.keys, key_states], dim=-2)
            self.values = torch.cat([self.values, value_states], dim=-2)

    def _pack_overflow(self) -> None:
        assert self.codec is not None
        while self.keys.shape[-2] > self.residual_length:
            overflow = self.keys.shape[-2] - self.residual_length
            overflow_keys = self.keys[..., :overflow, :].contiguous()
            overflow_values = self.values[..., :overflow, :].contiguous()
            self.packed_key_chunks.append(self.codec.encode(overflow_keys))
            self.packed_value_chunks.append(self.codec.encode(overflow_values))
            self.keys = self.keys[..., overflow:, :].contiguous()
            self.values = self.values[..., overflow:, :].contiguous()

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
            decoded_values = dequantize_tensor(self.packed_value_chunks.pop(0), codec=self.codec)
            kept_keys = decoded_keys[..., excess:, :].contiguous()
            kept_values = decoded_values[..., excess:, :].contiguous()
            if kept_keys.shape[-2] > 0:
                self.packed_key_chunks.insert(0, self.codec.encode(kept_keys))
                self.packed_value_chunks.insert(0, self.codec.encode(kept_values))
            excess = 0
        if excess > 0:
            self.keys = self.keys[..., excess:, :].contiguous()
            self.values = self.values[..., excess:, :].contiguous()
        self.cumulative_length = self.get_seq_length()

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
        if self.codec is not None:
            self.codec = self.codec.to("cpu")
        self.keys = self.keys.to("cpu")
        self.values = self.values.to("cpu")
        self.packed_key_chunks = [move_packed_tensor(chunk, "cpu", codec=self.codec) for chunk in self.packed_key_chunks]
        self.packed_value_chunks = [move_packed_tensor(chunk, "cpu", codec=self.codec) for chunk in self.packed_value_chunks]

    def prefetch(self) -> None:
        if self.codec is not None and self.keys.device != self.device:
            self.codec = self.codec.to(self.device)
        self.keys = self.keys.to(self.device)
        self.values = self.values.to(self.device)
        self.packed_key_chunks = [move_packed_tensor(chunk, self.device, codec=self.codec) for chunk in self.packed_key_chunks]
        self.packed_value_chunks = [move_packed_tensor(chunk, self.device, codec=self.codec) for chunk in self.packed_value_chunks]

    def memory_stats(self) -> CacheStatistics:
        keys, values = self._materialize()
        dtype_size = keys.element_size() if keys.numel() else torch.tensor([], dtype=torch.float16).element_size()
        fp16_reference_bytes = int(keys.numel() * dtype_size * 2)
        packed_bytes = sum(_packed_tensor_nbytes(chunk) for chunk in self.packed_key_chunks + self.packed_value_chunks)
        residual_bytes = _tensor_nbytes(self.keys) + _tensor_nbytes(self.values)
        codec_bytes = _codec_nbytes(self.codec)
        total_bytes = packed_bytes + residual_bytes + codec_bytes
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
        )
