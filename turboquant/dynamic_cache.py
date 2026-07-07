"""TurboQuantDynamicCache — drop-in DynamicCache with KV compression.

Replaces the native DynamicLayer with TurboQuantLayer, which compresses
every key/value tensor written into the cache using the TurboQuant pipeline
(Hadamard rotation → PolarQuant → QJL correction), and dequantizes them
on the fly when the attention module reads them back.

Usage:
    config = TurboQuantConfig(...)
    cache = TurboQuantDynamicCache(config)

    # Pass as past_key_values to model(), exactly like DynamicCache:
    output = model(input_ids, use_cache=True, past_key_values=cache)
    output = model(next_token, use_cache=True, past_key_values=cache)
"""

import torch
from transformers.cache_utils import CacheLayerMixin, DynamicCache

from .config import TurboQuantConfig
from .rotation import create_rotation
from .polar_quant import PolarQuantizer
from .qjl import QJLCorrector


class TurboQuantLayer(CacheLayerMixin):
    """Per-layer KV cache that compresses entries with TurboQuant.

    Mirrors the DynamicLayer interface but stores compressed tuples
    (indices, scales, qjl_codes, norm) instead of raw tensors.

    Shape convention (model-native):
        key_states / value_states: [batch, heads, seq, head_dim]
    TurboQuant internal convention:
        [batch, seq, heads, head_dim]  (transposed for group ops)
    """

    is_sliding = False

    def __init__(
        self,
        rotation,
        polar_quant: PolarQuantizer,
        qjl: QJLCorrector,
        config: TurboQuantConfig,
    ):
        super().__init__()
        self.rotation = rotation
        self.polar_quant = polar_quant
        self.qjl = qjl
        self.tq_config = config

        # Compressed storage: list of (indices, scales, qjl_codes, norm)
        self._key_entries: list[tuple] = []
        self._val_entries: list[tuple] = []

        # Track accumulated sequence length
        self._seq_len: int = 0

    # ------------------------------------------------------------------
    # CacheLayerMixin interface
    # ------------------------------------------------------------------

    def lazy_initialization(
        self, key_states: torch.Tensor, value_states: torch.Tensor
    ) -> None:
        """No-op — TurboQuantLayer is eagerly initialized in __init__."""
        pass

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        *args,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compress new KV states and return the full dequantized cache.

        Args:
            key_states:   [batch, heads, seq_new, head_dim]
            value_states: [batch, heads, seq_new, head_dim]

        Returns:
            (full_keys, full_values): [batch, heads, total_seq, head_dim]
        """
        # Preserve input dtype and device (e.g., bfloat16 on cuda:0 or cpu)
        target_dtype = key_states.dtype
        compute_device = key_states.device

        # Transpose to TurboQuant convention: [batch, seq, heads, head_dim]
        k_t = key_states.transpose(1, 2)   # [b, s, h, d]
        v_t = value_states.transpose(1, 2)

        # --- Stage 1: Random Rotation (spread outliers) ---
        k_rot = self._apply_rotation(k_t)
        v_rot = self._apply_rotation(v_t)

        # --- Stage 2: PolarQuant (compress magnitude) ---
        k_idx, k_scales = self.polar_quant.quantize(k_rot)
        v_idx, v_scales = self.polar_quant.quantize(v_rot)

        # --- Stage 3: QJL residual error correction (1 bit) ---
        k_deq_inner = self.polar_quant.dequantize(k_idx, k_scales, k_rot.shape)
        v_deq_inner = self.polar_quant.dequantize(v_idx, v_scales, v_rot.shape)

        k_residual = k_rot - k_deq_inner
        v_residual = v_rot - v_deq_inner

        k_norm = self.qjl.compute_norm(k_residual)
        v_norm = self.qjl.compute_norm(v_residual)

        k_qjl = self.qjl.quantize_residual(k_residual)
        v_qjl = self.qjl.quantize_residual(v_residual)

        # --- Store compressed entry on CPU to preserve VRAM ---
        self._key_entries.append((
            k_idx.cpu(), k_scales.cpu(), k_qjl.cpu(), k_norm
        ))
        self._val_entries.append((
            v_idx.cpu(), v_scales.cpu(), v_qjl.cpu(), v_norm
        ))
        self._seq_len += key_states.shape[-2]

        # --- Dequantize full cache for attention (on compute_device) ---
        full_keys = self._dequantize_all(self._key_entries, compute_device).to(target_dtype)
        full_vals = self._dequantize_all(self._val_entries, compute_device).to(target_dtype)

        # Transpose back to model convention: [batch, heads, seq, head_dim]
        return full_keys.transpose(1, 2), full_vals.transpose(1, 2)

    def get_seq_length(self) -> int:
        """Return total number of cached tokens."""
        return self._seq_len

    def get_max_cache_shape(self) -> int:
        """DynamicLayer-style: no fixed maximum."""
        return -1

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        """Return (kv_length, kv_offset) for attention mask generation."""
        return self._seq_len + query_length, 0

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _apply_rotation(self, x: torch.Tensor) -> torch.Tensor:
        """Apply rotation along head_dim. x: [batch, seq, heads, dim]."""
        batch, seq, heads, dim = x.shape
        flat = x.reshape(-1, dim)
        rotated = self.rotation.forward(flat)
        return rotated.reshape(batch, seq, heads, dim)

    def _apply_inverse_rotation(self, x: torch.Tensor) -> torch.Tensor:
        """Apply inverse rotation along head_dim. x: [batch, seq, heads, dim]."""
        batch, seq, heads, dim = x.shape
        flat = x.reshape(-1, dim)
        unrotated = self.rotation.inverse(flat)
        return unrotated.reshape(batch, seq, heads, dim)

    def _dequantize_all(self, entries: list[tuple], device: torch.device) -> torch.Tensor:
        """Reconstruct full cache from compressed entries.

        Args:
            entries: list of (indices, scales, qjl_codes, norm) stored on CPU.
            device: target device to move tensors to before computation.

        Returns: [batch, total_seq, heads, head_dim]
        """
        chunks = []
        for idx, scales, qjl_codes, norm in entries:
            # Move stored CPU tensors to compute device
            idx = idx.to(device)
            scales = scales.to(device)
            qjl_codes = qjl_codes.to(device)
            # PolarQuant lookup + rescale
            original_shape = idx.shape[:-1] + (self.tq_config.head_dim,)
            chunk = self.polar_quant.dequantize(idx, scales, original_shape)
            # QJL residual correction
            residual = self.qjl.dequantize_residual(qjl_codes, norm)
            chunks.append(chunk + residual)
        full_rotated = torch.cat(chunks, dim=1)
        # MUST un-rotate so queries (which are un-rotated) compute correct dot-products!
        return self._apply_inverse_rotation(full_rotated)

    def crop(self, max_length: int) -> None:
        """No-op — cropping compressed storage is not supported yet."""
        pass

    def batch_repeat_interleave(self, repeats: int) -> None:
        """Repeat-interleave each stored entry along the batch dimension."""
        new_key_entries = []
        new_val_entries = []
        for (k_idx, k_scales, k_qjl, k_norm), (v_idx, v_scales, v_qjl, v_norm) in zip(
            self._key_entries, self._val_entries
        ):
            new_key_entries.append((
                k_idx.repeat_interleave(repeats, dim=0),
                k_scales.repeat_interleave(repeats, dim=0),
                k_qjl.repeat_interleave(repeats, dim=0),
                k_norm,
            ))
            new_val_entries.append((
                v_idx.repeat_interleave(repeats, dim=0),
                v_scales.repeat_interleave(repeats, dim=0),
                v_qjl.repeat_interleave(repeats, dim=0),
                v_norm,
            ))
        self._key_entries = new_key_entries
        self._val_entries = new_val_entries

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        """Select batch items for each stored entry."""
        new_key_entries = []
        new_val_entries = []
        for (k_idx, k_scales, k_qjl, k_norm), (v_idx, v_scales, v_qjl, v_norm) in zip(
            self._key_entries, self._val_entries
        ):
            new_key_entries.append((
                k_idx[indices],
                k_scales[indices],
                k_qjl[indices],
                k_norm,
            ))
            new_val_entries.append((
                v_idx[indices],
                v_scales[indices],
                v_qjl[indices],
                v_norm,
            ))
        self._key_entries = new_key_entries
        self._val_entries = new_val_entries


class TurboQuantDynamicCache(DynamicCache):
    """DynamicCache variant where every layer compresses KV with TurboQuant.

    Drop-in replacement for DynamicCache. Pass to model() as
    `past_key_values=tq_cache` with `use_cache=True`.

    The cache compresses key/value states on every write and
    transparently dequantizes them for the attention computation,
    so the model sees correct (approximate) tensors without modification.

    Args:
        config: TurboQuantConfig with quantization hyperparameters.

    Example::

        config = TurboQuantConfig()
        cache = TurboQuantDynamicCache(config)
        out = model(input_ids, use_cache=True, past_key_values=cache)
        # cache now holds compressed KV for all layers
        next_out = model(next_token, use_cache=True, past_key_values=cache)
    """

    def __init__(self, config: TurboQuantConfig):
        self.tq_config = config

        # Shared rotation, polar_quant, qjl across all layers (same seed →
        # same random matrices, as required by TurboQuant).
        self._rotation = create_rotation(
            config.head_dim, config.rotation_type, config.rotation_seed
        )
        self._polar_quant = PolarQuantizer(
            num_bits=config.polar_bits,
            group_size=config.group_size,
            codebook_size=config.codebook_size,
            head_dim=config.head_dim,
        )
        self._qjl = QJLCorrector(config.head_dim, config.rotation_seed)

        # Pre-allocate one TurboQuantLayer per transformer layer
        tq_layers = [
            TurboQuantLayer(self._rotation, self._polar_quant, self._qjl, config)
            for _ in range(config.num_layers)
        ]

        # Initialize the Cache base class with our pre-built layer list.
        # Cache.__init__ requires exactly one of `layers` or
        # `layer_class_to_replicate`; we provide `layers`.
        from transformers.cache_utils import Cache
        Cache.__init__(self, layers=tq_layers, offloading=False)

        # DynamicCache fields expected by transformers model internals
        self.layer_class_to_replicate = None
        self.offloading = False
        self.only_non_sliding = False

    # DynamicCache.update delegates to self.layers[layer_idx].update(),
    # which is exactly TurboQuantLayer.update() — nothing else to override.

    def get_memory_stats(self) -> dict:
        """Aggregate memory statistics across all layers."""
        total_elements = 0
        compressed_bits = 0

        for layer in self.layers:
            for k_idx, k_scales, k_qjl, _ in layer._key_entries:
                total_elements += k_idx.numel() * self.tq_config.group_size * 2  # key+val
                compressed_bits += (
                    k_idx.numel() * self.tq_config.polar_bits
                    + k_scales.numel() * 16
                    + k_qjl.numel() * self.tq_config.qjl_bits
                ) * 2  # key + value

        uncompressed_bytes = total_elements * 2  # bfloat16 = 2 bytes
        compressed_bytes = compressed_bits / 8

        return {
            "total_elements": total_elements,
            "uncompressed_bytes": uncompressed_bytes,
            "compressed_bytes": compressed_bytes,
            "compression_ratio": uncompressed_bytes / max(compressed_bytes, 1),
            "bits_per_element": self.tq_config.num_bits,
        }

    def clear(self) -> None:
        """Reset all layers to empty state."""
        for layer in self.layers:
            layer._key_entries = []
            layer._val_entries = []
            layer._seq_len = 0
