import torch
import torch.nn as nn

from .config import TurboQuantConfig
from .rotation import create_rotation
from .polar_quant import PolarQuantizer
from .qjl import QJLCorrector


class TurboQuantCache:
    """KV cache with TurboQuant compression.

    Hooks into the transformer's cache update mechanism to compress
    key/value tensors before storage. Only newly added tokens are
    quantized — existing cache entries are never re-quantized.

    Storage per entry: polar_bits indices + 16-bit scales + 1-bit QJL codes.
    Total: ~3 bits per element (configurable).
    """

    def __init__(self, config: TurboQuantConfig):
        self.config = config

        # Create rotation module
        self.rotation = create_rotation(
            config.head_dim, config.rotation_type, config.rotation_seed
        )

        # Create PolarQuant
        self.polar_quant = PolarQuantizer(
            num_bits=config.polar_bits,
            group_size=config.group_size,
            codebook_size=config.codebook_size,
            head_dim=config.head_dim,
        )

        # Create QJL corrector
        self.qjl = QJLCorrector(config.head_dim, config.rotation_seed)

        # Storage: list of (indices, scales, qjl_codes) per layer
        self.key_cache: list[list[tuple]] = [[] for _ in range(config.num_layers)]
        self.value_cache: list[list[tuple]] = [[] for _ in range(config.num_layers)]

        # Track total elements for memory stats
        self._total_elements = 0
        self._compressed_elements = 0

    def train_codebook(self, calibration_data: torch.Tensor):
        """Train the PolarQuant codebook on calibration data.

        Args:
            calibration_data: [batch, seq, heads, dim] sample KV data.
        """
        # Apply rotation first (calibration data should match inference pipeline)
        rotated = self._apply_rotation(calibration_data)
        self.polar_quant.train_codebook(rotated)

    def update(
        self,
        layer_idx: int,
        new_key: torch.Tensor,
        new_value: torch.Tensor,
        cache_kwargs=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compress and store new KV entries, return full dequantized cache.

        This is designed to hook into DynamicCache.update().

        Args:
            layer_idx: transformer layer index.
            new_key: [batch, seq_new, heads, dim] — only new token(s).
            new_value: same shape.

        Returns:
            (key_cache, value_cache): full dequantized cache for attention.
        """
        # 1. Rotate: spread outliers across dimensions
        k_rot = self._apply_rotation(new_key)
        v_rot = self._apply_rotation(new_value)

        # 2. PolarQuant: compress magnitude
        k_indices, k_scales = self.polar_quant.quantize(k_rot)
        v_indices, v_scales = self.polar_quant.quantize(v_rot)

        # 3. Compute residuals and QJL codes
        k_deq = self.polar_quant.dequantize(k_indices, k_scales, k_rot.shape)
        v_deq = self.polar_quant.dequantize(v_indices, v_scales, v_rot.shape)

        k_residual = k_rot - k_deq
        v_residual = v_rot - v_deq

        k_norm = self.qjl.compute_norm(k_residual)
        v_norm = self.qjl.compute_norm(v_residual)

        k_qjl = self.qjl.quantize_residual(k_residual)
        v_qjl = self.qjl.quantize_residual(v_residual)

        # 4. Store compressed entries
        self.key_cache[layer_idx].append((k_indices, k_scales, k_qjl, k_norm))
        self.value_cache[layer_idx].append((v_indices, v_scales, v_qjl, v_norm))

        # 5. Dequantize full cache for attention computation
        k_full = self._dequantize_layer(layer_idx)
        v_full = self._dequantize_layer(layer_idx)

        # Update memory stats
        n = new_key.numel()
        self._total_elements += n * 2  # key + value
        compressed_bits = (
            k_indices.numel() * self.config.polar_bits
            + k_scales.numel() * 16
            + k_qjl.numel() * self.config.qjl_bits
        ) * 2
        self._compressed_elements += compressed_bits

        return k_full, v_full

    def _apply_rotation(self, x: torch.Tensor) -> torch.Tensor:
        """Apply rotation along the last (head_dim) dimension."""
        # x: [batch, seq, heads, dim]
        batch, seq, heads, dim = x.shape
        # Reshape to merge batch*seq*heads for rotation
        flat = x.reshape(-1, dim)
        rotated = self.rotation.forward(flat)
        return rotated.reshape(batch, seq, heads, dim)

    def _dequantize_layer(self, layer_idx: int) -> torch.Tensor:
        """Reconstruct full KV cache for a layer from compressed entries."""
        entries = self.key_cache[layer_idx]
        if not entries:
            return None

        dequantized_chunks = []
        for indices, scales, qjl_codes, norm in entries:
            # PolarQuant dequantize
            chunk = self.polar_quant.dequantize(indices, scales, indices.shape[:-1] + (self.config.head_dim,))
            # QJL residual correction
            residual = self.qjl.dequantize_residual(qjl_codes, norm)
            chunk = chunk + residual
            dequantized_chunks.append(chunk)

        return torch.cat(dequantized_chunks, dim=1)

    def get_dequantized_value_cache(self, layer_idx: int) -> torch.Tensor:
        """Reconstruct full value cache for a layer."""
        entries = self.value_cache[layer_idx]
        if not entries:
            return None

        dequantized_chunks = []
        for indices, scales, qjl_codes, norm in entries:
            chunk = self.polar_quant.dequantize(indices, scales, indices.shape[:-1] + (self.config.head_dim,))
            residual = self.qjl.dequantize_residual(qjl_codes, norm)
            chunk = chunk + residual
            dequantized_chunks.append(chunk)

        return torch.cat(dequantized_chunks, dim=1)

    def get_memory_stats(self) -> dict:
        """Return memory usage statistics."""
        uncompressed_bytes = self._total_elements * 2  # bf16 = 2 bytes
        compressed_bytes = self._compressed_elements / 8  # bits to bytes

        return {
            "total_elements": self._total_elements,
            "uncompressed_bytes": uncompressed_bytes,
            "compressed_bytes": compressed_bytes,
            "compression_ratio": uncompressed_bytes / max(compressed_bytes, 1),
            "bits_per_element": self.config.num_bits,
        }

    def clear(self):
        """Reset all cached entries."""
        self.key_cache = [[] for _ in range(self.config.num_layers)]
        self.value_cache = [[] for _ in range(self.config.num_layers)]
        self._total_elements = 0
        self._compressed_elements = 0

    @property
    def num_cached_tokens(self) -> int:
        """Total number of tokens currently in cache."""
        if not self.key_cache[0]:
            return 0
        # Each entry stores (indices, scales, qjl, norm)
        # indices shape: [batch, seq_chunk, heads, num_groups]
        first_entry = self.key_cache[0][0]
        return first_entry[0].shape[1] * len(self.key_cache[0])
