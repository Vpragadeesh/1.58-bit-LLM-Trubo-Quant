import math
import torch
import torch.nn as nn

from .codebook import CodebookLearner


class PolarQuantizer:
    """PolarQuant: compress KV cache magnitudes using polar coordinate codebooks.

    Pipeline:
        1. Split vectors into groups along the feature dimension.
        2. Compute per-group L2 norms as scale factors.
        3. Normalize each group, then find nearest codebook entry.
        4. Store: codebook indices + scale factors.

    Storage: polar_bits per element + 16-bit scale per group.
    """

    def __init__(self, num_bits: int, group_size: int, codebook_size: int, head_dim: int):
        self.num_bits = num_bits
        self.group_size = group_size
        self.codebook_size = codebook_size
        self.head_dim = head_dim
        self.num_groups = head_dim // group_size

        self.learner = CodebookLearner()
        self._codebook_trained = False

    def train_codebook(self, calibration_data: torch.Tensor, num_iters: int = 100):
        """Learn codebook from calibration data.

        Args:
            calibration_data: [batch, seq, heads, dim]
            num_iters: k-means iterations.
        """
        # Reshape to [*, group_size] — learn codebook on group vectors
        batch, seq, heads, dim = calibration_data.shape
        grouped = calibration_data.reshape(-1, self.group_size)

        # Normalize vectors before learning codebook
        norms = grouped.norm(dim=-1, keepdim=True)
        grouped = grouped / norms.clamp(min=1e-6)

        # Subsample if too large
        max_samples = 10000
        if grouped.shape[0] > max_samples:
            idx = torch.randperm(grouped.shape[0])[:max_samples]
            grouped = grouped[idx]

        self.learner.learn_codebook(grouped, self.codebook_size, num_iters)
        self._codebook_trained = True

    def quantize(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize rotated KV vectors.

        Args:
            x: [batch, seq, heads, dim] — after rotation.

        Returns:
            indices: [batch, seq, heads, num_groups] int64 codebook indices.
            scales: [batch, seq, heads, num_groups] float32 per-group L2 norms.
        """
        if not self._codebook_trained:
            self.train_codebook(x)

        batch, seq, heads, dim = x.shape
        # Reshape to [batch, seq, heads, num_groups, group_size]
        grouped = x.reshape(batch, seq, heads, self.num_groups, self.group_size)

        # Compute per-group L2 norms as scales
        scales = grouped.norm(dim=-1)  # [batch, seq, heads, num_groups]

        # Normalize before quantizing
        normalized_grouped = grouped / scales.unsqueeze(-1).clamp(min=1e-6)

        # Quantize: find nearest codebook entry per group (on normalized vectors)
        flat_grouped = normalized_grouped.reshape(-1, self.group_size)
        indices = self.learner.quantize(flat_grouped)
        indices = indices.reshape(batch, seq, heads, self.num_groups)

        return indices, scales

    def dequantize(self, indices: torch.Tensor, scales: torch.Tensor, shape: tuple) -> torch.Tensor:
        """Reconstruct approximate vectors from codebook lookup + scale.

        Args:
            indices: [batch, seq, heads, num_groups]
            scales: [batch, seq, heads, num_groups]
            shape: original shape (batch, seq, heads, dim)

        Returns:
            dequantized: [batch, seq, heads, dim]
        """
        # Look up codebook entries — each is [group_size]
        codebook_vecs = self.learner.dequantize(indices)  # [..., num_groups, group_size]
        # Rescale
        dequantized = codebook_vecs * scales.unsqueeze(-1)
        # Reshape to original dims
        return dequantized.reshape(shape)
