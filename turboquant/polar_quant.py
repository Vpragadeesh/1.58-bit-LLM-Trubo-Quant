import torch

from .codebook import CodebookLearner


def _per_row_quantize(tensor: torch.Tensor, num_bits: int):
    """Quantize each row independently so every head uses the full dynamic range."""
    min_val = tensor.min(dim=-1, keepdim=True)[0]   # [N, 1]
    max_val = tensor.max(dim=-1, keepdim=True)[0]   # [N, 1]
    levels = 2 ** num_bits
    rng = (max_val - min_val).clamp(min=1e-8)
    q = ((tensor - min_val) / rng * (levels - 1)).round().clamp(0, levels - 1).long()
    return q, min_val, max_val


def _per_row_dequantize(q: torch.Tensor, min_val: torch.Tensor, max_val: torch.Tensor, num_bits: int):
    levels = 2 ** num_bits
    rng = max_val - min_val
    return q.to(min_val.dtype) / (levels - 1) * rng + min_val


class PolarQuantizer:
    def __init__(self, group_size: int, polar_bits: int, codebook_size: int):
        self.group_size = group_size
        self.polar_bits = polar_bits
        self.codebook_size = codebook_size
        self.codebook_learner = CodebookLearner(codebook_size)

    def fit_codebook(self, data: torch.Tensor):
        orig_shape = data.shape
        flat = data.reshape(-1, orig_shape[-1])
        n_groups = flat.shape[-1] // self.group_size
        groups = flat.reshape(-1, n_groups, self.group_size)
        norms = groups.norm(dim=-1, keepdim=True)
        norms = torch.where(norms > 1e-8, norms, torch.ones_like(norms))
        norms = norms.to(groups.dtype)
        normalized = groups / norms
        self.codebook_learner.fit(normalized.reshape(-1, self.group_size))
        return self

    def encode(self, x: torch.Tensor, return_scales: bool = True):
        orig_shape = x.shape
        flat = x.reshape(-1, orig_shape[-1])
        n_groups = flat.shape[-1] // self.group_size
        groups = flat.reshape(-1, n_groups, self.group_size)
        norms = groups.norm(dim=-1, keepdim=True)
        norms = torch.where(norms > 1e-8, norms, torch.ones_like(norms))
        norms = norms.to(groups.dtype)
        normalized = groups / norms
        codebook_indices = self.codebook_learner.encode(normalized.reshape(-1, self.group_size))
        codebook_indices = codebook_indices.reshape(*groups.shape[:-1])
        if return_scales:
            # Per-row quantization: each (batch*head*seq) row gets its own min/max
            # so every head's scale range is fully utilized across the 256 levels.
            scale_indices, scale_min, scale_max = _per_row_quantize(norms.squeeze(-1), self.polar_bits)
            return codebook_indices, scale_indices, scale_min, scale_max, orig_shape
        return codebook_indices, norms.squeeze(-1), orig_shape

    def decode(self, codebook_indices, scales):
        if len(scales) == 3:
            scale_indices, scale_min, scale_max = scales
            scales = _per_row_dequantize(scale_indices, scale_min, scale_max, self.polar_bits)
        centroids = self.codebook_learner.decode(codebook_indices.reshape(-1))
        groups = centroids.reshape(*codebook_indices.shape, self.group_size)
        scales = scales.to(centroids.dtype)
        result = groups * scales.unsqueeze(-1)
        return result.reshape(*codebook_indices.shape[:-1], -1)

    def to(self, device):
        self.codebook_learner.to(device)
        return self
