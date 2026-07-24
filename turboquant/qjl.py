import torch


class QJLCorrector:
    def __init__(self, dim: int, qjl_bits: int, group_size: int, seed: int = 42):
        num_projections = qjl_bits * (dim // group_size)
        self.dim = dim
        self.qjl_bits = qjl_bits
        self.group_size = group_size
        self.num_projections = max(num_projections, 1)
        torch.manual_seed(seed)
        self.proj = torch.randn(dim, self.num_projections) / (dim ** 0.5)

    def encode(self, residual: torch.Tensor):
        orig_shape = residual.shape
        flat = residual.reshape(-1, orig_shape[-1])
        proj = flat @ self.proj.to(flat.device, dtype=flat.dtype)
        codes = torch.sign(proj).to(dtype=flat.dtype)
        return codes, orig_shape

    def decode(self, codes: torch.Tensor, orig_shape=None):
        proj_t = self.proj.T.to(codes.device, dtype=codes.dtype)
        correction = codes @ proj_t
        correction = correction / (self.num_projections ** 0.5)
        if orig_shape is not None:
            correction = correction.reshape(orig_shape)
        return correction

    def to(self, device):
        self.proj = self.proj.to(device)
        return self
