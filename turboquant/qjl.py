import math
import torch


class QJLCorrector:
    """Quantized Johnson-Lindenstrauss error correction.

    Preserves attention angle integrity by encoding residual error as 1-bit codes.

    The QJL guarantee: for vectors u, v and random Gaussian projection P,
    sign(Pu) . sign(Pv) approximates u . v up to a known scaling factor.
    This means attention scores (dot products) remain approximately unbiased
    even after aggressive quantization.

    Pipeline:
        1. Project residual through fixed random Gaussian matrix.
        2. Take sign → binary codes {-1, +1}.
        3. Store codes (1 bit per element).
        4. Dequantize: codes * norm_factor for unbiased estimation.
    """

    def __init__(self, dim: int, seed: int = 42):
        """
        Args:
            dim: feature dimension (must match head_dim).
            seed: random seed for reproducible projections.
        """
        self.dim = dim
        rng = torch.Generator()
        rng.manual_seed(seed)
        # Random Gaussian projection matrix: P ~ N(0, 1/sqrt(dim))
        self.projection = torch.randn(dim, dim, generator=rng) / math.sqrt(dim)

    def quantize_residual(self, residual: torch.Tensor) -> torch.Tensor:
        """Map residual error to 1-bit representation.

        Args:
            residual: [..., dim] — the error after PolarQuant dequantization.

        Returns:
            codes: [..., dim] binary tensor with values in {-1.0, +1.0}.
        """
        proj = self.projection.to(residual.device, dtype=residual.dtype)
        # Project: [..., dim] @ [dim, dim] = [..., dim]
        projected = residual @ proj
        # Sign → binary codes
        codes = projected.sign()
        return codes

    def dequantize_residual(self, qjl_codes: torch.Tensor, residual_norm: float | None = None) -> torch.Tensor:
        """Reconstruct residual estimate from 1-bit codes.

        For unbiased estimation: scale = ||original_residual|| / sqrt(dim).
        If residual_norm is not provided, uses 1.0 (unit scale).

        Args:
            qjl_codes: [..., dim] binary codes in {-1, +1}.
            residual_norm: optional L2 norm of original residual for scaling.

        Returns:
            reconstructed: [..., dim] approximate residual.
        """
        proj = self.projection.to(qjl_codes.device, dtype=qjl_codes.dtype)
        # Inverse projection: codes @ P^T
        # P^T = P.T since P is square, but we want the transpose projection
        reconstructed = qjl_codes @ proj.T

        if residual_norm is not None:
            # Scale for unbiased estimation: factor = ||r|| / sqrt(dim)
            factor = residual_norm / math.sqrt(self.dim)
            reconstructed = reconstructed * factor

        return reconstructed

    def compute_norm(self, residual: torch.Tensor) -> float:
        """Compute average L2 norm per vector for dequantization scaling."""
        return residual.norm(dim=-1).mean().item()
