import math
import torch
import torch.nn as nn


def _fwht(x: torch.Tensor, n: int) -> torch.Tensor:
    """Correct in-place Fast Walsh-Hadamard Transform along last dimension.

    Works on arbitrary batch dimensions. Preserves L2 norm and is self-inverse.
    """
    x = x.clone()
    h = 1
    while h < n:
        for i in range(0, n, h * 2):
            for j in range(i, i + h):
                a = x[..., j].clone()
                b = x[..., j + h].clone()
                x[..., j] = a + b
                x[..., j + h] = a - b
        h *= 2
    return x / math.sqrt(n)


class HadamardRotation:
    """Randomized Hadamard rotation for spreading outliers before quantization.

    Uses Fast Walsh-Hadamard Transform (FWHT) with random sign flips.
    Complexity: O(n^2) for loop-based FWHT (acceptable for dim=128).
    """

    def __init__(self, dim: int, seed: int = 42):
        if dim & (dim - 1) != 0:
            raise ValueError(f"dim must be a power of 2, got {dim}")
        self.dim = dim
        rng = torch.Generator()
        rng.manual_seed(seed)
        self.signs = torch.randint(0, 2, (dim,), generator=rng).mul_(2).sub_(1).float()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply randomized Hadamard transform.

        Pipeline: sign_flips -> FWHT
        """
        signs = self.signs.to(x.device, dtype=x.dtype)
        x = x * signs
        return _fwht(x, self.dim)

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        """Inverse transform: FWHT -> sign_flips."""
        x = _fwht(x, self.dim)
        signs = self.signs.to(x.device, dtype=x.dtype)
        return x * signs


class RandomOrthogonalRotation:
    """Random orthogonal rotation using QR decomposition.

    Slower than Hadamard but works for non-power-of-2 dims.
    """

    def __init__(self, dim: int, seed: int = 42):
        rng = torch.Generator()
        rng.manual_seed(seed)
        mat = torch.randn(dim, dim, generator=rng)
        q, _ = torch.linalg.qr(mat)
        self.registered_mat = q

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mat = self.registered_mat.to(x.device, dtype=x.dtype)
        return x @ mat.T

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        mat = self.registered_mat.to(x.device, dtype=x.dtype)
        return x @ mat


def create_rotation(dim: int, rotation_type: str, seed: int = 42):
    """Factory function to create the appropriate rotation module."""
    if rotation_type == "hadamard":
        return HadamardRotation(dim, seed)
    elif rotation_type == "random_orthogonal":
        return RandomOrthogonalRotation(dim, seed)
    else:
        raise ValueError(f"Unknown rotation_type: {rotation_type}")
