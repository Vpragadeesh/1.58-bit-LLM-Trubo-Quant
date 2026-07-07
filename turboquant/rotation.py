import math
import torch


def _build_hadamard_matrix(n: int) -> torch.Tensor:
    """Build the full [n, n] Hadamard matrix recursively."""
    if n == 1:
        return torch.ones(1, 1)
    h_half = _build_hadamard_matrix(n // 2)
    top = torch.cat([h_half, h_half], dim=1)
    bot = torch.cat([h_half, -h_half], dim=1)
    return torch.cat([top, bot], dim=0)


class HadamardRotation:
    """Randomized Hadamard rotation for spreading outliers before quantization.

    Uses a vectorized full Hadamard matrix multiply instead of a Python loop,
    making it fast on both CPU and GPU.
    Complexity: O(n²) matmul — fast on GPU via BLAS/cuBLAS.
    """

    def __init__(self, dim: int, seed: int = 42):
        if dim & (dim - 1) != 0:
            raise ValueError(f"dim must be a power of 2, got {dim}")
        self.dim = dim
        rng = torch.Generator()
        rng.manual_seed(seed)
        self.signs = torch.randint(0, 2, (dim,), generator=rng).mul_(2).sub_(1).float()
        # Pre-build and cache normalized Hadamard matrix: H / sqrt(n)
        H = _build_hadamard_matrix(dim).float() / math.sqrt(dim)
        self._H = H          # forward: H
        self._HT = H.T       # inverse: H^T = H (Hadamard is symmetric)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply randomized Hadamard transform: sign_flips -> H."""
        signs = self.signs.to(x.device, dtype=x.dtype)
        H = self._H.to(x.device, dtype=x.dtype)
        return (x * signs) @ H.T

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        """Inverse: H^T -> sign_flips (H is symmetric so H^T = H)."""
        H = self._HT.to(x.device, dtype=x.dtype)
        signs = self.signs.to(x.device, dtype=x.dtype)
        return (x @ H.T) * signs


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
