from dataclasses import dataclass
from typing import Literal


def _next_power_of_two(n: int) -> int:
    return 1 << (n - 1).bit_length()


@dataclass
class TurboQuantConfig:
    num_bits: int = 8
    polar_bits: int = 8      # 256 scale levels — nearly continuous scale
    qjl_bits: int = 4        # 4*(128//4)=128 sign projections for residual
    rotation_type: Literal["hadamard", "random_orthogonal"] = "hadamard"
    group_size: int = 4      # S^3 is coverable with 1024 centroids; S^15 is NOT
    codebook_size: int = 1024  # 4× denser coverage of S^3 vs original 256
    num_layers: int = 30
    head_dim: int = 128
    num_kv_heads: int = 5
    num_attn_heads: int = 20
    hidden_dim: int = 2560

    @property
    def rotation_dim(self) -> int:
        """head_dim rounded up to the next power of 2.

        Using this for the Hadamard matrix ensures the n==dim branch in
        rotation.py is always taken, avoiding the broken zero-padding inverse.
        """
        return _next_power_of_two(self.head_dim)

    @property
    def total_bits(self) -> int:
        return self.polar_bits + self.qjl_bits

    def verify(self):
        assert self.polar_bits + self.qjl_bits <= self.num_bits, (
            f"polar_bits ({self.polar_bits}) + qjl_bits ({self.qjl_bits}) "
            f"exceeds num_bits ({self.num_bits})"
        )
        assert self.rotation_type in ("hadamard", "random_orthogonal")
        assert self.group_size >= 1
        assert self.codebook_size >= 1
