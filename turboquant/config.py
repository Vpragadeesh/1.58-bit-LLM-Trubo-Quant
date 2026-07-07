from dataclasses import dataclass


@dataclass
class TurboQuantConfig:
    """Configuration for TurboQuant KV cache compression."""

    num_bits: int = 3
    """Total bits per KV element (1-4). Composed of polar_bits + qjl_bits."""

    polar_bits: int = 2
    """Bits allocated to PolarQuant magnitude compression."""

    qjl_bits: int = 1
    """Bits allocated to QJL error correction (always 1)."""

    rotation_type: str = "hadamard"
    """Type of rotation: 'hadamard' (fast) or 'random_orthogonal'."""

    rotation_seed: int = 42
    """Random seed for reproducible rotations."""

    group_size: int = 4
    """Number of elements per quantization group for scale factors."""

    codebook_size: int = 256
    """Number of entries in the PolarQuant codebook (2^polar_bits)."""

    num_layers: int = 30
    """Number of transformer layers in BitNet b1.58 2B4T."""

    head_dim: int = 128
    """Dimension per attention head (2560 hidden / 20 heads)."""

    num_kv_heads: int = 5
    """Number of KV heads (GQA)."""

    num_attn_heads: int = 20
    """Number of attention heads."""

    hidden_dim: int = 2560
    """Model hidden dimension."""

    def __post_init__(self):
        if self.num_bits < 1 or self.num_bits > 4:
            raise ValueError(f"num_bits must be between 1 and 4, got {self.num_bits}")
        if self.polar_bits + self.qjl_bits != self.num_bits:
            raise ValueError(
                f"polar_bits ({self.polar_bits}) + qjl_bits ({self.qjl_bits}) "
                f"must equal num_bits ({self.num_bits})"
            )
        if self.group_size < 1:
            raise ValueError(f"group_size must be positive, got {self.group_size}")
