from __future__ import annotations

from dataclasses import dataclass, field
import math

import torch

from .codebook import BetaCodebook, get_beta_codebook
from .packing import pack_sign_bits, pack_values, unpack_sign_bits, unpack_values
from .rotation import RotationBackend, RotationState, build_rotation_state


class TurboQuantMode(str):
    """Encoding modes supported by TurboQuant."""

    MSE = "mse"
    PROD = "prod"


@dataclass(slots=True)
class PackedTensor:
    """Serialized TurboQuant tensor payload."""

    packed: torch.Tensor
    scale: torch.Tensor
    shape: tuple[int, ...]
    bits: int
    rotation_shift: int
    original_dtype: torch.dtype
    mode: str = TurboQuantMode.MSE
    residual_scale: torch.Tensor | None = None
    aux_packed: torch.Tensor | None = None
    codec: "TurboQuantCodec | None" = None

    def to(self, device: torch.device | str) -> "PackedTensor":
        return PackedTensor(
            packed=self.packed.to(device=device),
            scale=self.scale.to(device=device),
            shape=self.shape,
            bits=self.bits,
            rotation_shift=self.rotation_shift,
            original_dtype=self.original_dtype,
            mode=self.mode,
            residual_scale=self.residual_scale.to(device=device) if self.residual_scale is not None else None,
            aux_packed=self.aux_packed.to(device=device) if self.aux_packed is not None else None,
            codec=self.codec.to(device) if self.codec is not None else None,
        )


@dataclass(slots=True)
class TurboQuantCodec:
    """Paper-faithful TurboQuant codec for a fixed vector dimension."""

    dimension: int
    bits: int = 4
    mode: str = TurboQuantMode.MSE
    rotation_backend: RotationBackend = RotationBackend.RANDOM_ORTHOGONAL
    seed: int = 0
    grid_size: int = 8193
    iterations: int = 64
    device: torch.device | str = "cpu"
    rotation_state: RotationState = field(init=False)
    primary_bits: int = field(init=False)
    codebook: BetaCodebook = field(init=False)
    qjl_matrix: torch.Tensor | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        self.device = torch.device(self.device)
        self.mode = str(self.mode)
        object.__setattr__(
            self,
            "rotation_state",
            build_rotation_state(
            self.dimension,
            backend=self.rotation_backend,
            seed=self.seed,
            device=self.device,
            dtype=torch.float32,
        ),
        )
        object.__setattr__(self, "primary_bits", self.bits if self.mode == TurboQuantMode.MSE else self.bits - 1)
        if self.mode == TurboQuantMode.PROD and self.primary_bits < 1:
            raise ValueError("TurboQuantProd requires at least 2 total bits.")
        object.__setattr__(
            self,
            "codebook",
            get_beta_codebook(
            self.dimension,
            self.primary_bits,
            grid_size=self.grid_size,
            iterations=self.iterations,
        ).to(self.device, dtype=torch.float32),
        )
        if self.mode == TurboQuantMode.PROD:
            generator = torch.Generator(device="cpu")
            generator.manual_seed(self.seed + 17)
            object.__setattr__(
                self,
                "qjl_matrix",
                torch.randn(
                    self.dimension,
                    self.dimension,
                    generator=generator,
                    dtype=torch.float32,
                ).to(self.device),
            )

    def to(self, device: torch.device | str) -> "TurboQuantCodec":
        device = torch.device(device)
        moved = object.__new__(TurboQuantCodec)
        object.__setattr__(moved, "dimension", self.dimension)
        object.__setattr__(moved, "bits", self.bits)
        object.__setattr__(moved, "mode", self.mode)
        object.__setattr__(moved, "rotation_backend", self.rotation_backend)
        object.__setattr__(moved, "seed", self.seed)
        object.__setattr__(moved, "grid_size", self.grid_size)
        object.__setattr__(moved, "iterations", self.iterations)
        object.__setattr__(moved, "device", device)
        object.__setattr__(moved, "rotation_state", self.rotation_state.to(device))
        object.__setattr__(moved, "primary_bits", self.primary_bits)
        object.__setattr__(moved, "codebook", self.codebook.to(device, dtype=torch.float32))
        object.__setattr__(
            moved,
            "qjl_matrix",
            self.qjl_matrix.to(device=device) if self.qjl_matrix is not None else None,
        )
        return moved

    def encode(self, tensor: torch.Tensor) -> PackedTensor:
        return quantize_tensor(
            tensor,
            bits=self.bits,
            mode=self.mode,
            rotation_backend=self.rotation_backend,
            seed=self.seed,
            grid_size=self.grid_size,
            iterations=self.iterations,
            codec=self,
        )

    def decode(self, packed: PackedTensor) -> torch.Tensor:
        return dequantize_tensor(packed, codec=self)


def _flatten_last_dim(tensor: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
    shape = tuple(tensor.shape)
    if tensor.ndim == 0:
        raise ValueError("Expected at least one dimension.")
    return tensor.reshape(-1, tensor.shape[-1]), shape


def _restore_shape(tensor: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    return tensor.reshape(shape)


def _quantize_rotated(rotated: torch.Tensor, codebook: BetaCodebook) -> torch.Tensor:
    return torch.bucketize(rotated, codebook.boundaries[1:-1]).to(torch.uint8)


def _dequantize_indices(indices: torch.Tensor, codebook: BetaCodebook) -> torch.Tensor:
    return codebook.centroids.to(device=indices.device, dtype=torch.float32)[indices.to(torch.long)]


def _encode_mse(codec: TurboQuantCodec, tensor: torch.Tensor) -> PackedTensor:
    flat, shape = _flatten_last_dim(tensor)
    norms = flat.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    unit = flat / norms
    
    CHUNK_SIZE = 2048
    packed_chunks = []
    
    if flat.shape[0] == 0:
        rotated = codec.rotation_state.apply(unit)
        indices = _quantize_rotated(rotated, codec.codebook)
        packed_chunks.append(pack_values(indices.reshape(-1), codec.primary_bits))

    for i in range(0, flat.shape[0], CHUNK_SIZE):
        chunk_unit = unit[i:i + CHUNK_SIZE]
        rotated = codec.rotation_state.apply(chunk_unit)
        indices = _quantize_rotated(rotated, codec.codebook)
        packed_chunks.append(pack_values(indices.reshape(-1), codec.primary_bits))
        
    packed = torch.cat(packed_chunks)
    
    return PackedTensor(
        packed=packed,
        scale=norms.to(torch.float32),
        shape=shape,
        bits=codec.bits,
        rotation_shift=codec.seed,
        original_dtype=tensor.dtype,
        mode=TurboQuantMode.MSE,
        codec=codec,
    )


def _encode_prod(codec: TurboQuantCodec, tensor: torch.Tensor) -> PackedTensor:
    flat, shape = _flatten_last_dim(tensor)
    norms = flat.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    unit = flat / norms

    CHUNK_SIZE = 2048
    mse_packed_chunks = []
    qjl_bits_chunks = []
    residual_scale_chunks = []

    if flat.shape[0] == 0:
        mse_rotated = codec.rotation_state.apply(unit)
        mse_indices = _quantize_rotated(mse_rotated, codec.codebook)
        mse_packed_chunks.append(pack_values(mse_indices.reshape(-1), codec.primary_bits))
        mse_recon_unit = codec.rotation_state.inverse(_dequantize_indices(mse_indices, codec.codebook))
        residual = unit - mse_recon_unit
        residual_scale_chunks.append(residual.norm(dim=-1, keepdim=True).clamp_min(1e-6))
        qjl_projection = residual @ codec.qjl_matrix.T.to(device=residual.device, dtype=residual.dtype)
        qjl_bits_chunks.append(pack_sign_bits(qjl_projection))

    for i in range(0, flat.shape[0], CHUNK_SIZE):
        chunk_unit = unit[i:i + CHUNK_SIZE]
        mse_rotated = codec.rotation_state.apply(chunk_unit)
        mse_indices = _quantize_rotated(mse_rotated, codec.codebook)
        mse_packed_chunks.append(pack_values(mse_indices.reshape(-1), codec.primary_bits))
        
        mse_recon_rotated = _dequantize_indices(mse_indices, codec.codebook)
        mse_recon_unit = codec.rotation_state.inverse(mse_recon_rotated)
        
        residual = chunk_unit - mse_recon_unit
        residual_scale = residual.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        residual_scale_chunks.append(residual_scale)
        
        qjl_projection = residual @ codec.qjl_matrix.T.to(device=residual.device, dtype=residual.dtype)
        qjl_bits_chunks.append(pack_sign_bits(qjl_projection))

    return PackedTensor(
        packed=torch.cat(mse_packed_chunks),
        scale=norms.to(torch.float32),
        shape=shape,
        bits=codec.bits,
        rotation_shift=codec.seed,
        original_dtype=tensor.dtype,
        mode=TurboQuantMode.PROD,
        residual_scale=torch.cat(residual_scale_chunks).to(torch.float32),
        aux_packed=torch.cat(qjl_bits_chunks),
        codec=codec,
    )


def quantize_tensor(
    tensor: torch.Tensor,
    *,
    bits: int = 4,
    mode: str = TurboQuantMode.MSE,
    rotation_backend: RotationBackend = RotationBackend.RANDOM_ORTHOGONAL,
    rotation_shift: int | None = None,
    seed: int = 0,
    grid_size: int = 8193,
    iterations: int = 64,
    codec: TurboQuantCodec | None = None,
) -> PackedTensor:
    """Quantize a tensor using TurboQuant MSE or PROD mode."""

    if codec is None:
        if rotation_shift is not None and seed == 0:
            seed = rotation_shift
        codec = TurboQuantCodec(
            dimension=tensor.shape[-1],
            bits=bits,
            mode=mode,
            rotation_backend=rotation_backend,
            seed=seed,
            grid_size=grid_size,
            iterations=iterations,
            device=tensor.device,
        )
    if tensor.shape[-1] != codec.dimension:
        raise ValueError(f"Expected last dimension {codec.dimension}, got {tensor.shape[-1]}.")
    if codec.mode == TurboQuantMode.MSE:
        return _encode_mse(codec, tensor)
    if codec.mode == TurboQuantMode.PROD:
        return _encode_prod(codec, tensor)
    raise ValueError(f"Unsupported TurboQuant mode: {codec.mode}")


def _decode_mse(packed: PackedTensor, codec: TurboQuantCodec) -> torch.Tensor:
    flat_count = math.prod(packed.shape[:-1]) * packed.shape[-1]
    indices = unpack_values(packed.packed, codec.primary_bits, flat_count).reshape(-1, codec.dimension)
    rotated = codec.codebook.centroids.to(device=indices.device, dtype=torch.float32)[indices.to(torch.long)]
    unit = codec.rotation_state.inverse(rotated)
    raw = unit * packed.scale.to(device=unit.device, dtype=unit.dtype)
    return _restore_shape(raw.to(dtype=packed.original_dtype), packed.shape)


def _decode_prod(packed: PackedTensor, codec: TurboQuantCodec) -> torch.Tensor:
    flat_count = math.prod(packed.shape[:-1]) * packed.shape[-1]
    indices = unpack_values(packed.packed, codec.primary_bits, flat_count).reshape(-1, codec.dimension)
    mse_rotated = codec.codebook.centroids.to(device=indices.device, dtype=torch.float32)[indices.to(torch.long)]
    mse_unit = codec.rotation_state.inverse(mse_rotated)

    if packed.aux_packed is None or packed.residual_scale is None or codec.qjl_matrix is None:
        raw = mse_unit * packed.scale.to(device=mse_unit.device, dtype=mse_unit.dtype)
        return _restore_shape(raw.to(dtype=packed.original_dtype), packed.shape)

    qjl = unpack_sign_bits(packed.aux_packed, count=flat_count, device=mse_unit.device).reshape(-1, codec.dimension)
    residual = packed.residual_scale.to(device=mse_unit.device, dtype=mse_unit.dtype)
    residual_hat = (math.sqrt(math.pi / 2.0) / codec.dimension) * residual * (qjl @ codec.qjl_matrix.to(device=mse_unit.device, dtype=mse_unit.dtype))
    unit = mse_unit + residual_hat
    raw = unit * packed.scale.to(device=unit.device, dtype=unit.dtype)
    return _restore_shape(raw.to(dtype=packed.original_dtype), packed.shape)


def dequantize_tensor(packed: PackedTensor, codec: TurboQuantCodec | None = None) -> torch.Tensor:
    """Dequantize a TurboQuant packed tensor."""

    codec = codec or packed.codec
    if codec is None:
        raise ValueError("A TurboQuant codec is required to dequantize this tensor.")
    if packed.mode == TurboQuantMode.MSE:
        return _decode_mse(packed, codec)
    if packed.mode == TurboQuantMode.PROD:
        return _decode_prod(packed, codec)
    raise ValueError(f"Unsupported TurboQuant mode: {packed.mode}")
