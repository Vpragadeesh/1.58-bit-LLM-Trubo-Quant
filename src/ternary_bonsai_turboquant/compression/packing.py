from __future__ import annotations

import math

import torch


def _validate_bits(bits: int) -> None:
    if bits < 1 or bits > 8:
        raise ValueError(f"Unsupported bit width: {bits}. Expected 1..8.")


def _block_geometry(bits: int) -> tuple[int, int]:
    """Return values-per-block and bytes-per-block for a bit width.

    The packing format stores a contiguous bitstream in little-endian byte
    order. Values are grouped into the smallest block whose total bit width is
    byte-aligned, which keeps the format compact for both power-of-two and
    non-power-of-two widths.
    """

    gcd = math.gcd(8, bits)
    values_per_block = 8 // gcd
    bytes_per_block = bits // gcd
    return values_per_block, bytes_per_block


def pack_values(values: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack integer values into a byte tensor using a fixed bit width.

    The implementation supports any bit width from 1 to 8, including widths
    that do not divide a byte exactly (for example 3-bit or 5-bit values).
    Values are packed in little-endian bit order within each block and then in
    little-endian byte order across the block.
    """

    _validate_bits(bits)
    if values.numel() == 0:
        return torch.empty(0, dtype=torch.uint8, device=values.device)

    if bits == 4:
        pad = (-values.numel()) % 2
        if pad:
            values = torch.cat([values.reshape(-1), torch.zeros(pad, dtype=values.dtype, device=values.device)])
        values = values.view(-1, 2).to(torch.uint8)
        return (values[:, 0] & 0x0F) | (values[:, 1] << 4)

    values = values.to(torch.long).reshape(-1)
    if bits == 8:
        return values.to(torch.uint8).clone()

    values_per_block, bytes_per_block = _block_geometry(bits)

    pad = (-values.numel()) % values_per_block
    if pad:
        values = torch.cat([values, torch.zeros(pad, dtype=torch.long, device=values.device)])

    values = values.view(-1, values_per_block)
    packed_blocks = torch.zeros(values.shape[0], dtype=torch.long, device=values.device)
    mask = (1 << bits) - 1
    for slot in range(values_per_block):
        packed_blocks |= (values[:, slot] & mask) << (slot * bits)

    packed_bytes = [
        ((packed_blocks >> (8 * byte_index)) & 0xFF).to(torch.uint8)
        for byte_index in range(bytes_per_block)
    ]
    return torch.stack(packed_bytes, dim=-1).reshape(-1)


def unpack_values(packed: torch.Tensor, bits: int, count: int) -> torch.Tensor:
    """Unpack `count` integer values from a packed byte tensor."""

    _validate_bits(bits)
    packed = packed.to(torch.uint8).reshape(-1)
    if count <= 0:
        return torch.empty(0, dtype=torch.uint8, device=packed.device)
    if bits == 8:
        return packed[:count].clone()

    if bits == 4:
        packed = packed.view(-1)
        values = torch.empty(packed.numel() * 2, dtype=torch.uint8, device=packed.device)
        values[0::2] = packed & 0x0F
        values[1::2] = (packed >> 4) & 0x0F
        return values[:count]

    values_per_block, bytes_per_block = _block_geometry(bits)
    mask = (1 << bits) - 1

    pad = (-packed.numel()) % bytes_per_block
    if pad:
        packed = torch.cat([packed, torch.zeros(pad, dtype=torch.uint8, device=packed.device)])

    packed = packed.view(-1, bytes_per_block)
    packed_blocks = torch.zeros(packed.shape[0], dtype=torch.long, device=packed.device)
    for byte_index in range(bytes_per_block):
        packed_blocks |= (packed[:, byte_index].to(torch.long) & 0xFF) << (8 * byte_index)

    values = []
    for slot in range(values_per_block):
        values.append(((packed_blocks >> (slot * bits)) & mask).to(torch.uint8))
    return torch.stack(values, dim=-1).reshape(-1)[:count]


def pack_sign_bits(signs: torch.Tensor) -> torch.Tensor:
    """Pack a tensor of signs or booleans into 1-bit form."""

    if signs.dtype == torch.bool:
        bits = signs.to(torch.uint8)
    else:
        bits = (signs > 0).to(torch.uint8)
    return pack_values(bits, bits=1)


def unpack_sign_bits(packed: torch.Tensor, count: int, *, device: torch.device | None = None) -> torch.Tensor:
    """Unpack 1-bit signs as a tensor with values in {-1, +1}."""

    bits = unpack_values(packed, bits=1, count=count)
    signs = bits.to(torch.float32).mul_(2.0).sub_(1.0)
    if device is not None:
        signs = signs.to(device)
    return signs
