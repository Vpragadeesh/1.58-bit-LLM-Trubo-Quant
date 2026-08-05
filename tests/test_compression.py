from __future__ import annotations

import torch

from ternary_bonsai_turboquant.compression import dequantize_tensor, quantize_tensor


def test_quantize_and_dequantize_preserves_shape_and_dtype():
    tensor = torch.randn(2, 3, 4, 7, dtype=torch.float16)
    packed = quantize_tensor(tensor, bits=4, rotation_shift=2)
    restored = dequantize_tensor(packed)

    assert restored.shape == tensor.shape
    assert restored.dtype == tensor.dtype
    assert torch.isfinite(restored).all()


def test_quantize_handles_empty_tensor():
    tensor = torch.empty(1, 2, 0, 7, dtype=torch.float32)
    packed = quantize_tensor(tensor, bits=4)
    restored = dequantize_tensor(packed)

    assert restored.shape == tensor.shape
    assert restored.numel() == 0


def test_quantize_handles_zero_batch_power_of_two_dim():
    # Regression: batch=0 with a power-of-two head dim (128) previously crashed
    # in the FWHT rotation because fwht_last_dim couldn't reshape a 0-element tensor.
    tensor = torch.empty(0, 128, dtype=torch.float32)
    restored = dequantize_tensor(quantize_tensor(tensor, bits=4, mode="mse"))
    assert restored.shape == tensor.shape
    assert restored.numel() == 0
