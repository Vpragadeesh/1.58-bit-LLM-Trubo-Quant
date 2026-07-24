import torch
import pytest

from turboquant.polar_quant import PolarQuantizer


class TestPolarQuantizer:
    def test_encode_decode_roundtrip(self):
        quant = PolarQuantizer(group_size=4, polar_bits=2, codebook_size=16)
        data = torch.randn(100, 32)
        quant.fit_codebook(data)
        ci, si, smin, smax, shape = quant.encode(data)
        decoded = quant.decode(ci, (si, smin, smax))
        assert decoded.shape == data.shape

    def test_reasonable_accuracy(self):
        quant = PolarQuantizer(group_size=4, polar_bits=3, codebook_size=32)
        data = torch.randn(50, 64)
        quant.fit_codebook(data)
        ci, si, smin, smax, _ = quant.encode(data)
        decoded = quant.decode(ci, (si, smin, smax))
        mse = ((data - decoded) ** 2).mean().item()
        assert mse < 1.0
