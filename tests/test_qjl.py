import torch
import pytest

from turboquant.qjl import QJLCorrector


class TestQJLCorrector:
    def test_encode_decode(self):
        qjl = QJLCorrector(dim=128, qjl_bits=2, group_size=4)
        residual = torch.randn(10, 128)
        codes, shape = qjl.encode(residual)
        correction = qjl.decode(codes, shape)
        assert correction.shape == residual.shape
        assert codes.shape[-1] == qjl.num_projections

    def test_correction_reduces_error(self):
        qjl = QJLCorrector(dim=64, qjl_bits=2, group_size=4)
        residual = torch.randn(20, 64)
        codes, shape = qjl.encode(residual)
        correction = qjl.decode(codes, shape)
        orig_norm = residual.norm(dim=-1)
        residual_norm = (residual - correction).norm(dim=-1)
        assert (residual_norm < orig_norm).any()
