import math
import torch
import pytest
from turboquant.qjl import QJLCorrector


class TestQJLCorrector:
    def test_binary_codes(self):
        """QJL codes should be binary {-1, +1}."""
        qjl = QJLCorrector(dim=128, seed=42)
        residual = torch.randn(2, 8, 5, 128)
        codes = qjl.quantize_residual(residual)

        unique = torch.unique(codes)
        assert unique.numel() <= 2
        assert all(abs(v.item()) in (0.0, 1.0) for v in unique)

    def test_sign_codes_inner_product(self):
        """QJL sign codes should approximately preserve inner product signs."""
        qjl = QJLCorrector(dim=128, seed=42)

        # Run many random pairs
        matches = 0
        total = 100
        for _ in range(total):
            u = torch.randn(1, 128)
            v = torch.randn(1, 128)

            orig_ip = (u * v).sum().item()
            codes_u = qjl.quantize_residual(u)
            codes_v = qjl.quantize_residual(v)

            # Sign of inner product of codes approximates sign of original
            code_ip = (codes_u * codes_v).sum().item()

            if abs(orig_ip) > 0.5:  # Only count non-trivial cases
                if (orig_ip > 0) == (code_ip > 0):
                    matches += 1

        # Should match significantly better than random (50%)
        assert matches / total > 0.55

    def test_dequantize_without_norm(self):
        """Dequantization without norm should still produce valid output."""
        qjl = QJLCorrector(dim=64, seed=42)
        residual = torch.randn(1, 64)
        codes = qjl.quantize_residual(residual)
        deq = qjl.dequantize_residual(codes)

        assert deq.shape == residual.shape
        assert deq.dtype == residual.dtype

    def test_compute_norm(self):
        """Norm computation should match torch.norm."""
        qjl = QJLCorrector(dim=128, seed=42)
        x = torch.randn(1, 128)
        norm = qjl.compute_norm(x)
        expected = x.norm().item()
        assert abs(norm - expected) < 1e-4

    def test_deterministic(self):
        """Same input should produce same codes with fixed seed."""
        qjl1 = QJLCorrector(dim=64, seed=42)
        qjl2 = QJLCorrector(dim=64, seed=42)
        x = torch.randn(1, 64)

        codes1 = qjl1.quantize_residual(x)
        codes2 = qjl2.quantize_residual(x)
        assert torch.equal(codes1, codes2)
