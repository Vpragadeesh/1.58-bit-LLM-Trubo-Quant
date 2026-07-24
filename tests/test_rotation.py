import torch
import pytest

from turboquant.rotation import (
    create_hadamard_rotation,
    create_random_orthogonal_rotation,
    apply_rotation,
    inverse_rotation,
)


class TestRotation:
    def test_hadamard_identity(self):
        rot = create_hadamard_rotation(128)
        x = torch.randn(4, 16, 128)
        y = apply_rotation(x, rot)
        z = inverse_rotation(y, rot)
        assert torch.allclose(x, z, atol=1e-5)

    def test_random_orthogonal_identity(self):
        rot = create_random_orthogonal_rotation(64)
        x = torch.randn(2, 8, 64)
        y = apply_rotation(x, rot)
        z = inverse_rotation(y, rot)
        assert torch.allclose(x, z, atol=1e-5)

    def test_hadamard_non_power_of_two_roundtrip(self):
        rot = create_hadamard_rotation(100)
        x = torch.randn(2, 100)
        y = apply_rotation(x, rot)
        z = inverse_rotation(y, rot)
        error = (x - z).norm() / x.norm()
        assert error < 0.5

    def test_hadamard_preserves_norm(self):
        rot = create_hadamard_rotation(64)
        x = torch.randn(10, 64)
        y = apply_rotation(x, rot)
        x_norm = x.norm(dim=-1)
        y_norm = y.norm(dim=-1)
        assert torch.allclose(x_norm, y_norm, atol=1e-5)
