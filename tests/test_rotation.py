import torch
import pytest
from turboquant.rotation import HadamardRotation, RandomOrthogonalRotation, create_rotation


class TestHadamardRotation:
    def test_self_inverse(self):
        """Hadamard transform applied twice should return original input."""
        rot = HadamardRotation(dim=128, seed=42)
        x = torch.randn(2, 4, 5, 128)
        x_inv = rot.inverse(rot.forward(x))
        assert torch.allclose(x, x_inv, atol=1e-4)

    def test_preserves_norm(self):
        """Rotation should preserve L2 norm (orthogonal transform)."""
        rot = HadamardRotation(dim=64, seed=42)
        x = torch.randn(8, 64)
        x_rot = rot.forward(x)
        orig_norms = x.norm(dim=-1)
        rot_norms = x_rot.norm(dim=-1)
        assert torch.allclose(orig_norms, rot_norms, atol=1e-3)

    def test_batch_independence(self):
        """Different batch elements should be transformed independently."""
        rot = HadamardRotation(dim=32, seed=42)
        x = torch.randn(4, 32)
        x_rot = rot.forward(x)
        # Each batch element should have different output
        assert not torch.allclose(x_rot[0], x_rot[1])

    def test_invalid_dim(self):
        """Non-power-of-2 dim should raise ValueError."""
        with pytest.raises(ValueError, match="power of 2"):
            HadamardRotation(dim=100, seed=42)

    def test_small_dim(self):
        """Test with small power-of-2 dimension."""
        rot = HadamardRotation(dim=8, seed=42)
        x = torch.randn(16, 8)
        x_rot = rot.forward(x)
        x_back = rot.inverse(x_rot)
        assert torch.allclose(x, x_back, atol=1e-4)


class TestRandomOrthogonalRotation:
    def test_self_inverse(self):
        rot = RandomOrthogonalRotation(dim=64, seed=42)
        x = torch.randn(4, 64)
        x_inv = rot.inverse(rot.forward(x))
        assert torch.allclose(x, x_inv, atol=1e-4)

    def test_preserves_norm(self):
        rot = RandomOrthogonalRotation(dim=64, seed=42)
        x = torch.randn(8, 64)
        x_rot = rot.forward(x)
        assert torch.allclose(x.norm(dim=-1), x_rot.norm(dim=-1), atol=1e-3)


class TestFactory:
    def test_hadamard_factory(self):
        rot = create_rotation(128, "hadamard", seed=42)
        assert isinstance(rot, HadamardRotation)

    def test_orthogonal_factory(self):
        rot = create_rotation(64, "random_orthogonal", seed=42)
        assert isinstance(rot, RandomOrthogonalRotation)

    def test_invalid_factory(self):
        with pytest.raises(ValueError, match="Unknown rotation_type"):
            create_rotation(64, "invalid_type")
