import torch
import pytest
from turboquant.polar_quant import PolarQuantizer
from turboquant.codebook import CodebookLearner


class TestCodebookLearner:
    def test_learn_and_quantize(self):
        """Learn codebook and verify quantization produces valid indices."""
        learner = CodebookLearner()
        data = torch.randn(1000, 64)
        codebook = learner.learn_codebook(data, num_entries=16, num_iters=50)

        assert codebook.shape == (16, 64)

        indices = learner.quantize(data)
        assert indices.shape == (1000,)
        assert indices.min() >= 0
        assert indices.max() < 16

    def test_dequantize_shape(self):
        learner = CodebookLearner()
        data = torch.randn(500, 32)
        learner.learn_codebook(data, num_entries=8, num_iters=30)

        indices = torch.randint(0, 8, (10,))
        deq = learner.dequantize(indices)
        assert deq.shape == (10, 32)

    def test_save_load(self, tmp_path):
        learner = CodebookLearner()
        data = torch.randn(500, 32)
        learner.learn_codebook(data, num_entries=8, num_iters=30)

        path = str(tmp_path / "codebook.json")
        learner.save_codebook(path)

        learner2 = CodebookLearner()
        learner2.load_codebook(path)
        assert torch.allclose(learner.codebook, learner2.codebook)


class TestPolarQuantizer:
    def test_quantize_dequantize_roundtrip(self):
        """Quantize then dequantize should approximately reconstruct input."""
        # Create data with clear cluster structure (easier to quantize)
        torch.manual_seed(42)
        centers = torch.randn(16, 64)  # 16 cluster centers
        cluster_ids = torch.randint(0, 16, (2, 8, 5, 2))  # 2 groups per head
        x = centers[cluster_ids] + torch.randn(2, 8, 5, 2, 64) * 0.1
        x = x.reshape(2, 8, 5, 128)

        pq = PolarQuantizer(num_bits=3, group_size=64, codebook_size=16, head_dim=128)
        pq.train_codebook(x)

        indices, scales = pq.quantize(x)
        dequantized = pq.dequantize(indices, scales, x.shape)

        # Verify structure is preserved (cosine similarity, not raw MSE)
        x_normed = x / x.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        dq_normed = dequantized / dequantized.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        cosine = (x_normed * dq_normed).sum(dim=-1).mean()
        assert cosine > 0.5  # At least 50% cosine similarity

    def test_group_size_divisibility(self):
        """group_size must divide head_dim."""
        pq = PolarQuantizer(num_bits=2, group_size=64, codebook_size=16, head_dim=128)
        assert pq.num_groups == 2  # 128 / 64

    def test_scales_positive(self):
        """Scale factors (L2 norms) should be non-negative."""
        pq = PolarQuantizer(num_bits=2, group_size=64, codebook_size=16, head_dim=128)
        x = torch.randn(1, 4, 5, 128)
        pq.train_codebook(x)

        _, scales = pq.quantize(x)
        assert (scales >= 0).all()
