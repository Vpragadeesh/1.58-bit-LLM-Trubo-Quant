import torch
import pytest
from turboquant.config import TurboQuantConfig
from turboquant.cache import TurboQuantCache


class TestTurboQuantCache:
    @pytest.fixture
    def config(self):
        return TurboQuantConfig(
            num_bits=3, polar_bits=2, qjl_bits=1,
            group_size=64, codebook_size=16,
            head_dim=128, num_kv_heads=5, num_layers=30,
        )

    @pytest.fixture
    def cache(self, config):
        return TurboQuantCache(config)

    def test_update_returns_correct_shape(self, cache):
        """update() should return tensors matching input shape."""
        new_key = torch.randn(1, 4, 5, 128)   # batch=1, seq=4, heads=5, dim=128
        new_value = torch.randn(1, 4, 5, 128)

        k_full, v_full = cache.update(0, new_key, new_value)

        # First chunk: same shape as input
        assert k_full.shape == new_key.shape
        assert v_full.shape == new_value.shape

    def test_incremental_update(self, cache):
        """Multiple updates should concatenate correctly."""
        chunk1 = torch.randn(1, 4, 5, 128)
        chunk2 = torch.randn(1, 2, 5, 128)

        k1, v1 = cache.update(0, chunk1, torch.randn(1, 4, 5, 128))
        k2, v2 = cache.update(0, chunk2, torch.randn(1, 2, 5, 128))

        # After second update, cache should have all 6 tokens
        assert k2.shape[1] == 6  # 4 + 2

    def test_memory_stats(self, cache):
        """Memory stats should track compression."""
        new_key = torch.randn(1, 8, 5, 128)
        new_value = torch.randn(1, 8, 5, 128)

        cache.update(0, new_key, new_value)
        stats = cache.get_memory_stats()

        assert stats["uncompressed_bytes"] > 0
        assert stats["compressed_bytes"] > 0
        assert stats["compression_ratio"] > 1

    def test_clear(self, cache):
        """Clear should reset all state."""
        cache.update(0, torch.randn(1, 4, 5, 128), torch.randn(1, 4, 5, 128))
        cache.clear()

        assert cache.num_cached_tokens == 0
        stats = cache.get_memory_stats()
        assert stats["total_elements"] == 0

    def test_codebook_training(self, cache):
        """Training codebook should not crash."""
        calibration_data = torch.randn(8, 16, 5, 128)
        cache.train_codebook(calibration_data)

        # Now update should work without auto-training
        cache.update(0, torch.randn(1, 4, 5, 128), torch.randn(1, 4, 5, 128))
