import torch
import pytest

from turboquant import TurboQuantConfig, TurboQuantDynamicCache


class TestTurboQuantDynamicCache:
    @pytest.fixture
    def config(self):
        return TurboQuantConfig(
            num_layers=2, head_dim=32, num_kv_heads=2,
            num_attn_heads=4, hidden_dim=256, codebook_size=16,
        )

    @pytest.fixture
    def cache(self, config):
        c = TurboQuantDynamicCache(config)
        c._cache.fit_codebook(torch.randn(500, config.head_dim))
        return c

    def test_cache_update_and_get(self, config, cache):
        k = torch.randn(1, config.num_kv_heads, 4, config.head_dim)
        v = torch.randn(1, config.num_kv_heads, 4, config.head_dim)
        k_out, v_out = cache.update(k, v, 0)
        assert k_out is not None and v_out is not None
        assert cache.get_seq_length() == 4

    def test_sequential_updates(self, config, cache):
        for _ in range(3):
            k = torch.randn(1, config.num_kv_heads, 2, config.head_dim)
            v = torch.randn(1, config.num_kv_heads, 2, config.head_dim)
            cache.update(k, v, 0)
        assert cache.get_seq_length(0) == 6

    def test_reset(self, config, cache):
        k = torch.randn(1, config.num_kv_heads, 2, config.head_dim)
        v = torch.randn(1, config.num_kv_heads, 2, config.head_dim)
        cache.update(k, v, 0)
        cache.reset()
        assert cache.get_seq_length() == 0
