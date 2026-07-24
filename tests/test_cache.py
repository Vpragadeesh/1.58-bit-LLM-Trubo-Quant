import torch
import pytest

from turboquant import TurboQuantConfig, TurboQuantCache


class TestTurboQuantCache:
    @pytest.fixture
    def config(self):
        return TurboQuantConfig(
            num_layers=2, head_dim=32, num_kv_heads=2,
            num_attn_heads=4, hidden_dim=256, codebook_size=16,
        )

    @pytest.fixture
    def cache(self, config):
        c = TurboQuantCache(config)
        data = torch.randn(100, config.head_dim)
        c.fit_codebook(data)
        return c

    def test_update_and_get(self, cache, config):
        k = torch.randn(1, config.num_kv_heads, 4, config.head_dim)
        v = torch.randn(1, config.num_kv_heads, 4, config.head_dim)
        cache.update(k, v, 0)
        k_out, v_out = cache.get(0)
        assert k_out.shape == v_out.shape == (1, config.num_kv_heads, 4, config.head_dim)

    def test_multiple_layers(self, cache, config):
        for i in range(config.num_layers):
            k = torch.randn(1, config.num_kv_heads, 2, config.head_dim)
            v = torch.randn(1, config.num_kv_heads, 2, config.head_dim)
            cache.update(k, v, i)
        for i in range(config.num_layers):
            k_out, v_out = cache.get(i)
            assert k_out is not None

    def test_reset(self, cache, config):
        k = torch.randn(1, config.num_kv_heads, 2, config.head_dim)
        v = torch.randn(1, config.num_kv_heads, 2, config.head_dim)
        cache.update(k, v, 0)
        cache.reset()
        k_out, v_out = cache.get(0)
        assert k_out is None and v_out is None
