import torch
import pytest
from turboquant.config import TurboQuantConfig
from turboquant.dynamic_cache import TurboQuantDynamicCache, TurboQuantLayer
from inference.sampler import sample_next_token


class TestSampler:
    def test_greedy(self):
        """Temperature=0 should always pick the highest logit."""
        logits = torch.tensor([1.0, 2.0, 5.0, 0.5])
        token = sample_next_token(logits, temperature=0.0)
        assert token == 2

    def test_valid_range(self):
        """Sampled token should be a valid index."""
        logits = torch.randn(128256)  # LLaMA 3 vocab size
        token = sample_next_token(logits, temperature=0.7)
        assert 0 <= token < 128256

    def test_top_k(self):
        """Top-k should restrict to top k tokens."""
        logits = torch.tensor([0.0, 0.0, 10.0, 0.0, 0.0])
        # Run many times with top_k=1 — should always pick index 2
        for _ in range(20):
            token = sample_next_token(logits, temperature=0.5, top_k=1)
            assert token == 2

    def test_top_p(self):
        """Top-p=0.0 should pick the top token."""
        logits = torch.tensor([1.0, 2.0, 5.0, 0.5])
        token = sample_next_token(logits, temperature=0.5, top_p=0.01)
        assert token == 2


class TestTurboQuantConfig:
    def test_valid_config(self):
        config = TurboQuantConfig(num_bits=3, polar_bits=2, qjl_bits=1)
        assert config.num_bits == 3

    def test_invalid_bit_sum(self):
        with pytest.raises(ValueError, match="must equal"):
            TurboQuantConfig(num_bits=3, polar_bits=2, qjl_bits=2)

    def test_invalid_num_bits_range(self):
        with pytest.raises(ValueError, match="between 1 and 4"):
            TurboQuantConfig(num_bits=5)

    def test_invalid_group_size(self):
        with pytest.raises(ValueError, match="positive"):
            TurboQuantConfig(group_size=0)


# ---------------------------------------------------------------------------
# TurboQuantDynamicCache integration tests
# ---------------------------------------------------------------------------

@pytest.fixture
def tq_config():
    return TurboQuantConfig(
        num_bits=3, polar_bits=2, qjl_bits=1,
        group_size=64, codebook_size=16,
        head_dim=128, num_kv_heads=5, num_layers=4,  # small for speed
    )


class TestTurboQuantDynamicCache:
    """Integration tests for the drop-in DynamicCache replacement."""

    def test_update_returns_correct_shape(self, tq_config):
        """update() must return tensors in model-native shape [b, heads, seq, dim]."""
        cache = TurboQuantDynamicCache(tq_config)
        # Model-native shape: [batch, heads, seq_new, head_dim]
        key = torch.randn(1, 5, 8, 128)
        val = torch.randn(1, 5, 8, 128)

        k_out, v_out = cache.update(key, val, layer_idx=0)

        assert k_out.shape == (1, 5, 8, 128), f"Key shape mismatch: {k_out.shape}"
        assert v_out.shape == (1, 5, 8, 128), f"Val shape mismatch: {v_out.shape}"

    def test_incremental_accumulation(self, tq_config):
        """Cache should accumulate tokens across multiple steps."""
        cache = TurboQuantDynamicCache(tq_config)

        # Prefill: 8 tokens
        k1 = torch.randn(1, 5, 8, 128)
        v1 = torch.randn(1, 5, 8, 128)
        k_out1, v_out1 = cache.update(k1, v1, layer_idx=0)
        assert k_out1.shape[-2] == 8

        # Step 1: 1 new token → cache should now hold 9
        k2 = torch.randn(1, 5, 1, 128)
        v2 = torch.randn(1, 5, 1, 128)
        k_out2, v_out2 = cache.update(k2, v2, layer_idx=0)
        assert k_out2.shape[-2] == 9, f"Expected 9 cached tokens, got {k_out2.shape[-2]}"

        # Step 2: 1 more token → 10
        k3 = torch.randn(1, 5, 1, 128)
        v3 = torch.randn(1, 5, 1, 128)
        k_out3, _ = cache.update(k3, v3, layer_idx=0)
        assert k_out3.shape[-2] == 10

    def test_get_seq_length(self, tq_config):
        """get_seq_length() must reflect the total cached tokens."""
        cache = TurboQuantDynamicCache(tq_config)
        assert cache.get_seq_length(0) == 0

        cache.update(torch.randn(1, 5, 6, 128), torch.randn(1, 5, 6, 128), layer_idx=0)
        assert cache.get_seq_length(0) == 6

        cache.update(torch.randn(1, 5, 2, 128), torch.randn(1, 5, 2, 128), layer_idx=0)
        assert cache.get_seq_length(0) == 8

    def test_multi_layer_independence(self, tq_config):
        """Each layer should maintain its own independent cache."""
        cache = TurboQuantDynamicCache(tq_config)

        cache.update(torch.randn(1, 5, 4, 128), torch.randn(1, 5, 4, 128), layer_idx=0)
        cache.update(torch.randn(1, 5, 4, 128), torch.randn(1, 5, 4, 128), layer_idx=0)
        cache.update(torch.randn(1, 5, 7, 128), torch.randn(1, 5, 7, 128), layer_idx=1)

        assert cache.get_seq_length(0) == 8
        assert cache.get_seq_length(1) == 7

    def test_memory_stats_non_zero(self, tq_config):
        """Memory stats should be populated after at least one update."""
        cache = TurboQuantDynamicCache(tq_config)
        cache.update(torch.randn(1, 5, 8, 128), torch.randn(1, 5, 8, 128), layer_idx=0)

        stats = cache.get_memory_stats()
        assert stats["total_elements"] > 0
        assert stats["uncompressed_bytes"] > 0
        assert stats["compressed_bytes"] > 0
        assert stats["compression_ratio"] > 1.0

    def test_clear_resets_state(self, tq_config):
        """clear() must reset all layers to empty."""
        cache = TurboQuantDynamicCache(tq_config)
        cache.update(torch.randn(1, 5, 8, 128), torch.randn(1, 5, 8, 128), layer_idx=0)
        cache.clear()

        assert cache.get_seq_length(0) == 0
        stats = cache.get_memory_stats()
        assert stats["total_elements"] == 0
