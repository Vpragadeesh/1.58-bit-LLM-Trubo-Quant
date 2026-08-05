from __future__ import annotations

import torch
from transformers import LlamaConfig

from ternary_bonsai_turboquant.cache import TurboQuantCache, TurboQuantCacheLayer


def _make_layer() -> TurboQuantCacheLayer:
    return TurboQuantCacheLayer(bits=4, residual_length=2, rotation_shift=1)


def test_cache_layer_update_crop_and_reorder():
    layer = _make_layer()
    k1 = torch.randn(2, 4, 1, 8)
    v1 = torch.randn(2, 4, 1, 8)
    k2 = torch.randn(2, 4, 2, 8)
    v2 = torch.randn(2, 4, 2, 8)

    out_k, out_v = layer.update(k1, v1)
    assert out_k.shape == k1.shape
    assert out_v.shape == v1.shape
    assert layer.get_seq_length() == 1

    out_k, out_v = layer.update(k2, v2)
    assert out_k.shape[-2] == 3
    assert out_v.shape[-2] == 3
    assert layer.get_seq_length() == 3

    layer.crop(2)
    assert layer.get_seq_length() == 2

    layer.reorder_cache(torch.tensor([1, 0], dtype=torch.long))
    assert layer.keys.shape[0] == 2
    assert layer.values.shape[0] == 2


def test_cache_container_initializes_from_config():
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    cache = TurboQuantCache.from_config(config, bits=4, residual_length=2)
    assert len(cache) == 2
    assert cache.get_seq_length() == 0

    k = torch.randn(1, 2, 1, 8)
    v = torch.randn(1, 2, 1, 8)
    cache.update(k, v, layer_idx=0)
    cache.update(k, v, layer_idx=1)
    assert cache.get_seq_length() == 1
