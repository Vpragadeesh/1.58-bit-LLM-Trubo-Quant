from __future__ import annotations

import pytest
import torch
from transformers import LlamaConfig

from ternary_bonsai_turboquant.cache import TurboQuantCache, TurboQuantCacheLayer
from ternary_bonsai_turboquant.compression import TurboQuantCodec, TurboQuantMode, dequantize_tensor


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


def test_prod_mode_multi_chunk_merge_matches_per_chunk_decode():
    codec = TurboQuantCodec(dimension=8, bits=4, mode=TurboQuantMode.PROD, seed=1)
    torch.manual_seed(0)
    chunks = [codec.encode(torch.randn(1, 2, 2, 8)) for _ in range(3)]

    layer = TurboQuantCacheLayer(bits=4, mode=TurboQuantMode.PROD, residual_length=1, rotation_shift=1)
    merged = layer._merge_packed_chunks(chunks)
    assert merged is not None

    merged_decoded = dequantize_tensor(merged, codec=codec)
    per_chunk = torch.cat([dequantize_tensor(chunk, codec=codec) for chunk in chunks], dim=-2)
    assert torch.allclose(merged_decoded, per_chunk)


def test_merge_packed_chunks_guards_aux_when_head_dim_not_multiple_of_8():
    codec = TurboQuantCodec(dimension=6, bits=5, mode=TurboQuantMode.PROD, seed=1)
    torch.manual_seed(0)
    chunks = [codec.encode(torch.randn(1, 2, 2, 6)) for _ in range(2)]

    layer = TurboQuantCacheLayer(bits=5, mode=TurboQuantMode.PROD, residual_length=1, rotation_shift=1)
    assert layer._merge_packed_chunks(chunks) is None


def test_prod_mode_survives_many_packed_chunks():
    layer = TurboQuantCacheLayer(bits=4, mode=TurboQuantMode.PROD, residual_length=1, rotation_shift=1)
    out_k = out_v = None
    for _ in range(20):
        out_k, out_v = layer.update(torch.randn(1, 2, 1, 8), torch.randn(1, 2, 1, 8))
    assert layer.get_seq_length() == 20
    assert out_k.shape[-2] == 20
    assert out_v.shape[-2] == 20


def test_sliding_window_length_stays_bounded():
    window = 8
    layer = TurboQuantCacheLayer(
        bits=4, residual_length=4, sliding_window=window, rotation_shift=1
    )
    out_k = None
    for _ in range(20):
        out_k, _ = layer.update(torch.randn(1, 2, 1, 8), torch.randn(1, 2, 1, 8))

    actual_tokens = sum(chunk.shape[-2] for chunk in layer.packed_key_chunks) + layer.keys.shape[-2]
    assert actual_tokens == window
    assert layer.get_seq_length() == window
    assert out_k.shape[-2] == window


def test_sliding_window_ignored_when_use_sliding_window_is_false():
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        sliding_window=8,
        use_sliding_window=False,
    )
    cache = TurboQuantCache.from_config(config, bits=4, residual_length=2)
    assert cache.sliding_window is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_update_after_offload_stays_on_device():
    layer = TurboQuantCacheLayer(bits=4, residual_length=2, rotation_shift=1)
    k = torch.randn(1, 2, 1, 8, device="cuda")
    v = torch.randn(1, 2, 1, 8, device="cuda")
    layer.update(k, v)
    layer.offload()
    out_k, out_v = layer.update(k, v)
    assert out_k.device.type == "cuda"
    assert out_v.device.type == "cuda"


def test_memory_stats_excludes_static_codec_from_ratio():
    layer = TurboQuantCacheLayer(bits=4, residual_length=4, rotation_shift=1)
    for _ in range(20):
        layer.update(torch.randn(1, 2, 1, 8), torch.randn(1, 2, 1, 8))

    stats = layer.memory_stats()
    assert stats.total_bytes == stats.packed_bytes + stats.residual_bytes
    assert stats.compression_ratio == pytest.approx(
        stats.fp16_reference_bytes / stats.total_bytes
    )


def test_pack_overflow_quantizes_not_bypasses():
    torch.manual_seed(0)
    bits = 2
    layer = TurboQuantCacheLayer(bits=bits, residual_length=2, sink_tokens=0, rotation_shift=1)
    keys_in = []
    vals_in = []
    for _ in range(12):
        k = torch.randn(1, 2, 1, 8)
        v = torch.randn(1, 2, 1, 8)
        keys_in.append(k)
        vals_in.append(v)
        layer.update(k, v)
    raw_k = torch.cat(keys_in, dim=-2)
    raw_v = torch.cat(vals_in, dim=-2)
    out_k, out_v = layer._materialize()
    assert layer.packed_key_chunks and layer.packed_value_chunks
    # quantized reconstruction is not bitwise identical to raw input at low bits
    assert not torch.equal(out_k, raw_k)
    assert not torch.equal(out_v, raw_v)
    # matches a fresh per-chunk decode of the packed chunks + residual
    recon_k = torch.cat([dequantize_tensor(c, codec=layer.codec) for c in layer.packed_key_chunks], dim=-2) if layer.packed_key_chunks else layer.keys.new_empty((layer.max_batch_size, layer.num_heads, 0, layer.head_dim))
    recon_v = torch.cat([dequantize_tensor(c, codec=layer.value_codec) for c in layer.packed_value_chunks], dim=-2) if layer.packed_value_chunks else layer.values.new_empty((layer.max_batch_size, layer.num_heads, 0, layer.head_dim))
    expected_k = torch.cat([recon_k, layer.keys], dim=-2)
    expected_v = torch.cat([recon_v, layer.values], dim=-2)
    assert torch.allclose(out_k, expected_k)
    assert torch.allclose(out_v, expected_v)


def test_set_from_full_preserves_seq_length_with_packed_chunks():
    torch.manual_seed(0)
    layer = TurboQuantCacheLayer(bits=4, residual_length=2, sink_tokens=4, rotation_shift=1)
    for _ in range(20):
        layer.update(torch.randn(1, 2, 1, 8), torch.randn(1, 2, 1, 8))
    assert layer.get_seq_length() == 20

    layer.crop(12)
    assert layer.get_seq_length() == 12

    layer2 = TurboQuantCacheLayer(bits=4, residual_length=2, sink_tokens=4, rotation_shift=1)
    for _ in range(20):
        layer2.update(torch.randn(1, 2, 1, 8), torch.randn(1, 2, 1, 8))
    layer2.reorder_cache(torch.tensor([0]))
    assert layer2.get_seq_length() == 20


def test_defer_materialization_keeps_at_most_two_chunks():
    layer = TurboQuantCacheLayer(
        bits=4,
        mode="mse",
        residual_length=16,
        sink_tokens=4,
        defer_materialization=True,
        layer_idx=0,
    )
    layer.update(torch.randn(1, 2, 300, 8), torch.randn(1, 2, 300, 8))
    for _ in range(200):
        layer.update(torch.randn(1, 2, 1, 8), torch.randn(1, 2, 1, 8))
        assert len(layer.packed_key_chunks) <= 2
        assert len(layer.packed_value_chunks) <= 2

    packed_tokens = sum(chunk.shape[-2] for chunk in layer.packed_key_chunks)
    assert packed_tokens + layer.keys.shape[-2] == layer.get_seq_length()
