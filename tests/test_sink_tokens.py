from __future__ import annotations

import torch

from ternary_bonsai_turboquant.cache import TurboQuantCacheLayer


def _make_layer(**kwargs) -> TurboQuantCacheLayer:
    kwargs.setdefault("bits", 4)
    kwargs.setdefault("residual_length", 2)
    kwargs.setdefault("rotation_shift", 1)
    return TurboQuantCacheLayer(**kwargs)


def test_sink_tokens_default_to_four():
    assert _make_layer().sink_tokens == 4


def test_sink_tokens_stay_exact_across_overflow_packing():
    sink_tokens = 4
    layer = _make_layer(sink_tokens=sink_tokens)
    torch.manual_seed(0)
    sink_k = torch.randn(1, 2, sink_tokens, 8)
    sink_v = torch.randn(1, 2, sink_tokens, 8)
    layer.update(sink_k, sink_v)
    assert torch.equal(layer._materialize()[0], sink_k)

    for _ in range(10):
        layer.update(torch.randn(1, 2, 1, 8), torch.randn(1, 2, 1, 8))

    out_k, out_v = layer._materialize()
    assert out_k.shape[-2] == 14
    assert torch.equal(out_k[..., :sink_tokens, :], sink_k)
    assert torch.equal(out_v[..., :sink_tokens, :], sink_v)


def test_sink_tokens_are_excluded_from_packed_chunks():
    sink_tokens = 4
    residual_length = 2
    layer = _make_layer(sink_tokens=sink_tokens, residual_length=residual_length)
    torch.manual_seed(0)
    layer.update(torch.randn(1, 2, sink_tokens, 8), torch.randn(1, 2, sink_tokens, 8))
    for _ in range(10):
        layer.update(torch.randn(1, 2, 1, 8), torch.randn(1, 2, 1, 8))

    packed_tokens = sum(chunk.shape[-2] for chunk in layer.packed_key_chunks)
    assert packed_tokens == 14 - sink_tokens - residual_length
    assert layer.keys.shape[-2] == sink_tokens + residual_length


def test_sink_tokens_stay_exact_across_sliding_window_trimming():
    sink_tokens = 4
    window = 8
    layer = _make_layer(sink_tokens=sink_tokens, sliding_window=window)
    torch.manual_seed(1)
    sink_k = torch.randn(1, 2, sink_tokens, 8)
    sink_v = torch.randn(1, 2, sink_tokens, 8)
    layer.update(sink_k, sink_v)

    for _ in range(12):
        layer.update(torch.randn(1, 2, 1, 8), torch.randn(1, 2, 1, 8))

    out_k, out_v = layer._materialize()
    assert torch.equal(out_k[..., :sink_tokens, :], sink_k)
    assert torch.equal(out_v[..., :sink_tokens, :], sink_v)
    assert layer.get_seq_length() == window


def test_sink_tokens_fill_incrementally_and_stay_exact():
    sink_tokens = 4
    layer = _make_layer(sink_tokens=sink_tokens)
    torch.manual_seed(3)
    keys = []
    for _ in range(9):
        key = torch.randn(1, 2, 1, 8)
        value = torch.randn(1, 2, 1, 8)
        keys.append(key)
        layer.update(key, value)

    full_k = torch.cat(keys, dim=-2)
    out_k, _ = layer._materialize()
    assert torch.equal(out_k[..., :sink_tokens, :], full_k[..., :sink_tokens, :])


def test_sink_tokens_survive_reorder_and_crop():
    sink_tokens = 4
    layer = _make_layer(sink_tokens=sink_tokens)
    torch.manual_seed(4)
    keys = []
    for _ in range(9):
        key = torch.randn(1, 2, 1, 8)
        value = torch.randn(1, 2, 1, 8)
        keys.append(key)
        layer.update(key, value)
    full_k = torch.cat(keys, dim=-2)

    layer.reorder_cache(torch.tensor([0]))
    out_k, _ = layer._materialize()
    assert torch.equal(out_k[..., :sink_tokens, :], full_k[..., :sink_tokens, :])

    layer.crop(6)
    out_k, _ = layer._materialize()
    assert layer.get_seq_length() == 6
    assert torch.equal(out_k[..., :sink_tokens, :], full_k[..., :sink_tokens, :])


def test_zero_sink_tokens_preserves_legacy_packing():
    residual_length = 2
    layer = _make_layer(sink_tokens=0, residual_length=residual_length)
    for _ in range(5):
        layer.update(torch.randn(1, 2, 1, 8), torch.randn(1, 2, 1, 8))

    assert layer.keys.shape[-2] == residual_length
    assert sum(chunk.shape[-2] for chunk in layer.packed_key_chunks) == 3


def test_sliding_window_never_drops_sinks_when_window_is_small():
    sink_tokens = 4
    window = 6
    layer = _make_layer(sink_tokens=sink_tokens, residual_length=2, sliding_window=window)
    torch.manual_seed(2)
    sink_k = torch.randn(1, 2, sink_tokens, 8)
    sink_v = torch.randn(1, 2, sink_tokens, 8)
    layer.update(sink_k, sink_v)

    for _ in range(10):
        layer.update(torch.randn(1, 2, 1, 8), torch.randn(1, 2, 1, 8))

    out_k, out_v = layer._materialize()
    assert torch.equal(out_k[..., :sink_tokens, :], sink_k)
    assert torch.equal(out_v[..., :sink_tokens, :], sink_v)
    assert layer.get_seq_length() >= sink_tokens
