from __future__ import annotations

import importlib.util
from pathlib import Path

import torch
from transformers import LlamaConfig

from ternary_bonsai_turboquant.cache import TurboQuantCache, TurboQuantCacheLayer
from ternary_bonsai_turboquant.compression import TurboQuantMode

ROOT = Path(__file__).resolve().parents[1]


def _make_layer(**kwargs) -> TurboQuantCacheLayer:
    kwargs.setdefault("bits", 4)
    kwargs.setdefault("mode", "mse")
    kwargs.setdefault("rotation_shift", 1)
    return TurboQuantCacheLayer(**kwargs)


def _run_layer(key_bits: int, value_bits: int, mode: str = "mse", n_tokens: int = 20) -> TurboQuantCacheLayer:
    torch.manual_seed(0)
    layer = _make_layer(
        key_bits=key_bits,
        value_bits=value_bits,
        mode=mode,
        sink_tokens=0,
        residual_length=2,
    )
    for _ in range(n_tokens):
        layer.update(torch.randn(1, 2, 1, 8), torch.randn(1, 2, 1, 8))
    return layer


def test_symmetric_mse_shares_single_codec_instance():
    layer = _make_layer(bits=4, mode="mse")
    layer._ensure_codec("cpu", 8)
    assert layer.value_codec is layer.codec
    assert layer.codec.bits == 4
    assert layer.codec.mode == "mse"


def test_asymmetric_mse_uses_separate_codecs():
    layer = _make_layer(key_bits=4, value_bits=3, mode="mse")
    layer._ensure_codec("cpu", 8)
    assert layer.value_codec is not layer.codec
    assert layer.codec.bits == 4
    assert layer.codec.mode == "mse"
    assert layer.value_codec.bits == 3
    assert layer.value_codec.mode == "mse"


def test_prod_mode_key_codec_is_prod_value_codec_is_mse():
    layer = _make_layer(key_bits=4, value_bits=3, mode="prod")
    layer._ensure_codec("cpu", 8)
    assert layer.codec.mode == TurboQuantMode.PROD
    assert layer.codec.bits == 4
    assert layer.value_codec.mode == "mse"
    assert layer.value_codec.bits == 3


def test_prod_mode_rejects_key_bits_below_2():
    import pytest

    with pytest.raises(ValueError):
        _make_layer(bits=4, key_bits=1, value_bits=3, mode="prod")


def test_asymmetric_size_decreases_with_value_bits():
    b42 = _run_layer(4, 2).memory_stats().packed_bytes
    b43 = _run_layer(4, 3).memory_stats().packed_bytes
    b44 = _run_layer(4, 4).memory_stats().packed_bytes
    assert b42 < b43 < b44


def test_asymmetric_compression_ratio_scales_with_value_bits():
    r42 = _run_layer(4, 2).memory_stats().compression_ratio
    r43 = _run_layer(4, 3).memory_stats().compression_ratio
    r44 = _run_layer(4, 4).memory_stats().compression_ratio
    assert r42 > r43 > r44


def test_prod_keys_carry_qjl_bits_values_do_not():
    layer = _run_layer(4, 3, mode="prod")
    assert layer.packed_key_chunks
    assert layer.packed_value_chunks
    assert all(chunk.aux_packed is not None for chunk in layer.packed_key_chunks)
    assert all(chunk.aux_packed is None for chunk in layer.packed_value_chunks)


def test_prod_value_reconstruction_matches_mse_mode():
    torch.manual_seed(0)
    keys = torch.randn(1, 2, 16, 8)
    values = torch.randn(1, 2, 16, 8)

    prod = _make_layer(key_bits=4, value_bits=3, mode="prod", sink_tokens=0, residual_length=4)
    mse = _make_layer(key_bits=4, value_bits=3, mode="mse", sink_tokens=0, residual_length=4)
    prod.update(keys, values)
    mse.update(keys, values)

    _, prod_values = prod._materialize()
    _, mse_values = mse._materialize()
    assert prod_values.shape == mse_values.shape
    assert torch.allclose(prod_values, mse_values)


def test_cache_from_config_forwards_asymmetric_bits():
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    cache = TurboQuantCache.from_config(config, bits=4, key_bits=3, value_bits=2)
    assert len(cache) == 2
    assert cache.layers[0].key_bits == 3
    assert cache.layers[0].value_bits == 2


def test_runtime_config_accepts_key_and_value_bits():
    from ternary_bonsai_turboquant.runtime import TurboQuantRuntimeConfig

    config = TurboQuantRuntimeConfig(model_name_or_path="m", key_bits=3, value_bits=2)
    assert config.key_bits == 3
    assert config.value_bits == 2


def test_runtime_build_cache_forwards_asymmetric_bits(tmp_path):
    from test_cli_benchmark import _write_tiny_model_dir

    from ternary_bonsai_turboquant.runtime import TurboQuantRuntime, TurboQuantRuntimeConfig

    model_dir = tmp_path / "model"
    _write_tiny_model_dir(model_dir)
    config = TurboQuantRuntimeConfig(
        model_name_or_path=str(model_dir), key_bits=3, value_bits=2
    )
    runtime = TurboQuantRuntime(config).load()
    cache = runtime.build_cache()
    assert all(layer.key_bits == 3 for layer in cache.layers)
    assert all(layer.value_bits == 2 for layer in cache.layers)


def test_src_cli_accepts_key_and_value_bits():
    from ternary_bonsai_turboquant.cli import build_parser as build_src_cli_parser

    args = build_src_cli_parser().parse_args(
        ["generate", "--model", "m", "--prompt", "hi", "--key-bits", "3", "--value-bits", "2"]
    )
    assert args.key_bits == 3
    assert args.value_bits == 2


def test_run_parser_accepts_key_and_value_bits():
    spec = importlib.util.spec_from_file_location("tbq_run", ROOT / "run.py")
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    args = run.build_parser().parse_args(["--model", "m", "--key-bits", "3", "--value-bits", "2"])
    assert args.key_bits == 3
    assert args.value_bits == 2


def test_root_cli_accepts_key_and_value_bits():
    spec = importlib.util.spec_from_file_location("root_cli", ROOT / "cli.py")
    root_cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(root_cli)
    args = root_cli.build_parser().parse_args(["--key-bits", "3", "--value-bits", "2"])
    assert args.key_bits == 3
    assert args.value_bits == 2
