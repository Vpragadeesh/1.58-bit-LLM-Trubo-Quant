from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from ternary_bonsai_turboquant.cli import build_parser as build_cli_parser
from ternary_bonsai_turboquant.compression import TurboQuantMode
from ternary_bonsai_turboquant.runtime import TurboQuantRuntimeConfig

ROOT = Path(__file__).resolve().parents[1]


def _load_run_module():
    spec = importlib.util.spec_from_file_location("tbq_run", ROOT / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_mode_defaults_to_mse():
    args = build_cli_parser().parse_args(["generate", "--model", "m", "--prompt", "hi"])
    assert args.mode == TurboQuantMode.MSE


def test_cli_mode_accepts_prod():
    args = build_cli_parser().parse_args(
        ["generate", "--model", "m", "--prompt", "hi", "--mode", "prod"]
    )
    assert args.mode == TurboQuantMode.PROD


def test_cli_mode_rejects_unknown_mode():
    with pytest.raises(SystemExit):
        build_cli_parser().parse_args(
            ["generate", "--model", "m", "--prompt", "hi", "--mode", "bogus"]
        )


def test_cli_sink_tokens_default_and_override():
    args = build_cli_parser().parse_args(["generate", "--model", "m", "--prompt", "hi"])
    assert args.sink_tokens == 4
    args = build_cli_parser().parse_args(
        ["generate", "--model", "m", "--prompt", "hi", "--sink-tokens", "8"]
    )
    assert args.sink_tokens == 8


def test_run_parser_accepts_mode_and_sink_tokens():
    run = _load_run_module()
    args = run.build_parser().parse_args(
        ["--model", "m", "--mode", "prod", "--sink-tokens", "2"]
    )
    assert args.mode == TurboQuantMode.PROD
    assert args.sink_tokens == 2


def test_runtime_config_defaults_to_mse_and_four_sinks():
    config = TurboQuantRuntimeConfig(model_name_or_path="m")
    assert config.mode == TurboQuantMode.MSE
    assert config.sink_tokens == 4


def test_runtime_build_cache_forwards_mode_and_sink_tokens(tmp_path):
    from test_cli_benchmark import _write_tiny_model_dir

    from ternary_bonsai_turboquant.runtime import TurboQuantRuntime

    model_dir = tmp_path / "model"
    _write_tiny_model_dir(model_dir)
    config = TurboQuantRuntimeConfig(
        model_name_or_path=str(model_dir), mode=TurboQuantMode.PROD, sink_tokens=3
    )
    runtime = TurboQuantRuntime(config).load()
    cache = runtime.build_cache()

    assert cache.mode == TurboQuantMode.PROD
    assert cache.sink_tokens == 3
    assert all(layer.mode == TurboQuantMode.PROD for layer in cache.layers)
    assert all(layer.sink_tokens == 3 for layer in cache.layers)


def test_cli_benchmark_runs_in_prod_mode(tmp_path, capsys):
    from test_cli_benchmark import _write_tiny_model_dir

    from ternary_bonsai_turboquant.cli import main

    model_dir = tmp_path / "model"
    _write_tiny_model_dir(model_dir)
    rc = main(
        [
            "benchmark",
            "--model",
            str(model_dir),
            "--prompt",
            "Hello",
            "--max-new-tokens",
            "2",
            "--mode",
            "prod",
            "--sink-tokens",
            "2",
        ]
    )
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["output_token_count"] == 2
    assert report["compression_ratio"] > 0
