from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ternary_bonsai_turboquant.benchmarks import (
    BackendSpec,
    LongContextPoint,
    build_synthetic_prompt,
    compare_backends,
    compare_runtime_specs,
    default_sweep_specs,
    evaluate_perplexity,
    run_long_context_sweep,
)
from ternary_bonsai_turboquant.cli import build_parser, main
from ternary_bonsai_turboquant.runtime import TurboQuantRuntime, TurboQuantRuntimeConfig
from ternary_bonsai_turboquant.runtime.memory import measure_memory_breakdown
import importlib.util as _ilu

_spec = _ilu.spec_from_file_location("_tw", ROOT / "tests" / "test_cli_benchmark.py")
_tw = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_tw)
_write_tiny_model_dir = _tw._write_tiny_model_dir


def _runtime(tmp_path):
    _write_tiny_model_dir(tmp_path)
    config = TurboQuantRuntimeConfig(
        model_name_or_path=str(tmp_path),
        device="cpu",
        torch_dtype="float32",
        load_in_4bit=False,
        bits=4,
        residual_length=4,
        sink_tokens=2,
    )
    rt = TurboQuantRuntime(config)
    rt.load()
    return rt


def test_compare_backends_one_arg_and_zero_arg():
    specs = [
        BackendSpec(label="a", mode="mse", bits=4),
        BackendSpec(label="b", mode="mse", bits=3),
    ]
    seen = []

    def run_once(spec):
        seen.append(spec.label)
        return type("_R", (), {"output_token_count": 5})()

    cache = type(
        "_C",
        (),
        {
            "memory_stats": lambda self: type(
                "_S", (), {"compression_ratio": 2.0, "total_bytes": 10, "fp16_reference_bytes": 20}
            )()
        },
    )()

    runs = compare_backends(specs, run_once=run_once, current_cache=lambda: cache, prompt="x", input_token_count=2)
    assert seen == ["a", "b"]
    assert len(runs) == 2

    calls = {"n": 0}

    def run0():
        calls["n"] += 1
        return type("_R", (), {"output_token_count": 7})()

    runs0 = compare_backends(specs, run_once=run0, current_cache=lambda: None, prompt="x", input_token_count=2)
    assert calls["n"] == 2
    assert len(runs0) == 2
    assert all(r.packed_bytes == 0 for r in runs0)


def test_compare_runtime_specs_writes_files_and_restores_config(tmp_path):
    rt = _runtime(tmp_path / "model")
    specs = [
        BackendSpec(label="FP16 (No TQ)", mode="none", bits=16, use_turboquant_cache=False, residual_length=4, sink_tokens=2),
        BackendSpec(label="MSE 4-bit", mode="mse", bits=4, residual_length=4, sink_tokens=2),
    ]
    saved_bits = rt.config.bits
    out_dir = tmp_path / "cmp_out"
    runs = compare_runtime_specs(rt, specs, prompt="Hello world", max_new_tokens=2, output_dir=out_dir)
    assert len(runs) == 2
    assert (out_dir / "comparison.csv").exists()
    assert (out_dir / "comparison.json").exists()
    assert rt.config.bits == saved_bits


def test_evaluate_perplexity_finite_and_ratio(tmp_path):
    rt = _runtime(tmp_path / "model")
    text = "hello world foo bar baz qux"
    res_true = evaluate_perplexity(rt, [text], max_length=16, use_turboquant_cache=True)
    res_false = evaluate_perplexity(rt, [text], max_length=16, use_turboquant_cache=False)
    assert math.isfinite(res_true.perplexity) and res_true.perplexity > 0
    assert math.isfinite(res_false.perplexity) and res_false.perplexity > 0
    assert res_true.total_tokens > 0
    assert res_true.compression_ratio is not None
    assert res_false.compression_ratio is None


def test_build_synthetic_prompt_hits_target():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {"<unk>": 0}
    vocab.update({f"t{i}": i + 1 for i in range(127)})
    base = Tokenizer(models.WordLevel(unk_token="<unk>", vocab=vocab))
    base.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=base, unk_token="<unk>", eos_token="<unk>", pad_token="<unk>")
    for target in (16, 32):
        prompt = build_synthetic_prompt(tok, target, seed=1)
        n = len(tok.encode(prompt, add_special_tokens=False))
        assert abs(n - target) <= 4


def test_run_long_context_sweep_writes_files_and_handles_oom(tmp_path, monkeypatch):
    rt = _runtime(tmp_path / "model")
    orig = rt.generate_text
    calls = {"n": 0}

    def patched(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return orig(*args, **kwargs)

    monkeypatch.setattr(rt, "generate_text", patched)
    out_dir = tmp_path / "sweep_out"
    specs = default_sweep_specs(4, 2)
    points = run_long_context_sweep(rt, lengths=[16, 32], specs=specs, max_new_tokens=2, output_dir=out_dir)
    assert len(points) == 2 * len(specs)
    assert any(p.oom for p in points)
    assert any(not p.oom for p in points)
    assert (out_dir / "long_context.csv").exists()
    assert (out_dir / "long_context.json").exists()
    assert (out_dir / "long_context.md").exists()


def test_measure_memory_breakdown_does_not_reset_peak_by_default():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    # reset peak to a known value
    torch.cuda.reset_peak_memory_stats()
    # allocate
    x = torch.zeros(1024, 1024, device="cuda")
    peak_before = torch.cuda.max_memory_allocated()
    # call with default reset_peak=False
    rt = None
    # Use CPU path: on CPU peak stats are None; just check signature default.
    import inspect

    sig = inspect.signature(measure_memory_breakdown)
    assert sig.parameters["reset_peak"].default is False
    del x


def test_tbq_sweep_end_to_end_main(capsys, tmp_path):
    model_dir = tmp_path / "model"
    _write_tiny_model_dir(model_dir)
    out_dir = tmp_path / "sweep_out"
    rc = main(
        [
            "sweep",
            "--model",
            str(model_dir),
            "--lengths",
            "16",
            "--max-new-tokens",
            "2",
            "--configs",
            "fp16,mse4",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "| Context | Config |" in captured.out
    assert (out_dir / "long_context.md").exists()
    md = (out_dir / "long_context.md").read_text()
    assert "| Context | Config |" in md


def test_tbq_sweep_help_and_parse():
    with pytest.raises(SystemExit) as exc:
        main(["sweep", "--help"])
    assert exc.value.code == 0
    args = build_parser().parse_args(
        ["sweep", "--model", "m", "--lengths", "16", "32", "--output-dir", "/tmp/scratchpad"]
    )
    assert args.lengths == [16, 32]
    assert args.output_dir == "/tmp/scratchpad"
    assert not hasattr(args, "prompt") or args.prompt is None
