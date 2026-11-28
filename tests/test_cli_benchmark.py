from __future__ import annotations

import json

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast


def _write_tiny_model_dir(path) -> None:
    """Write a minimal, fully local Llama + WordLevel tokenizer to ``path``."""
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    model = LlamaForCausalLM(config)
    model.eval()
    model.save_pretrained(path)

    vocab = {"<unk>": 0}
    vocab.update({f"t{i}": i + 1 for i in range(127)})
    base = Tokenizer(models.WordLevel(unk_token="<unk>", vocab=vocab))
    base.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=base, unk_token="<unk>", eos_token="<unk>", pad_token="<unk>")
    fast.save_pretrained(path)


def test_cli_benchmark_completes_successfully(tmp_path):
    from ternary_bonsai_turboquant.cli import main

    _write_tiny_model_dir(tmp_path)
    rc = main(
        [
            "benchmark",
            "--model",
            str(tmp_path),
            "--prompt",
            "Hello",
            "--max-new-tokens",
            "2",
        ]
    )
    assert rc == 0


def test_cli_benchmark_reports_metrics(tmp_path, capsys):
    from ternary_bonsai_turboquant.cli import main

    _write_tiny_model_dir(tmp_path)
    rc = main(
        [
            "benchmark",
            "--model",
            str(tmp_path),
            "--prompt",
            "Hello",
            "--max-new-tokens",
            "2",
        ]
    )
    assert rc == 0
    payload = capsys.readouterr().out
    report = json.loads(payload)
    assert report["output_token_count"] == 2
    assert report["elapsed_seconds"] > 0
    assert report["tokens_per_second"] > 0
    assert report["input_token_count"] >= 1
    assert report["ttft_seconds"] is not None
    assert report["ttft_seconds"] > 0
    assert report["compression_ratio"] is not None
    assert report["compression_ratio"] > 0


def test_benchmark_ttft_invokes_generate_once():
    from ternary_bonsai_turboquant.runtime.benchmark import benchmark_ttft

    calls = {"n": 0}

    def generate():
        calls["n"] += 1
        return type("_R", (), {"output_token_count": 4})()

    result = benchmark_ttft(generate, prompt="hi", input_token_count=2, output_token_count=4)
    assert calls["n"] == 1
    assert result.ttft_seconds is not None
    assert 0 < result.ttft_seconds <= result.elapsed_seconds


def test_cli_benchmark_ttft_le_elapsed(tmp_path, capsys):
    from ternary_bonsai_turboquant.cli import main

    _write_tiny_model_dir(tmp_path)
    rc = main(
        [
            "benchmark",
            "--model",
            str(tmp_path),
            "--prompt",
            "Hello",
            "--max-new-tokens",
            "2",
        ]
    )
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ttft_seconds"] <= report["elapsed_seconds"]