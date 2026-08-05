from __future__ import annotations

import json

import pytest

from ternary_bonsai_turboquant.cli import _resolve_prompt, build_parser, main

from test_cli_benchmark import _write_tiny_model_dir


def test_cli_parser_accepts_prompt():
    args = build_parser().parse_args(["generate", "--model", "m", "--prompt", "hello"])
    assert args.prompt == "hello"
    assert args.prompt_file is None


def test_cli_parser_accepts_prompt_file(tmp_path):
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("file prompt\n")
    args = build_parser().parse_args(["generate", "--model", "m", "--prompt-file", str(prompt_file)])
    assert args.prompt is None
    assert args.prompt_file == str(prompt_file)


def test_cli_parser_rejects_both_prompt_and_prompt_file(tmp_path):
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("file prompt\n")
    with pytest.raises(SystemExit):
        build_parser().parse_args(
            ["generate", "--model", "m", "--prompt", "hello", "--prompt-file", str(prompt_file)]
        )


def test_cli_parser_rejects_neither_prompt_nor_prompt_file():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["generate", "--model", "m"])


def test_resolve_prompt_uses_inline_prompt():
    assert _resolve_prompt(type("_Args", (), {"prompt": "inline", "prompt_file": None})()) == "inline"


def test_resolve_prompt_reads_file_and_strips_one_trailing_newline(tmp_path):
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("line one\n\n  line two  \n")
    args = type("_Args", (), {"prompt": None, "prompt_file": str(prompt_file)})()
    assert _resolve_prompt(args) == "line one\n\n  line two  "


def test_resolve_prompt_strips_only_one_trailing_newline(tmp_path):
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("x\n\n")
    args = type("_Args", (), {"prompt": None, "prompt_file": str(prompt_file)})()
    assert _resolve_prompt(args) == "x\n"


def test_resolve_prompt_missing_file_raises(tmp_path):
    args = type("_Args", (), {"prompt": None, "prompt_file": str(tmp_path / "nope.txt")})()
    with pytest.raises(FileNotFoundError):
        _resolve_prompt(args)


def test_cli_benchmark_with_prompt_file(tmp_path, capsys):
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("Hello\n")
    model_dir = tmp_path / "model"
    _write_tiny_model_dir(model_dir)
    rc = main(
        [
            "benchmark",
            "--model",
            str(model_dir),
            "--prompt-file",
            str(prompt_file),
            "--max-new-tokens",
            "2",
        ]
    )
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["input_token_count"] >= 1
    assert report["output_token_count"] == 2