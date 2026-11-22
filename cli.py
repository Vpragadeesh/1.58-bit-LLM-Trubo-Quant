#!/usr/bin/env python3
"""Interactive chat CLI for Ternary Bonsai + TurboQuant with low-delta defaults."""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from pathlib import Path

# Allow running directly from the repo root without setting PYTHONPATH=src
_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

# Silence the Triton 3.9 startup warning before importing torch/transformers.
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TextIteratorStreamer,
)

from ternary_bonsai_turboquant.cache import TurboQuantCache

PRESETS = {
    # Zero multi-turn recall delta on your 1.58-bit ternary model (~69% KV saved)
    "bonsai": {
        "model": "prism-ml/Ternary-Bonsai-1.7B-unpacked",
        "dtype": "bfloat16",
        "load_in_4bit": True,
        "bits": 4,
        "mode": "mse",
        "residual_length": 16,
        "sink_tokens": 4,
    },
    # Smallest speed & VRAM delta vs. No-TurboQuant (-3.7% decode, +0.3% VRAM)
    "qwen": {
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "dtype": "float16",
        "load_in_4bit": False,
        "bits": 4,
        "mode": "mse",
        "residual_length": 128,
        "sink_tokens": 4,
    },
}

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant. Always use details from earlier messages in this conversation."
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Interactive chat CLI with low-delta TurboQuant defaults."
    )
    parser.add_argument(
        "--preset",
        choices=list(PRESETS.keys()),
        default="bonsai",
        help="Model preset: 'bonsai' (0%% recall delta, default) or 'qwen' (lowest speed delta).",
    )
    parser.add_argument("--model", default=None, help="Override Hugging Face model ID or local path.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default=None)
    parser.add_argument(
        "--load-in-4bit",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Load weights in 4-bit NF4 via bitsandbytes (CUDA only).",
    )
    parser.add_argument("--bits", type=int, default=None, help="TurboQuant KV-cache bit width.")
    parser.add_argument("--mode", choices=["mse", "prod"], default=None, help="TurboQuant codec mode.")
    parser.add_argument("--residual-length", type=int, default=None, help="Recent FP16 token window.")
    parser.add_argument("--sink-tokens", type=int, default=None, help="Leading FP16 attention sinks.")
    parser.add_argument(
        "--rotation-backend",
        choices=["identity", "random_orthogonal", "hadamard"],
        default="hadamard",
    )
    parser.add_argument("--rotation-shift", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0, help="0.0 uses greedy decoding.")
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument("--no-turboquant-cache", action="store_true", help="Use standard FP16 KV cache.")
    parser.add_argument(
        "--verbose",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Print speed and KV-cache stats after each turn (default: enabled).",
    )
    return parser


def resolve_config(args: argparse.Namespace) -> argparse.Namespace:
    preset = PRESETS[args.preset]
    for key, value in preset.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    return args


def load_model_and_tokenizer(args: argparse.Namespace):
    compute_dtype = getattr(torch, args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict = {"dtype": compute_dtype}
    use_4bit = bool(args.load_in_4bit and args.device.startswith("cuda") and torch.cuda.is_available())

    if use_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    if not use_4bit:
        model.to(args.device)
    model.eval()
    return model, tokenizer


def format_prompt(tokenizer, history: list[dict[str, str]]) -> str:
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            history, tokenize=False, add_generation_prompt=True
        )
    lines = [f"{msg['role'].capitalize()}: {msg['content']}" for msg in history]
    lines.append("Assistant:")
    return "\n".join(lines)


def build_cache(model, args: argparse.Namespace):
    if args.no_turboquant_cache:
        return None
    return TurboQuantCache.from_config(
        model.config,
        bits=args.bits,
        mode=args.mode,
        rotation_backend=args.rotation_backend,
        seed=args.rotation_shift,
        residual_length=args.residual_length,
        sink_tokens=args.sink_tokens,
    )


def chat_loop(model, tokenizer, args: argparse.Namespace) -> None:
    history: list[dict[str, str]] = []
    if args.system_prompt:
        history.append({"role": "system", "content": args.system_prompt})

    kv_label = (
        "FP16 (No TurboQuant)"
        if args.no_turboquant_cache
        else f"TurboQuant {args.bits}-bit {args.mode.upper()} (res={args.residual_length}, sink={args.sink_tokens})"
    )
    print(f"\nModel: {args.model} | Dtype: {args.dtype} | 4-bit weights: {args.load_in_4bit}")
    print(f"Cache: {kv_label}")
    print("Commands: /reset (clear history), /quit (exit)\n")

    input_device = next(model.parameters()).device

    while True:
        try:
            user_text = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting...")
            break

        if not user_text:
            continue
        if user_text.lower() in {"quit", "exit", "/quit", "/exit"}:
            break
        if user_text.lower() == "/reset":
            history = [{"role": "system", "content": args.system_prompt}] if args.system_prompt else []
            print("Conversation history cleared.\n")
            continue

        history.append({"role": "user", "content": user_text})
        prompt_text = format_prompt(tokenizer, history)
        inputs = tokenizer(prompt_text, return_tensors="pt").to(input_device)
        prompt_tokens = inputs["input_ids"].shape[-1]

        cache = build_cache(model, args)
        streamer = TextIteratorStreamer(
            tokenizer, skip_prompt=True, skip_special_tokens=True
        )

        gen_kwargs: dict = {
            "max_new_tokens": args.max_new_tokens,
            "streamer": streamer,
            "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
        }
        if cache is not None:
            gen_kwargs["past_key_values"] = cache
        if args.temperature > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = args.temperature
            gen_kwargs["top_p"] = args.top_p
        else:
            gen_kwargs["do_sample"] = False

        errors: list[BaseException] = []

        def _worker() -> None:
            try:
                with torch.no_grad():
                    model.generate(**inputs, **gen_kwargs)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
                streamer.end()

        t_start = time.perf_counter()
        first_token_t: float | None = None
        chunks: list[str] = []

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()

        print("Assistant: ", end="", flush=True)
        for text_chunk in streamer:
            if first_token_t is None and text_chunk:
                first_token_t = time.perf_counter()
            print(text_chunk, end="", flush=True)
            chunks.append(text_chunk)

        thread.join()
        t_end = time.perf_counter()
        print()

        if errors:
            history.pop()
            print(f"[Error during generation]: {errors[0]}\n")
            continue

        reply = "".join(chunks).strip()
        history.append({"role": "assistant", "content": reply})

        if args.verbose:
            gen_tokens = len(tokenizer.encode(reply, add_special_tokens=False))
            total_s = max(t_end - t_start, 1e-6)
            ttft_s = (first_token_t - t_start) if first_token_t is not None else total_s
            decode_s = max(t_end - (first_token_t or t_start), 1e-6)
            decode_tps = gen_tokens / decode_s
            output_tps = gen_tokens / total_s

            print(
                f"\n[stats] prompt={prompt_tokens} tok | gen={gen_tokens} tok | "
                f"ttft={ttft_s * 1000:.0f}ms | decode={decode_tps:.2f} tok/s | "
                f"output={output_tps:.2f} tok/s | total={total_s * 1000:.0f}ms"
            )
            if cache is not None:
                stats = cache.memory_stats()
                kv_mb = stats.total_bytes / (1024**2)
                fp16_mb = stats.fp16_reference_bytes / (1024**2)
                print(
                    f"[cache] KV={kv_mb:.2f} MB (FP16 ref={fp16_mb:.2f} MB) | "
                    f"ratio={stats.compression_ratio:.2f}x\n"
                )
            else:
                print()


def main() -> int:
    args = resolve_config(build_parser().parse_args())
    print(f"Loading {args.model}...")
    model, tokenizer = load_model_and_tokenizer(args)
    chat_loop(model, tokenizer, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
