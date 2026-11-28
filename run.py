#!/usr/bin/env python3
"""
Interactive chat loop with TurboQuant runtime.
Run: PYTHONPATH=src:. python run.py --model Qwen/Qwen2.5-0.5B-Instruct
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

import torch
from transformers import TextIteratorStreamer

from ternary_bonsai_turboquant.runtime import TurboQuantRuntime, TurboQuantRuntimeConfig
from ternary_bonsai_turboquant.compression import RotationBackend, TurboQuantMode


def prepare_persistent_turn(runtime, cache, cached_ids, input_ids, attention_mask, use_turboquant_cache):
    """Manage a persistent KV cache across interactive turns.

    Mirrors the CLI helper: reuses the longest exact token prefix, cropping the
    cache to it, and otherwise rebuilds a fresh cache.
    """
    if not use_turboquant_cache:
        return None, None, input_ids, attention_mask, input_ids.shape[-1], False, 0

    if cache is None:
        cache = runtime.build_cache()

    reused = False
    delta_tokens = input_ids.shape[-1]
    prefix_len = 0
    if cached_ids is not None:
        a = cached_ids[0].tolist()
        b = input_ids[0].tolist()
        for x, y in zip(a, b):
            if x == y:
                prefix_len += 1
            else:
                break
        prefix_len = min(prefix_len, cache.get_seq_length(), input_ids.shape[-1] - 1)
        if prefix_len > 0:
            cache.crop(prefix_len)
            # Keep the FULL prompt: Transformers prefills prompt_tokens - prefix_len
            # new tokens when past_key_values has length prefix_len.
            delta_tokens = input_ids.shape[-1] - prefix_len
            reused = True
        else:
            cache = runtime.build_cache()
            cached_ids = None
            reused = False
            prefix_len = 0

    return cache, cached_ids, input_ids, attention_mask, delta_tokens, reused, prefix_len


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Interactive chat with TurboQuant runtime")
    p.add_argument("--model", required=True, help="Model name or path")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.5)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="auto")
    p.add_argument("--device-map", default=None)
    p.add_argument("--bits", type=int, default=4)
    p.add_argument("--key-bits", type=int, default=None,
                   help="Key codec bit width (overrides --bits for Keys)")
    p.add_argument("--value-bits", type=int, default=None,
                   help="Value codec bit width (overrides --bits for Values)")
    p.add_argument("--mode", default=TurboQuantMode.MSE,
                   choices=[TurboQuantMode.MSE, TurboQuantMode.PROD],
                   help="TurboQuant codec mode (default: mse)")
    p.add_argument("--residual-length", type=int, default=128)
    p.add_argument("--sink-tokens", type=int, default=4,
                   help="Number of leading attention-sink tokens kept in FP16")
    p.add_argument("--rotation-shift", type=int, default=1)
    p.add_argument("--rotation-backend", default=RotationBackend.RANDOM_ORTHOGONAL.value,
                   choices=[b.value for b in RotationBackend])
    p.add_argument("--flash-attention-2", action="store_true")
    p.add_argument("--compile-model", action="store_true")
    p.add_argument("--load-in-4bit", action="store_true",
                   help="Load model weights in 4-bit NF4 via bitsandbytes (CUDA only)")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--no-turboquant-cache", action="store_true",
                   help="Disable TurboQuant KV cache (use FP16)")
    p.add_argument("--verbose", action="store_true",
                   help="Print generation and memory stats after each turn")
    p.add_argument("--system-prompt", default=None, help="Optional system prompt")
    p.add_argument("--prompt-file", default=None, help="File to read the prompt from (runs non-interactively)")
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.device_map == "none":
        args.device_map = None

    print(f"Loading model: {args.model} ...", file=sys.stderr)
    config = TurboQuantRuntimeConfig(
        model_name_or_path=args.model,
        device=args.device,
        torch_dtype=args.dtype,
        device_map=args.device_map,
        trust_remote_code=args.trust_remote_code,
        local_files_only=args.local_files_only,
        use_flash_attention_2=args.flash_attention_2,
        compile_model=args.compile_model,
        load_in_4bit=args.load_in_4bit,
        bits=args.bits,
        key_bits=args.key_bits,
        value_bits=args.value_bits,
        residual_length=args.residual_length,
        sink_tokens=args.sink_tokens,
        rotation_shift=args.rotation_shift,
        rotation_backend=RotationBackend(args.rotation_backend),
        mode=args.mode,
    )
    runtime = TurboQuantRuntime(config)
    runtime.load()
    
    tokenizer = runtime.loaded_model.tokenizer
    if getattr(tokenizer, "chat_template", None) is None:
        tokenizer.chat_template = (
            "{% for message in messages %}"
            "{{ message['role'] | capitalize + ': ' + message['content'] + '\\n' }}"
            "{% endfor %}"
            "{% if add_generation_prompt %}Assistant: {% endif %}"
        )

    print("Model loaded. Type 'quit' or 'exit' to stop. Ctrl+C to exit.\n", file=sys.stderr)

    history = []
    if args.system_prompt:
        history.append({"role": "system", "content": args.system_prompt})

    # Non-interactive mode if prompt file is provided
    if args.prompt_file:
        try:
            with open(args.prompt_file, "r") as f:
                user_input = f.read().strip()
            print(f"Loaded prompt from {args.prompt_file} ({len(user_input)} characters)\n")
            history.append({"role": "user", "content": user_input})

            prompt = runtime.loaded_model.tokenizer.apply_chat_template(
                history, tokenize=False, add_generation_prompt=True
            )
            prompt_tokens = len(runtime.loaded_model.tokenizer.encode(prompt))
            print("Assistant: ", end="", flush=True)
            full_response = ""
            start_time = time.perf_counter()
            first_token_time = None

            for chunk in runtime.stream_text(
                prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                use_turboquant_cache=not args.no_turboquant_cache,
            ):
                if first_token_time is None and chunk:
                    first_token_time = time.perf_counter()
                print(chunk, end="", flush=True)
                full_response += chunk

            end_time = time.perf_counter()
            print("\n")

            if args.verbose:
                eval_tokens = len(runtime.loaded_model.tokenizer.encode(full_response))
                total_duration = end_time - start_time
                if first_token_time is not None:
                    prompt_eval_duration = first_token_time - start_time
                    eval_duration = end_time - first_token_time
                else:
                    prompt_eval_duration = total_duration
                    eval_duration = 0.0
                prompt_eval_rate = prompt_tokens / prompt_eval_duration if prompt_eval_duration > 0 else 0
                eval_rate = eval_tokens / eval_duration if eval_duration > 0 else 0
                print(f"total duration:       {total_duration * 1000:.2f}ms")
                print(f"prompt eval count:    {prompt_tokens} token(s)")
                print(f"prompt eval duration: {prompt_eval_duration * 1000:.2f}ms")
                print(f"prompt eval rate:     {prompt_eval_rate:.2f} tokens/s")
                print(f"eval count:           {eval_tokens} token(s)")
                print(f"eval duration:        {eval_duration * 1000:.2f}ms")
                print(f"eval rate:            {eval_rate:.2f} tokens/s")
                if runtime.last_cache is not None:
                    stats = runtime.last_cache.memory_stats()
                    print(f"KV Cache Size:        {stats.total_bytes / (1024*1024):.2f} MB")
                    print(f"Compression Ratio:    {stats.compression_ratio:.2f}x\n")
            return 0
        except Exception as e:
            print(f"Error reading prompt file: {e}")
            return 1

    cache = None
    cached_ids = None

    try:
        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting...")
                break

            if user_input.lower() in ("quit", "exit", "q"):
                break
            if not user_input:
                continue
            if user_input.lower() == "/reset":
                history = []
                if args.system_prompt:
                    history.append({"role": "system", "content": args.system_prompt})
                cache = None
                cached_ids = None
                print("Conversation history cleared.\n")
                continue

            history.append({"role": "user", "content": user_input})

            # Use tokenizer's chat template
            prompt = runtime.loaded_model.tokenizer.apply_chat_template(
                history, tokenize=False, add_generation_prompt=True
            )

            prompt_tokens = len(runtime.loaded_model.tokenizer.encode(prompt))

            device = runtime.loaded_model.device
            inputs = runtime.loaded_model.tokenizer(prompt, return_tensors="pt")
            input_ids = inputs["input_ids"].to(device)
            attention_mask = inputs.get("attention_mask", torch.ones_like(input_ids)).to(device)

            cache, cached_ids, gen_ids, gen_mask, delta_tokens, reused, prefix_len = prepare_persistent_turn(
                runtime, cache, cached_ids, input_ids, attention_mask,
                use_turboquant_cache=not args.no_turboquant_cache,
            )

            streamer = TextIteratorStreamer(
                runtime.loaded_model.tokenizer, skip_prompt=True, skip_special_tokens=True
            )
            gen_kwargs = {
                "max_new_tokens": args.max_new_tokens,
                "streamer": streamer,
                "pad_token_id": runtime.loaded_model.tokenizer.pad_token_id
                or runtime.loaded_model.tokenizer.eos_token_id,
                "use_cache": True,
            }
            if cache is not None:
                gen_kwargs["past_key_values"] = cache
            if args.temperature > 0:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = args.temperature
                gen_kwargs["top_p"] = args.top_p
            else:
                gen_kwargs["do_sample"] = False

            errors: list[BaseException] = []
            result_holder: dict = {"output_ids": None}

            def _worker() -> None:
                try:
                    with torch.no_grad():
                        result_holder["output_ids"] = runtime.loaded_model.model.generate(
                            gen_ids, attention_mask=gen_mask, **gen_kwargs
                        )
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)
                    streamer.end()

            print("Assistant: ", end="", flush=True)
            full_response = ""
            start_time = time.perf_counter()
            first_token_time = None

            thread = threading.Thread(target=_worker, daemon=True)
            thread.start()
            for chunk in streamer:
                if first_token_time is None and chunk:
                    first_token_time = time.perf_counter()
                print(chunk, end="", flush=True)
                full_response += chunk
            thread.join()

            end_time = time.perf_counter()
            print()

            if errors:
                history.pop()
                cache = None
                cached_ids = None
                print(f"[Error during generation]: {errors[0]}\n")
                continue

            output_ids = result_holder["output_ids"]
            if cache is not None and output_ids is not None:
                seq_len = cache.get_seq_length()
                if seq_len <= output_ids.shape[-1]:
                    cached_ids = output_ids[:, :seq_len].detach().clone()
                else:
                    cached_ids = None
                if cached_ids is None or cached_ids.shape[-1] != cache.get_seq_length():
                    cache = None
                    cached_ids = None

            if args.verbose:
                eval_tokens = len(runtime.loaded_model.tokenizer.encode(full_response))

                total_duration = end_time - start_time
                if first_token_time is not None:
                    prompt_eval_duration = first_token_time - start_time
                    eval_duration = end_time - first_token_time
                else:
                    prompt_eval_duration = total_duration
                    eval_duration = 0.0

                prompt_eval_rate = prompt_tokens / prompt_eval_duration if prompt_eval_duration > 0 else 0
                eval_rate = eval_tokens / eval_duration if eval_duration > 0 else 0

                print(f"\ntotal duration:       {total_duration * 1000:.2f}ms")
                print(f"prompt eval count:    {prompt_tokens} token(s)")
                if reused:
                    print(f"new prompt tokens:    {delta_tokens} token(s)")
                print(f"prompt eval duration: {prompt_eval_duration * 1000:.2f}ms")
                print(f"prompt eval rate:     {prompt_eval_rate:.2f} tokens/s")
                print(f"eval count:           {eval_tokens} token(s)")
                print(f"eval duration:        {eval_duration * 1000:.2f}ms")
                print(f"eval rate:            {eval_rate:.2f} tokens/s")

                if cache is not None:
                    stats = cache.memory_stats()
                    print(f"KV Cache Size:        {stats.total_bytes / (1024*1024):.2f} MB")
                    print(f"Compression Ratio:    {stats.compression_ratio:.2f}x\n")

            history.append({"role": "assistant", "content": full_response})

    except KeyboardInterrupt:
        print("\nInterrupted.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
