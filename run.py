#!/usr/bin/env python3
"""
Interactive chat loop with TurboQuant runtime.
Run: PYTHONPATH=src:. python run.py --model Qwen/Qwen2.5-0.5B-Instruct
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ternary_bonsai_turboquant.runtime import TurboQuantRuntime, TurboQuantRuntimeConfig
from ternary_bonsai_turboquant.compression import RotationBackend


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Interactive chat with TurboQuant runtime")
    p.add_argument("--model", required=True, help="Model name or path")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="auto")
    p.add_argument("--device-map", default=None)
    p.add_argument("--bits", type=int, default=4)
    p.add_argument("--residual-length", type=int, default=128)
    p.add_argument("--rotation-shift", type=int, default=1)
    p.add_argument("--rotation-backend", default=RotationBackend.RANDOM_ORTHOGONAL.value,
                   choices=[b.value for b in RotationBackend])
    p.add_argument("--flash-attention-2", action="store_true")
    p.add_argument("--compile-model", action="store_true")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--no-turboquant-cache", action="store_true",
                   help="Disable TurboQuant KV cache (use FP16)")
    p.add_argument("--system-prompt", default=None, help="Optional system prompt")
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
        bits=args.bits,
        residual_length=args.residual_length,
        rotation_shift=args.rotation_shift,
        rotation_backend=RotationBackend(args.rotation_backend),
    )
    runtime = TurboQuantRuntime(config)
    runtime.load()
    print("Model loaded. Type 'quit' or 'exit' to stop. Ctrl+C to exit.\n", file=sys.stderr)

    history = []
    if args.system_prompt:
        history.append({"role": "system", "content": args.system_prompt})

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

            history.append({"role": "user", "content": user_input})

            # Use tokenizer's chat template
            prompt = runtime.loaded_model.tokenizer.apply_chat_template(
                history, tokenize=False, add_generation_prompt=True
            )

            print("Assistant: ", end="", flush=True)
            full_response = ""
            for chunk in runtime.stream_text(
                prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                use_turboquant_cache=not args.no_turboquant_cache,
            ):
                print(chunk, end="", flush=True)
                full_response += chunk
            print()

            history.append({"role": "assistant", "content": full_response})

    except KeyboardInterrupt:
        print("\nInterrupted.")
    return 0


if __name__ == "__main__":
    sys.exit(main())