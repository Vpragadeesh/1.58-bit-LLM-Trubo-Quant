"""
Inference script for BitNet b1.58 with TurboQuant KV cache compression.

Loads BitNet model and runs inference with TurboQuant-quantized KV cache.
"""

import torch
import argparse
from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description="BitNet 1.58 + TurboQuant inference")
    parser.add_argument('--model_path', type=str, default='.', help='Path to model directory')
    parser.add_argument('--kv_bits', type=int, default=4, help='Bit-width for KV cache (2-8)')
    parser.add_argument('--no_turboquant', action='store_true', help='Disable TurboQuant (baseline)')
    parser.add_argument('--max_new_tokens', type=int, default=50)
    parser.add_argument('--prompt', type=str, default=None, help='Single prompt (non-interactive)')
    parser.add_argument('--use_memory_efficient', action='store_true',
                        help='Use memory-efficient TurboQuant cache (stores compressed indices)')
    parser.add_argument('--interactive', action='store_true',
                        help='Interactive mode: load model once, enter prompts repeatedly')
    args = parser.parse_args()

    # Load tokenizer
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)

    # Load model
    if args.no_turboquant:
        print("Loading baseline model (no TurboQuant)...")
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=torch.bfloat16)
        model.eval()
        cache = None
    else:
        print(f"Loading model with TurboQuant ({args.kv_bits} bits, memory_efficient={args.use_memory_efficient})...")
        from turboquant import create_turboquant_model
        model, tokenizer, quantizers, cache_kwargs = create_turboquant_model(
            bit_width=args.kv_bits,
            use_memory_efficient_cache=args.use_memory_efficient,
        )
        cache = cache_kwargs.get('past_key_values')

    def generate(prompt: str):
        input_ids = tokenizer.encode(prompt, return_tensors='pt')
        with torch.no_grad():
            output_ids = model.generate(
                input_ids,
                max_new_tokens=args.max_new_tokens,
                temperature=0.5,
                top_k=50,
                past_key_values=cache,
                use_cache=True,
            )
        response = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        return response

    if args.interactive:
        print("\n=== Interactive mode (type 'quit' to exit) ===")
        while True:
            try:
                prompt = input("\nPrompt> ").strip()
                if prompt.lower() in ('quit', 'exit', 'q'):
                    break
                if not prompt:
                    continue
                response = generate(prompt)
                print(f"\nResponse: {response}")

                if cache is not None and hasattr(cache, 'compressed_storage_mb'):
                    seq_len = len(tokenizer.encode(response))
                    n_layers, n_kv, head_dim = 30, 5, 128
                    float_bytes = 2 * n_layers * n_kv * seq_len * head_dim * 2
                    print(f"  KV Cache: {cache.compressed_storage_mb:.3f} MB "
                          f"({float_bytes / max(cache.compressed_storage_bytes, 1):.1f}x compression)")
            except (EOFError, KeyboardInterrupt):
                break
    else:
        prompt = args.prompt or "The capital of France is"
        print(f"\nPrompt: {prompt}")
        response = generate(prompt)
        print(f"\nResponse: {response}")

        if cache is not None and hasattr(cache, 'compressed_storage_mb'):
            seq_len = len(tokenizer.encode(response))
            n_layers, n_kv, head_dim = 30, 5, 128
            float_bytes = 2 * n_layers * n_kv * seq_len * head_dim * 2
            print(f"\nKV Cache Memory:")
            print(f"  Float equivalent: {float_bytes / 1024**2:.2f} MB")
            print(f"  Compressed: {cache.compressed_storage_mb:.3f} MB")
            print(f"  Ratio: {float_bytes / max(cache.compressed_storage_bytes, 1):.1f}x")


if __name__ == '__main__':
    main()
