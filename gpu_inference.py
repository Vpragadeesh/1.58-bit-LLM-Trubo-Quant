"""
GPU-optimized inference for BitNet b1.58 + TurboQuant KV cache.

RTX 2050 has 4GB VRAM - model is 4.83GB in bf16.
We use accelerate to split layers between CPU and GPU, and
TurboQuant to shrink the KV cache by 5.3x.
"""

import torch
import json
import os
import argparse
from safetensors.torch import load_file
from transformers import AutoTokenizer
from accelerate import init_empty_weights, load_checkpoint_and_dispatch
from turboquant import BitNetModelWithTurboQuant


def load_model_memory_efficient(model_path: str, device_map: str = 'auto',
                                kv_bit_width: int = 3) -> BitNetModelWithTurboQuant:
    """Load BitNet model with memory-efficient dispatch across CPU/GPU.
    
    Args:
        model_path: Path to model directory
        device_map: 'auto' to split layers across CPU/GPU, 'cpu' for CPU only
        kv_bit_width: Bit-width for TurboQuant KV cache (3 = 5.3x compression)
    """
    with open(os.path.join(model_path, 'config.json')) as f:
        config = json.load(f)
    
    # Create model skeleton
    with init_empty_weights():
        model = BitNetModelWithTurboQuant(
            config,
            use_turboquant_kv=True,
            kv_bit_width=kv_bit_width,
        )
    
    # Load weights with device dispatch
    model = load_checkpoint_and_dispatch(
        model,
        os.path.join(model_path, 'model.safetensors'),
        device_map=device_map,
        dtype=torch.bfloat16,
        no_split_module_classes=['BitNetDecoderLayer'],
        offload_folder='./offload',
    )
    
    model.eval()
    return model


@torch.no_grad()
def generate(model, tokenizer, prompt: str, max_new_tokens: int = 50,
             temperature: float = 0.7, top_k: int = 50):
    """Generate text with TurboQuant-compressed KV cache."""
    input_ids = tokenizer.encode(prompt, return_tensors='pt').to(model.device)
    past_kv = None
    
    for i in range(max_new_tokens):
        if past_kv is None:
            step_input = input_ids
        else:
            step_input = input_ids[:, -1:]
        
        logits, past_kv = model(step_input, past_kv=past_kv)
        next_logits = logits[:, -1, :] / temperature
        
        if top_k > 0:
            v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
            next_logits[next_logits < v[:, [-1]]] = float('-inf')
        
        probs = torch.softmax(next_logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        input_ids = torch.cat([input_ids, next_token], dim=1)
        
        # Print progress
        if i == 0:
            print(f'  [{next_token.item()}]', end='', flush=True)
        elif i % 5 == 0:
            print(f' [{i}]', end='', flush=True)
    
    return tokenizer.decode(input_ids[0], skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', default='.')
    parser.add_argument('--kv_bits', type=int, default=3, choices=[1, 2, 3, 4])
    parser.add_argument('--max_new_tokens', type=int, default=30)
    parser.add_argument('--device_map', default='auto',
                        choices=['auto', 'cpu', 'cuda'])
    parser.add_argument('--prompt', default='The capital of France is')
    args = parser.parse_args()
    
    # Check GPU memory
    if torch.cuda.is_available():
        free_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f'GPU: {torch.cuda.get_device_name(0)} ({free_mem:.1f}GB VRAM)')
    
    # Load model
    print(f'Loading model (KV={args.kv_bits}bits, device_map={args.device_map})...')
    model = load_model_memory_efficient(
        args.model_path, args.device_map, args.kv_bits)
    
    # Memory analysis
    mem = model.turboquant_memory_analysis(batch_size=1, seq_len=4096)
    print(f'KV Cache: {mem["baseline_mb"]:.0f}MB -> {mem["turboquant_mb"]:.0f}MB '
          f'({mem["compression_ratio"]:.1f}x, {mem["bits_per_coord"]:.2f} bits/coord)')
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_path,
                                              fix_mistral_regex=True)
    
    # Generate
    print(f'\nPrompt: {args.prompt}')
    print('Generating...')
    response = generate(model, tokenizer, args.prompt, args.max_new_tokens)
    print(f'\nResponse: {response}')


if __name__ == '__main__':
    main()
