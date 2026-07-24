import os
import sys
import time
import torch
from transformers import DynamicCache
from model.loader import load_bitnet, get_model_device
from inference.pipeline import TurboQuantPipeline
from turboquant import TurboQuantConfig
from inference.sampler import sample


def vprint(msg, verbose=True):
    if verbose:
        print(f"[verbose] {msg}", file=sys.stderr, flush=True)


def main():
    verbose = os.getenv("VERBOSE", "").lower() in ("1", "true", "yes")
    model_name = "microsoft/bitnet-b1.58-2B-4T-bf16"
    device = os.getenv("DEVICE")
    use_turboquant = os.getenv("TQ", "").lower() in ("1", "true", "yes")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.bfloat16

    vprint(f"Model: {model_name}", verbose)
    vprint(f"Requested device: {device}", verbose)
    vprint(f"Dtype: {torch_dtype}", verbose)
    vprint(f"TurboQuant: {use_turboquant}", verbose)

    if device == "cuda" and torch.cuda.is_available():
        vprint(f"GPU: {torch.cuda.get_device_name(0)}", verbose)
        free, total = torch.cuda.mem_get_info()
        vprint(f"GPU memory: {free / 1e9:.1f}GB free / {total / 1e9:.1f}GB total", verbose)

    t0 = time.perf_counter()
    print(f"Loading {model_name} on {device} (hybrid auto-offload)...")
    model, tokenizer = load_bitnet(model_name, device=device, torch_dtype=torch_dtype)
    model.eval()
    load_time = time.perf_counter() - t0

    actual_device = get_model_device(model)
    vprint(f"Model loaded in {load_time:.1f}s", verbose)
    vprint(f"Actual model device: {actual_device}", verbose)
    vprint(f"Model device map: {getattr(model, 'hf_device_map', 'N/A')}", verbose)
    vprint(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M", verbose)
    if actual_device.type == "cuda":
        vprint(f"GPU memory after load: {torch.cuda.memory_allocated(0) / 1e9:.2f}GB allocated", verbose)
        vprint(f"GPU memory reserved: {torch.cuda.memory_reserved(0) / 1e9:.2f}GB reserved", verbose)

    if use_turboquant:
        h = model.config
        config = TurboQuantConfig(
            num_layers=h.num_hidden_layers,
            head_dim=h.hidden_size // h.num_attention_heads,
            num_kv_heads=h.num_key_value_heads,
            num_attn_heads=h.num_attention_heads,
            hidden_dim=h.hidden_size,
        )
        vprint(f"TurboQuant config: num_bits={config.num_bits}, group_size={config.group_size}, codebook_size={config.codebook_size}", verbose)
        pipeline = TurboQuantPipeline(model, tokenizer, config, device=str(actual_device))
        t0 = time.perf_counter()
        n_samples = pipeline.calibrate_codebook()
        cal_time = time.perf_counter() - t0
        print(f"TurboQuant codebook trained on {n_samples} KV cache samples in {cal_time:.1f}s.")
    else:
        pipeline = None
        vprint("Using standard HuggingFace DynamicCache (no compression)", verbose)

    print("Ready! Type your messages (type 'exit' to quit).\n")

    messages = []
    while True:
        prompt = input("You: ")
        if prompt.lower() in ("exit", "quit", "/exit", "/quit"):
            break
        messages.append({"role": "user", "content": prompt})
        full_prompt = tokenizer.apply_chat_template(
            messages[-4:], tokenize=False, add_generation_prompt=True
        )
        vprint(f"Prompt tokens: {len(tokenizer.encode(full_prompt))}", verbose)

        print("AI: ", end="", flush=True)
        t0 = time.perf_counter()
        token_count = 0
        if use_turboquant:
            reply = ""
            for token in pipeline.generate_stream(
                prompt=full_prompt, max_new_tokens=128,
                temperature=0.7, top_k=40, top_p=0.9,
                repetition_penalty=1.3,
            ):
                print(token, end="", flush=True)
                reply += token
                token_count += 1
        else:
            inputs = tokenizer(full_prompt, return_tensors="pt").to(actual_device)
            input_ids = inputs["input_ids"]
            cache = DynamicCache()
            past_length = input_ids.shape[-1]
            reply = ""
            for _ in range(128):
                t_step = time.perf_counter()
                attn_mask = torch.ones(1, past_length, dtype=torch.long, device=actual_device)
                with torch.no_grad():
                    out = model(
                        input_ids=input_ids, attention_mask=attn_mask,
                        past_key_values=cache, use_cache=True,
                    )
                step_time = time.perf_counter() - t_step

                logits = out.logits[0, -1, :]
                vprint(f"  token {token_count}: logits shape={logits.shape}, "
                       f"min={logits.min():.2f}, max={logits.max():.2f}, "
                       f"step={step_time*1000:.0f}ms", verbose)

                next_id = sample(logits, 0.7, 40, 0.9)
                token_str = tokenizer.decode(next_id, skip_special_tokens=True)
                print(token_str, end="", flush=True)
                reply += token_str

                vprint(f"  -> id={next_id.item()}, decoded={repr(token_str)}", verbose)

                input_ids = torch.cat([input_ids, next_id.unsqueeze(0)], dim=-1)
                past_length += 1
                token_count += 1
                if next_id.item() == tokenizer.eos_token_id:
                    vprint("  [EOS reached]", verbose)
                    break

            vprint(f"Cache layers: {len(cache.key_cache) if hasattr(cache, 'key_cache') else len(cache.layers)}", verbose)
        gen_time = time.perf_counter() - t0
        print()
        vprint(f"Generation: {token_count} tokens in {gen_time:.1f}s "
               f"({token_count / max(gen_time, 0.01):.1f} tok/s)", verbose)
        if actual_device.type == "cuda":
            vprint(f"GPU memory after gen: {torch.cuda.memory_allocated(0) / 1e9:.2f}GB", verbose)
        messages.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
