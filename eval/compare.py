import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from turboquant import TurboQuantConfig, TurboQuantDynamicCache


def generate_text(model, tokenizer, prompt, max_new=50, cache=None):
    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"]
    past = cache
    for _ in range(max_new):
        with torch.no_grad():
            out = model(input_ids, past_key_values=past, use_cache=True)
            next_id = out.logits[0, -1].argmax().unsqueeze(0).unsqueeze(0)
        input_ids = torch.cat([input_ids, next_id], dim=-1)
    return tokenizer.decode(input_ids[0], skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="microsoft/bitnet-b1.58-2B-4T-bf16")
    parser.add_argument("--prompt", default="Once upon a time,")
    parser.add_argument("--bits", type=int, default=3)
    args = parser.parse_args()

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model.eval()

    baseline = generate_text(model, tokenizer, args.prompt)
    print(f"[Baseline] {baseline}")

    config = TurboQuantConfig(
        num_bits=args.bits, polar_bits=args.bits - 1, qjl_bits=1,
        num_layers=model.config.num_hidden_layers,
        head_dim=model.config.hidden_size // model.config.num_attention_heads,
        num_kv_heads=model.config.num_key_value_heads,
        num_attn_heads=model.config.num_attention_heads,
        hidden_dim=model.config.hidden_size,
    )
    cache = TurboQuantDynamicCache(config)
    cache._cache.fit_codebook(torch.randn(500, config.head_dim))

    turbo_text = generate_text(model, tokenizer, args.prompt, cache=cache)
    print(f"[TurboQuant {args.bits}-bit] {turbo_text}")


if __name__ == "__main__":
    main()
