import argparse
import math

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from turboquant import TurboQuantConfig, TurboQuantDynamicCache


def perplexity(model, tokenizer, texts, max_length=1024, stride=512):
    model.eval()
    encodings = tokenizer("\n\n".join(texts), return_tensors="pt")
    seq_len = encodings.input_ids.shape[1]
    nll = 0.0
    nll_count = 0

    for begin in range(0, seq_len, stride):
        end = min(begin + max_length, seq_len)
        input_ids = encodings.input_ids[:, begin:end]
        target_ids = input_ids.clone()
        with torch.no_grad():
            outputs = model(input_ids, labels=target_ids)
            nll += outputs.loss.item() * (end - begin)
            nll_count += (end - begin)
        if end == seq_len:
            break
    return math.exp(nll / nll_count)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="microsoft/bitnet-b1.58-2B-4T-bf16")
    parser.add_argument("--bits", nargs="+", type=int, default=[2, 3, 4])
    args = parser.parse_args()

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    texts = ["The quick brown fox jumps over the lazy dog.",
             "Artificial intelligence is transforming the world."]

    baseline_ppl = perplexity(model, tokenizer, texts)
    print(f"Baseline (no compression) perplexity: {baseline_ppl:.2f}")

    for bits in args.bits:
        config = TurboQuantConfig(
            num_bits=bits, polar_bits=bits - 1, qjl_bits=1,
            num_layers=model.config.num_hidden_layers,
            head_dim=model.config.hidden_size // model.config.num_attention_heads,
            num_kv_heads=model.config.num_key_value_heads,
            num_attn_heads=model.config.num_attention_heads,
            hidden_dim=model.config.hidden_size,
        )
        cache = TurboQuantDynamicCache(config)
        cache._cache.fit_codebook(
            torch.randn(500, config.head_dim)
        )
        model._supports_cache_class = True
        with torch.no_grad():
            ppl = perplexity(model, tokenizer, texts)
        print(f"{bits}-bit TurboQuant perplexity: {ppl:.2f} "
              f"(delta: {ppl - baseline_ppl:+.2f})")


if __name__ == "__main__":
    main()
