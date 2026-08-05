from __future__ import annotations

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from ternary_bonsai_turboquant.cache import TurboQuantCache


def test_custom_cache_runs_with_tiny_llama_generate():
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

    input_ids = torch.randint(0, config.vocab_size, (1, 4))
    cache = TurboQuantCache.from_config(model.config, bits=4, residual_length=2)

    with torch.no_grad():
        output_ids = model.generate(
            input_ids=input_ids,
            past_key_values=cache,
            use_cache=True,
            max_new_tokens=2,
            do_sample=False,
        )

    assert output_ids.shape[-1] == input_ids.shape[-1] + 2
    assert cache.get_seq_length() >= input_ids.shape[-1]
