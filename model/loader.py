import os
import warnings
import logging

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .convert import convert_ternary_weights, verify_ternary_weights


def load_bitnet(
    model_path: str = "microsoft/bitnet-b1.58-2B-4T",
    device: str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
    trust_remote_code: bool = False,
    verbose: bool = True,
    load_in_8bit: bool = True,  # Kept for API compatibility; not used (conflicts with BitNetQuantConfig)
) -> tuple:
    """Load BitNet b1.58 2B4T with correct weight conversion.

    Args:
        model_path: HuggingFace model ID or local path.
        device: device to load model onto ('cpu' recommended for <4GB VRAM).
        dtype: data type for model weights.
        trust_remote_code: allow loading custom model code.
        verbose: print loading status.
        load_in_8bit: (ignored) BitNet model uses its own BitNetQuantConfig.

    Returns:
        (model, tokenizer) tuple.
    """
    # Suppress noisy warnings
    logging.disable(logging.WARNING)
    warnings.filterwarnings("ignore")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    if verbose:
        print(f"Loading BitNet model from {model_path}...")

    # BitNet model has its own quantization config (BitNetQuantConfig).
    # Don't pass BitsAndBytesConfig - it conflicts.
    # Use device_map="auto" to offload layers to CPU if GPU VRAM is insufficient.
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=trust_remote_code,
        dtype=dtype,
        device_map="auto" if device == "cuda" else "cpu",
    )

    if verbose:
        print(f"Model loaded. Converting ternary weights...")

    # Manual weight conversion — from_pretrained bypasses load hooks
    converted = convert_ternary_weights(model)
    if verbose:
        print(f"Converted {converted:,} parameters from uint8 to bf16 ternary.")

    # Verify weights
    stats = verify_ternary_weights(model)
    if verbose:
        print(f"Weight verification: {stats['total_params']:,} params, "
              f"ternary={stats['is_ternary']}, values={stats['unique_values']}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=trust_remote_code
    )

    if verbose:
        print(f"Tokenizer loaded (vocab_size={tokenizer.vocab_size})")

    return model, tokenizer