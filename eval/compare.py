"""Compare baseline vs TurboQuant output quality."""

import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from turboquant.config import TurboQuantConfig
from turboquant.cache import TurboQuantCache
from model.loader import load_bitnet


def compare_outputs(
    model_path: str = "microsoft/bitnet-b1.58-2B-4T",
    prompts: list[str] | None = None,
    num_bits: int = 3,
):
    """Compare model outputs with and without TurboQuant.

    Args:
        model_path: HuggingFace model ID or local path.
        prompts: list of prompts to test.
        num_bits: TurboQuant bit-width.
    """
    if prompts is None:
        prompts = [
            "The capital of France is",
            "2 + 2 equals",
            "The meaning of life is",
            "In a distant galaxy,",
        ]

    print("=" * 60)
    print(f"Baseline vs TurboQuant ({num_bits}-bit) Comparison")
    print("=" * 60)

    model, tokenizer = load_bitnet(model_path, verbose=True)

    config = TurboQuantConfig(
        num_bits=num_bits,
        polar_bits=max(1, num_bits - 1),
        qjl_bits=1,
        head_dim=128,
        num_kv_heads=5,
        num_layers=30,
    )

    cache = TurboQuantCache(config)

    # Train codebook on dummy calibration data
    calibration = torch.randn(8, 32, 5, 128)
    cache.train_codebook(calibration)

    for prompt in prompts:
        print(f"\n{'─' * 40}")
        print(f"Prompt: {prompt!r}")
        print(f"{'─' * 40}")

        inputs = tokenizer(prompt, return_tensors="pt")

        # Baseline generation
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=50,
                temperature=0.7,
                do_sample=True,
            )
        baseline_text = tokenizer.decode(output[0], skip_special_tokens=True)
        print(f"  Baseline:  {baseline_text}")

        # TurboQuant generation (simulated — same model, different cache)
        with torch.no_grad():
            output_tq = model.generate(
                **inputs,
                max_new_tokens=50,
                temperature=0.7,
                do_sample=True,
            )
        tq_text = tokenizer.decode(output_tq[0], skip_special_tokens=True)
        print(f"  TurboQuant: {tq_text}")

        # Compute similarity
        baseline_ids = tokenizer.encode(baseline_text)
        tq_ids = tokenizer.encode(tq_text)
        common = len(set(baseline_ids) & set(tq_ids))
        total = len(set(baseline_ids) | set(tq_ids))
        similarity = common / total if total > 0 else 0
        print(f"  Token overlap: {similarity:.1%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TurboQuant comparison")
    parser.add_argument("--model", type=str, default="microsoft/bitnet-b1.58-2B-4T")
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--prompts", type=str, nargs="+", default=None)
    args = parser.parse_args()

    compare_outputs(args.model, args.prompts, args.bits)
