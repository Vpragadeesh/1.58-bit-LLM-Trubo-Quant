"""Memory and performance benchmarking for TurboQuant KV cache compression."""

import os
import sys
import time
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from turboquant.config import TurboQuantConfig
from turboquant.cache import TurboQuantCache
from model.loader import load_bitnet


def benchmark_memory(num_bits_list: list[int], num_tokens: int = 1024):
    """Measure memory usage at each bit-width.

    Args:
        num_bits_list: list of bit-widths to test (e.g., [1, 2, 3, 4]).
        num_tokens: number of tokens to simulate in cache.
    """
    print("=" * 60)
    print("TurboQuant Memory Benchmark")
    print("=" * 60)

    batch, heads, dim = 1, 5, 128  # BitNet config

    # Baseline: bf16 uncompressed
    baseline_bytes = num_tokens * batch * heads * dim * 2 * 2  # key + value, bf16
    print(f"\nBaseline (bf16 uncompressed):")
    print(f"  Tokens: {num_tokens}")
    print(f"  Per-layer: {baseline_bytes / 1024:.1f} KB")
    print(f"  Total (30 layers): {baseline_bytes * 30 / 1024 / 1024:.2f} MB")

    results = []

    for num_bits in num_bits_list:
        # Minimum 2 bits: 1 for PolarQuant + 1 for QJL
        if num_bits < 2:
            continue
        config = TurboQuantConfig(
            num_bits=num_bits,
            polar_bits=num_bits - 1,
            qjl_bits=1,
            group_size=64,
            codebook_size=2 ** (num_bits - 1),
            head_dim=dim,
            num_kv_heads=heads,
            num_layers=30,
        )

        cache = TurboQuantCache(config)

        # Simulate cache entries
        fake_key = torch.randn(batch, num_tokens, heads, dim)
        fake_value = torch.randn(batch, num_tokens, heads, dim)

        # Split into chunks to simulate incremental updates
        chunk_size = 64
        for i in range(0, num_tokens, chunk_size):
            chunk_k = fake_key[:, i:i + chunk_size]
            chunk_v = fake_value[:, i:i + chunk_size]
            cache.update(0, chunk_k, chunk_v)

        stats = cache.get_memory_stats()
        ratio = stats["compression_ratio"]

        print(f"\nTurboQuant ({num_bits} bits):")
        print(f"  Compressed size: {stats['compressed_bytes'] / 1024:.1f} KB")
        print(f"  Compression ratio: {ratio:.1f}x")
        print(f"  Memory saved: {(1 - 1 / ratio) * 100:.1f}%")

        results.append({
            "bits": num_bits,
            "compressed_bytes": stats["compressed_bytes"],
            "compression_ratio": ratio,
        })

    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"{'Bits':>6} {'Compressed':>12} {'Ratio':>8} {'Savings':>8}")
    print("-" * 40)
    for r in results:
        print(f"{r['bits']:>6} {r['compressed_bytes'] / 1024:>10.1f}KB "
              f"{r['compression_ratio']:>7.1f}x {(1 - 1 / r['compression_ratio']) * 100:>7.1f}%")

    return results


def benchmark_throughput(
    num_bits: int = 3,
    num_tokens: int = 256,
    num_runs: int = 5,
):
    """Measure throughput (tokens/sec) with TurboQuant cache updates.

    Args:
        num_bits: bit-width for TurboQuant.
        num_tokens: tokens to process.
        num_runs: number of runs for averaging.
    """
    if num_bits < 2:
        num_bits = 2
    config = TurboQuantConfig(
        num_bits=num_bits,
        polar_bits=num_bits - 1,
        qjl_bits=1,
        head_dim=128,
        num_kv_heads=5,
        num_layers=30,
    )

    times = []
    for _ in range(num_runs):
        cache = TurboQuantCache(config)
        fake_key = torch.randn(1, 1, 5, 128)
        fake_value = torch.randn(1, 1, 5, 128)

        start = time.perf_counter()
        for _ in range(num_tokens):
            cache.update(0, fake_key, fake_value)
        elapsed = time.perf_counter() - start
        times.append(elapsed)

    avg_time = sum(times) / len(times)
    tokens_per_sec = num_tokens / avg_time

    print(f"\nThroughput ({num_bits}-bit TurboQuant):")
    print(f"  {num_tokens} tokens in {avg_time * 1000:.1f}ms")
    print(f"  {tokens_per_sec:.0f} tokens/sec")
    print(f"  Per-token latency: {avg_time / num_tokens * 1000:.3f}ms")

    return tokens_per_sec


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TurboQuant benchmark")
    parser.add_argument("--bits", type=int, nargs="+", default=[1, 2, 3, 4],
                        help="Bit-widths to test")
    parser.add_argument("--tokens", type=int, default=1024,
                        help="Number of tokens to simulate")
    parser.add_argument("--throughput", action="store_true",
                        help="Also run throughput benchmark")
    args = parser.parse_args()

    benchmark_memory(args.bits, args.tokens)

    if args.throughput:
        for bits in args.bits:
            benchmark_throughput(bits, min(args.tokens, 256))
