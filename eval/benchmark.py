import argparse
import time

import torch

from turboquant import TurboQuantConfig, TurboQuantCache, TurboQuantDynamicCache


def benchmark_compression(config, seq_len, batch_size=1, num_iters=10):
    cache = TurboQuantCache(config)
    calib = torch.randn(500, config.head_dim)
    cache.fit_codebook(calib)
    k = torch.randn(batch_size, config.num_kv_heads, seq_len, config.head_dim)
    v = torch.randn(batch_size, config.num_kv_heads, seq_len, config.head_dim)

    times = []
    for _ in range(num_iters):
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        start = time.perf_counter()
        cache.update(k, v, 0)
        k_out, v_out = cache.get(0)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        times.append(time.perf_counter() - start)

    orig_bytes = (k.numel() + v.numel()) * 2
    compressed_bits = (
        (k.numel() // config.group_size) * config.polar_bits +
        (k.numel() // config.group_size) * config.qjl_bits +
        (k.numel() // config.group_size) * (config.codebook_size.bit_length())
    )
    compressed_bytes = compressed_bits // 8
    ratio = orig_bytes / max(compressed_bytes, 1)

    return {
        "seq_len": seq_len,
        "avg_time_ms": 1000 * sum(times) / len(times),
        "orig_bytes": orig_bytes,
        "compressed_bytes": compressed_bytes,
        "compression_ratio": ratio,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--num-bits", nargs="+", type=int, default=[3])
    args = parser.parse_args()

    for bits in args.num_bits:
        config = TurboQuantConfig(
            num_bits=bits, polar_bits=bits - 1, qjl_bits=1,
        )
        result = benchmark_compression(config, args.seq_len)
        print(f"bits={bits}: {result['compression_ratio']:.2f}x compression, "
              f"{result['avg_time_ms']:.2f} ms per update")


if __name__ == "__main__":
    main()
