"""

TurboQuant + vLLM server launcher.

Usage:
    python -m vllm_adapter.server --model microsoft/bitnet-b1.58-2B-4T-bf16 \\
        --kv-cache-dtype turboquant_3bit \\
        --max-model-len 32000

This launches a standard vLLM OpenAI-compatible API server after
validating the TurboQuant profile.

"""

import argparse
import sys

from vllm_adapter.config import get_turboquant_config


def main():
    parser = argparse.ArgumentParser(description="TurboQuant-vLLM Server")
    parser.add_argument("--model", type=str,
                        default="microsoft/bitnet-b1.58-2B-4T-bf16")
    parser.add_argument("--kv-cache-dtype", type=str,
                        choices=["turboquant_k8v4", "turboquant_4bit_nc",
                                 "turboquant_k8v3", "turboquant_3bit"],
                        default="turboquant_3bit")
    parser.add_argument("--max-model-len", type=int, default=32000)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args, remaining = parser.parse_known_args()

    config = get_turboquant_config(args.kv_cache_dtype)
    print(f"[TurboQuant] Profile: {args.kv_cache_dtype}")
    print(f"[TurboQuant] Config: {config}")

    from vllm.entrypoints.openai.api_server import run_server
    sys.argv = [
        "vllm",
        "--model", args.model,
        "--kv-cache-dtype", args.kv_cache_dtype,
        "--max-model-len", str(args.max_model_len),
        "--host", args.host,
        "--port", str(args.port),
    ] + remaining
    run_server()


if __name__ == "__main__":
    main()
