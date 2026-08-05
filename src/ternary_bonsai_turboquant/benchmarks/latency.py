from __future__ import annotations

from typing import Callable

from ..runtime.benchmark import benchmark_generation


def benchmark_latency(generate: Callable[[], object], *, prompt: str, input_token_count: int) -> float:
    """Return elapsed seconds for a single generation run."""

    result = benchmark_generation(generate, prompt=prompt, input_token_count=input_token_count)
    return result.elapsed_seconds
