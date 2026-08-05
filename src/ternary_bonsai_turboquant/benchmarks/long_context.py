from __future__ import annotations


def long_context_lengths() -> list[int]:
    """Return the canonical long-context evaluation lengths."""

    return [8_000, 16_000, 32_000, 64_000, 128_000]
