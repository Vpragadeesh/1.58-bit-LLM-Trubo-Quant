from __future__ import annotations

import types

import pytest

from ternary_bonsai_turboquant.runtime.memory import measure_memory_breakdown


class _DummyCache:
    def memory_stats(self):
        return types.SimpleNamespace(
            fp16_reference_bytes=1_000_000,
            total_bytes=250_000,
            compression_ratio=4.0,
        )


class _DummyModel:
    def parameters(self):
        return iter(())


def test_kv_cache_mb_reports_turboquant_size_when_active():
    breakdown = measure_memory_breakdown(
        _DummyModel(), config=None, cache=_DummyCache(), sequence_length=10, reset_peak=False
    )

    assert breakdown["turboquant_kv_bytes"] == 250_000
    assert breakdown["kv_cache_mb"] == pytest.approx(250_000 / (1024.0**2))
