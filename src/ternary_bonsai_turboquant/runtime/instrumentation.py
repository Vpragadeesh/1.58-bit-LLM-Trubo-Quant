from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable
import time

import torch


@dataclass(slots=True)
class StagedTiming:
    """Prefill/decode stage timing captured via forward hooks.

    Prefill forwards are classified by ``input_ids.shape[-1] > 1``; decode
    forwards by ``input_ids.shape[-1] == 1``. This works for the standard
    ``model.generate`` black-box because HF performs exactly one prefill forward
    over the prompt followed by one single-token forward per decode step.
    """

    prefill_seconds: float
    decode_seconds: float
    prefill_forwards: int
    decode_forwards: int
    prefill_tokens_per_second: float | None = None
    decode_tokens_per_second: float | None = None
    total_tokens_per_second: float | None = None
    input_token_count: int | None = None
    output_token_count: int | None = None
    ttft_seconds: float | None = None

    def as_dict(self) -> dict[str, float | int | None]:
        return {
            "prefill_seconds": self.prefill_seconds,
            "decode_seconds": self.decode_seconds,
            "prefill_forwards": self.prefill_forwards,
            "decode_forwards": self.decode_forwards,
            "prefill_tokens_per_second": self.prefill_tokens_per_second,
            "decode_tokens_per_second": self.decode_tokens_per_second,
            "total_tokens_per_second": self.total_tokens_per_second,
            "ttft_seconds": self.ttft_seconds,
        }


class StagedTimingProfiler:
    """Register model forward hooks to split prefill vs decode timing."""

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self._timing_handles: list[Any] = []
        self._started = False
        self._events: list[tuple[float, int]] = []
        self._hook = None

    def _make_hook(self):
        def hook(_module, args, kwargs, _output=None):
            ids = kwargs.get("input_ids")
            if ids is None and args:
                first = args[0]
                if isinstance(first, torch.Tensor) and first.dim() >= 2:
                    ids = first
            if ids is not None:
                seq_len = int(ids.shape[-1])
                self._events.append((time.perf_counter(), seq_len))

        return hook

    def start(self) -> "StagedTimingProfiler":
        if self._started:
            return self
        self._started = True
        self._events = []
        hook = self._make_hook()
        handle = self.model.register_forward_hook(hook, with_kwargs=True)
        self._timing_handles.append(handle)
        self._hook = hook
        self._gen_start = time.perf_counter()
        return self

    def stop(self) -> StagedTimingProfiler:
        if not self._started:
            return self
        for handle in self._timing_handles:
            handle.remove()
        self._timing_handles.clear()
        self._started = False
        return self

    def measure(self, generate: Callable[[], Any]) -> tuple[Any, StagedTiming]:
        """Run ``generate`` under the profiler and return ``(result, StagedTiming)``."""
        self.start()
        try:
            result = generate()
        finally:
            self.stop()

        input_token_count = None
        output_token_count = None
        if hasattr(result, "input_token_count"):
            input_token_count = int(result.input_token_count)
        if hasattr(result, "output_token_count"):
            output_token_count = int(result.output_token_count)

        events = list(self._events)  # (absolute_ts, seq_len)

        if not events:
            return result, StagedTiming(
                prefill_seconds=0.0,
                decode_seconds=0.0,
                prefill_forwards=0,
                decode_forwards=0,
                prefill_tokens_per_second=None,
                decode_tokens_per_second=None,
                total_tokens_per_second=None,
                input_token_count=input_token_count,
                output_token_count=output_token_count,
                ttft_seconds=None,
            )

        # Convert to durations relative to generation start and consecutive forwards.
        gen_start = self._gen_start
        durations = []
        seq_lens = []
        prev_ts = gen_start
        for ts, seq_len in events:
            durations.append(ts - prev_ts)
            seq_lens.append(seq_len)
            prev_ts = ts

        prefill_seconds = 0.0
        decode_seconds = 0.0
        prefill_forwards = 0
        decode_forwards = 0
        for dur, seq_len in zip(durations, seq_lens):
            if seq_len > 1:
                prefill_seconds += dur
                prefill_forwards += 1
            else:
                decode_seconds += dur
                decode_forwards += 1

        total = prefill_seconds + decode_seconds
        prefill_tps = (input_token_count / prefill_seconds) if prefill_seconds > 0 and input_token_count else None
        decode_tps = (output_token_count / decode_seconds) if decode_seconds > 0 and output_token_count else None
        total_tps = (output_token_count / total) if total > 0 and output_token_count else None
        if prefill_seconds > 0:
            ttft_seconds = prefill_seconds
        else:
            ttft_seconds = durations[0] if durations else None
        staged = StagedTiming(
            prefill_seconds=round(prefill_seconds, 6),
            decode_seconds=round(decode_seconds, 6),
            prefill_forwards=prefill_forwards,
            decode_forwards=decode_forwards,
            prefill_tokens_per_second=prefill_tps,
            decode_tokens_per_second=decode_tps,
            total_tokens_per_second=total_tps,
            input_token_count=input_token_count,
            output_token_count=output_token_count,
            ttft_seconds=round(ttft_seconds, 6) if ttft_seconds is not None else None,
        )
        return result, staged


__all__ = ["StagedTiming", "StagedTimingProfiler"]